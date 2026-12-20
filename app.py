#!/usr/bin/env python3
"""
app.py  --  Andaaz Se: Streamlit frontend
Run:  streamlit run app.py

Mode A runs the real pipeline (L1 -> L4 -> L5) via subprocess and optionally
uploads the bundle to Amazon S3. Mode B shows pre-generated sample booklets
with zero API calls.

Note on the 6s uniform fallback: the fallback CSV copies the column names of
layer1's own parquet schema when available (mapping start/end/duration/id
columns), and always includes window_id, start_sec, end_sec, duration_sec.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import aws_storage

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
WINDOWS_PARQUET = ROOT / "dataset" / "candidate_windows.parquet"
MODEL = "gemini-3.5-flash-lite"
SLICE_SEC = 6.0
CMD_TIMEOUT_SEC = 180

SAMPLES = {
    "Gajar ka Halwa": {
        "recipe": "gajar_recipe.json",
        "chef": "gajar_chef_booklet.json",
        "html": "gajar_booklet.html",
        "video": "gajarhalwawidaud.mp4",
    },
    "Til Laddu": {
        "recipe": "til_gud_full_recipe.json",
        "chef": "til_gud_chef_booklet.json",
        "html": "til_gud_booklet.html",
        "video": "til_gud.mp4",
    },
}

# --------------------------------------------------------------------------- #
# Page setup & style
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Andaaz Se — Verifiable Recipe Booklets", page_icon="🍛", layout="wide")
st.markdown(
    """
<style>
html, body, [class*="css"] { font-family: "Segoe UI", Helvetica, Arial, sans-serif; }
h1, h2, h3 { font-family: Georgia, "Times New Roman", serif !important; }
.kicker { font-size: 12px; letter-spacing: .2em; text-transform: uppercase; color: #9a3412; font-weight: 600; margin-bottom: 0; }
.title { font-family: Georgia, serif; font-size: 52px; line-height: 1.05; margin: 2px 0 8px 0; }
.tagline { font-size: 17px; color: #44403c; border-left: 4px solid #9a3412; padding: 6px 14px; background: #fff7ed; border-radius: 0 8px 8px 0; }
.pipeline { font-size: 13px; color: #78716c; margin: 10px 0 18px 0; }
.pipeline b { color: #9a3412; }
div[data-testid="stMetric"] { background: #fffdf9; border: 1px solid #e7e5e4; border-radius: 10px; padding: 10px 14px; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown('<p class="kicker">Built on Amazon S3 · Gemini · YOLO + BoT-SORT</p>', unsafe_allow_html=True)
st.markdown('<p class="title">Andaaz Se</p>', unsafe_allow_html=True)
st.markdown(
    '<div class="tagline"><i>Not just uploading to Gemini:</i> Andaaz Se tracks cooking windows, enforces an '
    "<b>Honesty Gate</b> in code, and builds a dual-edition recipe booklet stored on Amazon S3.</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="pipeline"><b>L1</b> Window Tracker → <b>L4</b> Honesty-Gated VLM → <b>L5</b> Chef Booklet → <b>AWS</b> S3 + presigned sharing</div>',
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def run_cmd(cmd: List[str]) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    try:
        return subprocess.run(
            cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=CMD_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired as exc:
        def output_text(value) -> str:
            if value is None:
                return ""
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)

        return subprocess.CompletedProcess(
            cmd,
            124,
            stdout=output_text(exc.stdout),
            stderr=(f"TIMEOUT: subprocess exceeded {CMD_TIMEOUT_SEC} seconds.\n" + output_text(exc.stderr)),
        )


def tail(text: str, n: int = 40) -> str:
    lines = (text or "").strip().splitlines()
    return "\n".join(lines[-n:])


def read_windows(path: Path) -> Optional[pd.DataFrame]:
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        return pd.read_parquet(path)
    except Exception:  # noqa: BLE001
        return None


def video_duration_sec(video: Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return float(frames / fps) if fps > 0 else 0.0
    finally:
        cap.release()


def make_uniform_csv(video: Path, out_csv: Path, template_cols: Optional[List[str]]) -> int:
    dur = video_duration_sec(video)
    if dur <= 0:
        raise RuntimeError("Could not read video duration for uniform fallback.")
    bounds, t = [], 0.0
    while t < dur - 0.5:
        bounds.append((t, min(t + SLICE_SEC, dur)))
        t += SLICE_SEC
    if len(bounds) >= 2 and (bounds[-1][1] - bounds[-1][0]) < 1.5:  # merge tiny tail
        bounds[-2] = (bounds[-2][0], bounds[-1][1])
        bounds.pop()

    base_cols = ["window_id", "start_sec", "end_sec", "duration_sec", "trigger_event"]
    cols = list(template_cols or []) + [c for c in base_cols if c not in (template_cols or [])]
    rows = []
    for i, (s, e_) in enumerate(bounds):
        vals = {
            "window_id": i,
            "start_sec": round(s, 2),
            "end_sec": round(e_, 2),
            "duration_sec": round(e_ - s, 2),
            "trigger_event": "uniform_fallback",
        }
        row = {}
        for c in cols:
            lc = c.lower()
            if c in vals:
                row[c] = vals[c]
            elif "window" in lc and "id" in lc:
                row[c] = vals["window_id"]
            elif "start" in lc:
                row[c] = vals["start_sec"]
            elif "end" in lc or "stop" in lc:
                row[c] = vals["end_sec"]
            elif "dur" in lc:
                row[c] = vals["duration_sec"]
            else:
                row[c] = None
        rows.append(row)
    pd.DataFrame(rows, columns=cols).to_csv(out_csv, index=False)
    return len(rows)


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def build_result(label: str, recipe_p: Path, chef_p: Path, html_p: Path, extra: Optional[dict] = None) -> dict:
    res = {
        "label": label,
        "recipe_path": recipe_p,
        "chef_path": chef_p,
        "html_path": html_p,
        "recipe": load_json(recipe_p),
        "chef": load_json(chef_p) if chef_p.exists() else {},
        "s3": None,
        "logs": [],
        "fallback_used": False,
    }
    if extra:
        res.update(extra)
    return res


# --------------------------------------------------------------------------- #
# Live pipeline (Mode A)
# --------------------------------------------------------------------------- #
def run_pipeline(upload, servings: int, use_s3: bool) -> Optional[dict]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(upload.name).stem).strip("-") or "video"
    run_dir = RUNS_DIR / f"{stamp}_{safe}_{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)

    video = run_dir / f"{safe}.mp4"
    video.write_bytes(upload.getbuffer())
    recipe_p = run_dir / "recipe.json"
    chef_p = run_dir / "chef_booklet.json"
    html_p = run_dir / "booklet.html"
    tracked = run_dir / "tracked.mp4"
    fallback_csv = run_dir / "uniform_windows.csv"
    logs: List[str] = []
    fallback_used = False

    with st.status("Running Andaaz Se pipeline…", expanded=True) as status:
        # ---- L1 ----
        st.write("**Layer 1** — tracking cooking windows (YOLO + BoT-SORT)…")
        WINDOWS_PARQUET.parent.mkdir(exist_ok=True)
        if WINDOWS_PARQUET.exists():
            try:
                WINDOWS_PARQUET.unlink()  # avoid reading a stale file from a previous video
            except OSError:
                pass
        # Layer 1 writes to a fixed dataset/candidate_windows.parquet (single-user demo path).
        p1 = run_cmd([
            sys.executable, "layer1_tracker.py", "--video", str(video),
            "--conf", "0.15", "--min-dwell-sec", "0.5", "--render-video", str(tracked),
        ])
        logs.append("=== layer1_tracker.py ===\n" + tail(p1.stdout + "\n" + p1.stderr))
        df = read_windows(WINDOWS_PARQUET) if (p1.returncode == 0 and WINDOWS_PARQUET.exists()) else None
        n_tracked = 0 if df is None else len(df)
        windows_path = WINDOWS_PARQUET

        if n_tracked < 2:
            reason = "layer 1 failed" if p1.returncode != 0 else f"only {n_tracked} window(s) found"
            st.write(f"⚠️ {reason} → switching to automatic **{SLICE_SEC:.0f}s uniform fallback**.")
            try:
                n = make_uniform_csv(video, fallback_csv, None if df is None else list(df.columns))
            except Exception as exc:  # noqa: BLE001
                status.update(label="Uniform fallback failed", state="error")
                st.error(f"Could not build fallback windows: {exc}")
                return None
            windows_path, fallback_used = fallback_csv, True
            st.write(f"✅ {n} uniform windows created.")
        else:
            st.write(f"✅ {n_tracked} tracked windows.")

        # ---- L4 ----
        st.write("**Layer 4** — honesty-gated recipe engine (Gemini + audio + `enforce_gate()`)…")
        p4 = run_cmd([
            sys.executable, "layer4_recipe_engine.py", "--video", str(video), "--windows", str(windows_path),
            "--out", str(recipe_p), "--provider", "gemini", "--model", MODEL, "--use-audio",
        ])
        logs.append("=== layer4_recipe_engine.py ===\n" + tail(p4.stdout + "\n" + p4.stderr))
        if p4.returncode != 0 or not recipe_p.exists():
            status.update(label="Layer 4 failed", state="error")
            st.error("Layer 4 failed. Last log lines:")
            st.code(logs[-1])
            return None
        st.write("✅ Telemetry generated and gated.")

        # ---- L5 ----
        st.write("**Layer 5** — composing Chef's Standard Edition, Gap Diff & booklet…")
        p5 = run_cmd([
            sys.executable, "layer5_booklet.py", "--recipe", str(recipe_p), "--video", str(video),
            "--out-html", str(html_p), "--out-json", str(chef_p), "--servings", str(servings), "--model", MODEL,
        ])
        logs.append("=== layer5_booklet.py ===\n" + tail(p5.stdout + "\n" + p5.stderr))
        if p5.returncode != 0 or not html_p.exists():
            status.update(label="Layer 5 failed", state="error")
            st.error("Layer 5 failed. Last log lines:")
            st.code(logs[-1])
            return None
        st.write("✅ Booklet built.")

        res = build_result("Live run", recipe_p, chef_p, html_p, {"logs": logs, "fallback_used": fallback_used})
        if fallback_used:
            res["recipe"].setdefault("meta", {})["windows_source"] = "uniform_fallback"
            res["windows_source"] = "uniform_fallback"

        # ---- AWS ----
        if use_s3:
            st.write("**AWS** — uploading bundle to Amazon S3…")
            res["s3"] = aws_storage.upload_booklet_bundle(str(video), str(recipe_p), str(chef_p), str(html_p))
            st.write(("✅ " if res["s3"]["status"] in ("ok", "partial") else "⚠️ ") + res["s3"]["message"])
        status.update(label="Pipeline complete", state="complete", expanded=False)
    return res


# --------------------------------------------------------------------------- #
# Result rendering (shared by both modes)
# --------------------------------------------------------------------------- #
def render_result(res: dict, key: str) -> None:
    recipe, chef = res["recipe"], res["chef"]
    meta = recipe.get("meta", {}) or {}
    l5 = chef.get("layer5_meta", {}) or {}
    dish = (chef.get("chef_edition", {}) or {}).get("title") or recipe.get("dish_name_inferred") or res["label"]

    st.subheader(dish)
    if res.get("fallback_used"):
        st.caption("Layer 1 found <2 windows → 6s uniform fallback was used.")

    c1, c2, c3, c4 = st.columns(4)
    cov_label = "Window coverage (s)" if meta.get("windows_source") == "uniform_fallback" else "Active cooking (s)"
    c1.metric(cov_label, recipe.get("total_active_cooking_sec", "n/a"))
    c2.metric("Windows analyzed", recipe.get("total_windows", "n/a"))
    c3.metric("Gate violations stripped", meta.get("gate_violations", "n/a"))
    c4.metric("L5 source-tag downgrades (heuristic)", l5.get("source_status_downgrades", "n/a"))

    s3 = res.get("s3")
    if s3:
        if s3["status"] in ("ok", "partial"):
            st.success(s3["message"])
            if s3["urls"].get("html"):
                st.markdown(f"**🔗 Shareable booklet (Amazon S3 presigned, {s3['expires_in'] // 3600}h):**")
                st.code(s3["urls"]["html"], language=None)
                st.link_button("Open booklet from S3", s3["urls"]["html"])
            with st.expander("All S3 artifacts"):
                for name, info in s3["files"].items():
                    st.markdown(f"- **{name}** — `s3://{s3['bucket']}/{info['key']}` · [presigned link]({info['url']})")
        else:
            st.warning(f"Amazon S3: {s3['message']}")

    d1, d2, d3, _ = st.columns([1, 1, 1, 2])
    html_text = res["html_path"].read_text(encoding="utf-8")
    d1.download_button("⬇ booklet.html", html_text, file_name="booklet.html", mime="text/html", key=f"dl_html_{key}")
    d2.download_button(
        "⬇ recipe.json", res["recipe_path"].read_bytes(), file_name="recipe.json",
        mime="application/json", key=f"dl_recipe_{key}",
    )
    if res["chef_path"].exists():
        d3.download_button(
            "⬇ chef_booklet.json", res["chef_path"].read_bytes(), file_name="chef_booklet.json",
            mime="application/json", key=f"dl_chef_{key}",
        )

    st.caption("Tip: open the downloaded HTML in Chrome/Edge → Ctrl+P → Save as PDF (enable background graphics).")
    components.html(html_text, height=900, scrolling=True)

    if res.get("logs"):
        with st.expander("Pipeline logs"):
            for block in res["logs"]:
                st.code(block)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
tab_a, tab_b = st.tabs(["Mode A — Upload & Run Live Pipeline", "Mode B — Instant Sample Gallery"])

with tab_a:
    ok, msg = aws_storage.check_config()
    left, right = st.columns([2, 1])
    with left:
        upload = st.file_uploader("Upload a cooking video (.mp4)", type=["mp4"])
    with right:
        servings = st.number_input("Servings", min_value=1, max_value=24, value=4, step=1)
        use_s3 = st.toggle("Upload bundle to Amazon S3", value=ok, help=msg)
        st.caption(("🟢 " if ok else "🟠 ") + msg)

    if st.button("Generate Verifiable Booklet", type="primary", disabled=upload is None):
        result = run_pipeline(upload, int(servings), use_s3)
        if result:
            st.session_state["live_result"] = result

    if "live_result" in st.session_state:
        render_result(st.session_state["live_result"], "live")

with tab_b:
    st.write("Pre-generated booklets — no waiting, no API calls. Inspect the evidence-locked telemetry, the chef edition and the audit.")
    cols = st.columns(len(SAMPLES))
    for col, (name, files) in zip(cols, SAMPLES.items()):
        if col.button(f"🍲 {name}", use_container_width=True, key=f"sample_{name}"):
            paths = {k: ROOT / v for k, v in files.items()}
            missing = [paths[k].name for k in ("recipe", "html") if not paths[k].exists()]
            if missing:
                st.session_state.pop("sample_result", None)
                st.error(f"Missing sample file(s) in repo: {', '.join(missing)}")
            else:
                st.session_state["sample_result"] = build_result(
                    name, paths["recipe"], paths["chef"], paths["html"]
                )
    if "sample_result" in st.session_state:
        render_result(st.session_state["sample_result"], "sample")
