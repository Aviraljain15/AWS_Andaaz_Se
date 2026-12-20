#!/usr/bin/env python
"""
layer4_recipe_engine.py  --  Layer 4 of Andaaz Se (dish-agnostic, honesty-gated)

For every interaction window it extracts 2-3 keyframes (and optionally the window's audio), asks
Gemini what happened under an evidence rule chosen by the window's honesty label, then ENFORCES
that rule in code (the prompt alone is not trusted):

  Explicit          quantity kept only if the model cites audio / on-screen text, and it parses as a number
  Visually Counted  quantity kept only if the model cites a visual count, and it parses as a number
  Approximate       a rough range string (e.g. "1-2") is kept as-is
  Unverifiable      quantity AND unit are stripped to null no matter what the model returned;
                    the attempt is recorded in `gate_note` and `gate_violation`

Windows without a label are treated as Approximate and flagged (`label_defaulted: true`).
Nothing here is specific to one dish: the dish name is inferred from the steps + a few global frames.

  python layer4_recipe_engine.py --video clip.mp4 --windows dataset/candidate_windows.parquet --out recipe.json --use-audio
Requires: pip install google-genai pandas pyarrow opencv-python pydantic ; ffmpeg on PATH for --use-audio.
GEMINI_API_KEY is read from the environment or a .env file (current dir, then this script's dir).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import pandas as pd
from pydantic import BaseModel

CLASSES = ("Explicit", "Visually Counted", "Approximate", "Unverifiable")
_ALIASES = {re.sub(r"[^a-z]", "", c.lower()): c for c in CLASSES}
LABEL_COLS = ("label", "evidence_class", "honesty_gate_label")

SYSTEM = """You analyse short windows of Indian home-cooking videos (andaaz style: little or no exact measuring; hands and steam often hide the pan; regional utensils such as kadhai, katori, steel spoons, tawa, pressure cooker).
You receive a few frames from ONE window, optionally that window's audio, and an evidence rule you must obey.
Rules for every answer:
- Describe only what THIS window shows or says. Earlier-step context is for continuity only; never copy a quantity from it.
- Name the utensil and ingredient as you see them (any dish, any cuisine). Use null when you cannot tell.
- 'action' is a short verb phrase, e.g. 'stirs grated carrot' or 'pours milk'.
- 'state_change_or_density_note': a visible change in the food (thickening, colour, steam, reduction, bubbling) or null.
- 'evidence_source': where any quantity came from: audio | on_screen_text | visual_count | visual_estimate | none.
- 'evidence_ref': a short audio/on-screen quote or supporting frame timestamp, or null when unavailable.
- 'confidence_reason': one sentence on why you are or are not confident.
- Never invent a number. A null quantity is a correct, welcome answer."""

GATE_RULES = {
    "Explicit": ("EVIDENCE RULE (Explicit): report the quantity and unit exactly as STATED in the audio or shown as text / on a measuring tool "
                 "in this window (evidence_source = audio or on_screen_text). If no explicit statement is present, set quantity null "
                 "and say so in confidence_reason. Never estimate."),
    "Visually Counted": ("EVIDENCE RULE (Visually Counted): count discrete items clearly visible being added or used (an integer, "
                         "evidence_source = visual_count); unit is the item noun (katori, pieces, cloves...). If you cannot count reliably, quantity null."),
    "Approximate": ("EVIDENCE RULE (Approximate): give a rough RANGE as a string such as '1-2' with a unit (tbsp, katori, handful, pinch). "
                    "Never a single precise figure. State in confidence_reason that it is an estimate (evidence_source = visual_estimate)."),
    "Unverifiable": ("EVIDENCE RULE (Unverifiable): this window does NOT contain enough evidence to quantify anything. quantity MUST be null and "
                     "unit MUST be null. You may name the ingredient only if clearly visible. Use confidence_reason to explain what blocks "
                     "measurement (occlusion, steam, off-screen, no addition happening). Do NOT guess."),
}


class StepOut(BaseModel):
    utensil: Optional[str] = None
    ingredient: Optional[str] = None
    action: str
    quantity: Optional[str] = None
    unit: Optional[str] = None
    evidence_source: Literal["audio", "on_screen_text", "visual_count", "visual_estimate", "none"] = "none"
    evidence_ref: Optional[str] = None
    state_change_or_density_note: Optional[str] = None
    confidence_reason: str


class DishOut(BaseModel):
    dish_name: str


# ======================================================================================
# Small utilities
# ======================================================================================
def load_env() -> None:
    for d in (Path.cwd(), Path(__file__).resolve().parent):
        p = d / ".env"
        if p.is_file():
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip("'\""))
            return


def norm_label(v: Any) -> Optional[str]:
    if v is None or (isinstance(v, float) and v != v):
        return None
    return _ALIASES.get(re.sub(r"[^a-z]", "", str(v).lower()))


def parse_number(s: Optional[str]) -> Optional[float]:
    """'2' -> 2.0, '1.5' -> 1.5, '1/2' -> 0.5, '1 1/2' -> 1.5; anything else -> None."""
    if s is None:
        return None
    t = str(s).strip()
    m = re.fullmatch(r"(?:(\d+)\s+)?(\d+)\s*/\s*(\d+)", t)
    if m and int(m.group(3)) != 0:
        return int(m.group(1) or 0) + int(m.group(2)) / int(m.group(3))
    try:
        return float(t)
    except ValueError:
        return None


def union_seconds(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_e is not None else 0.0)


def load_windows(path: Path, video_id_arg: Optional[str], stem: str) -> tuple[pd.DataFrame, str]:
    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    for c in ("start_sec", "end_sec"):
        if c not in df.columns:
            raise SystemExit(f"[error] {path} has no '{c}' column")
    vid = video_id_arg or stem
    if "video_id" in df.columns:
        ids = df["video_id"].astype(str)
        if (ids == vid).any():
            df = df[ids == vid]
        elif ids.nunique() == 1:
            vid = ids.iloc[0]
            print(f"[warn] video_id '{stem}' not in windows file; using its only video_id '{vid}'")
        else:
            raise SystemExit(f"[error] windows file has video_ids {sorted(ids.unique())[:5]}; pass --video-id")
    if "window_id" not in df.columns:
        df = df.assign(window_id=[f"{vid}_w{i:03d}" for i in range(len(df))])
    col = next((c for c in LABEL_COLS if c in df.columns), None)
    labels = df[col].map(norm_label) if col else pd.Series([None] * len(df), index=df.index)
    if "label_source" in df.columns:
        label_sources = df["label_source"].fillna("input_label").astype(str)
        label_sources = label_sources.mask(label_sources.str.strip() == "", "input_label")
    else:
        label_sources = pd.Series(["input_label"] * len(df), index=df.index)
    label_sources = label_sources.mask(labels.isna(), "default_approximate")
    df = df.assign(
        _label=labels.fillna("Approximate"),
        _defaulted=labels.isna(),
        _label_source=label_sources,
    )
    return df.sort_values("start_sec").reset_index(drop=True), vid


# ======================================================================================
# Media extraction
# ======================================================================================
def grab_frames(cap: cv2.VideoCapture, fps: float, n_total: int, s: float, e: float, n: int, max_w: int) -> list[tuple[float, bytes]]:
    out = []
    for i in range(n):
        t = s + (e - s) * (i + 0.5) / n
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(n_total - 1, 0), int(t * fps)))
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if w > max_w:
            frame = cv2.resize(frame, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
        out.append((t, cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])[1].tobytes()))
    return out


def video_has_audio(video: Path) -> bool:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(video)], capture_output=True, text=True, errors="replace")
    return "Audio:" in r.stderr


def extract_audio(video: Path, s: float, e: float) -> Optional[bytes]:
    """16 kHz mono WAV of [s, e] via a temp file (pipes give WAV headers some decoders reject). None on failure."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "w.wav"
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.3f}", "-t", f"{e - s:.3f}", "-i", str(video),
                            "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out)], capture_output=True)
        if r.returncode != 0 or not out.exists() or out.stat().st_size < 2000:
            return None
        return out.read_bytes()


# ======================================================================================
# Gemini
# ======================================================================================
def build_client():
    from google import genai
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("[error] GEMINI_API_KEY not found in the environment or .env")
    return genai.Client(api_key=key)


def call_gemini(client, model: str, system: str, text: str, images: list[tuple[float, bytes]],
                audio: Optional[bytes], schema: type[BaseModel]) -> Any:
    from google.genai import types
    parts = [types.Part.from_text(text=text)]
    for t, jpg in images:
        parts += [types.Part.from_text(text=f"Frame at t={t:.1f}s:"), types.Part.from_bytes(data=jpg, mime_type="image/jpeg")]
    if audio:
        parts += [types.Part.from_text(text="Audio of this window (with padding):"), types.Part.from_bytes(data=audio, mime_type="audio/wav")]
    last: Optional[Exception] = None
    for attempt in range(3):
        try:
            r = client.models.generate_content(
                model=model, contents=[types.Content(role="user", parts=parts)],
                config=types.GenerateContentConfig(system_instruction=system, temperature=0.0,
                                                   response_mime_type="application/json", response_schema=schema))
            return schema.model_validate_json(r.text)
        except Exception as exc:  # network, quota, malformed JSON
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{type(last).__name__}: {last}")


# ======================================================================================
# Honesty gate (enforced in code)
# ======================================================================================
def enforce_gate(label: str, out: StepOut) -> tuple[Any, Optional[str], Optional[str], bool]:
    """Returns (quantity, unit, gate_note, violated). `violated` = the model emitted a number the label forbids."""
    q, unit = out.quantity, out.unit
    if label == "Unverifiable":
        if q is not None or unit is not None:
            attempted = " ".join(x for x in (q, unit) if x)
            return None, None, f"model attempted '{attempted}'; stripped by hard gate", True
        return None, None, None, False
    if q is None:
        return None, None, None, False
    if label == "Explicit" and out.evidence_source not in ("audio", "on_screen_text"):
        return None, None, f"Explicit label but evidence_source={out.evidence_source}; '{q}' dropped (no stated quantity cited)", True
    if label == "Visually Counted" and out.evidence_source != "visual_count":
        return None, None, f"Visually Counted label but evidence_source={out.evidence_source}; '{q}' dropped (no count cited)", True
    if label in ("Explicit", "Visually Counted"):
        num = parse_number(q)
        if label == "Visually Counted" and (num is None or not math.isfinite(num) or not num.is_integer()):
            return None, None, f"Visually Counted quantity '{q}' must be a whole-number count; quantity and unit stripped", True
        if num is not None and not math.isfinite(num):
            return None, unit, f"non-finite quantity '{q}' dropped for a {label} claim", True
        if num is None:
            return None, unit, f"non-numeric quantity '{q}' dropped for a {label} claim", True
        return (int(num) if num == int(num) else num), unit, None, False
    return q, unit, None, False  # Approximate: keep the range string


# ======================================================================================
# Main
# ======================================================================================
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Layer 4: honesty-gated recipe timeline from a cooking video + candidate windows.")
    p.add_argument("--video", required=True)
    p.add_argument("--windows", required=True, help=".parquet or .csv of candidate/labeled windows")
    p.add_argument("--out", default="recipe_timeline.json")
    p.add_argument("--provider", choices=["gemini"], default="gemini")
    p.add_argument("--model", default="gemini-2.5-flash")
    p.add_argument("--video-id", default=None)
    p.add_argument("--frames-per-window", type=int, choices=[2, 3], default=3)
    p.add_argument("--max-width", type=int, default=768)
    p.add_argument("--use-audio", action="store_true", help="send each window's audio (+/- --audio-pad s) to the model")
    p.add_argument("--audio-pad", type=float, default=1.0)
    p.add_argument("--max-windows", type=int, default=None, help="process only the first N windows (cheap test)")
    p.add_argument("--dry-run", action="store_true", help="extract media and build prompts but make no API calls")
    return p.parse_args(argv)


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = parse_args(argv)
    load_env()
    video = Path(args.video)
    if not video.is_file():
        print(f"[error] video not found: {video.resolve()}")
        return 2
    df, video_id = load_windows(Path(args.windows), args.video_id, video.stem)
    if args.max_windows:
        df = df.head(args.max_windows)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_total / fps

    use_audio = args.use_audio
    if use_audio and not shutil.which("ffmpeg"):
        print("[warn] ffmpeg not on PATH; continuing without audio")
        use_audio = False
    if use_audio and not video_has_audio(video):
        print("[warn] video has no audio track; continuing without audio (Explicit claims can only come from on-screen text)")
        use_audio = False
    client = None if args.dry_run else build_client()
    n_def = int(df["_defaulted"].sum())
    if n_def:
        print(f"[warn] {n_def}/{len(df)} windows have no label -> defaulted to Approximate (flagged label_defaulted=true)")

    steps: list[dict] = []
    for i, w in df.iterrows():
        s, e = min(max(0.0, float(w["start_sec"])), duration), min(duration, float(w["end_sec"]))
        label, defaulted = str(w["_label"]), bool(w["_defaulted"])
        base = {"window_id": str(w["window_id"]), "start_sec": round(s, 2), "end_sec": round(e, 2),
                "duration_sec": round(max(0.0, e - s), 2), "honesty_gate_label": label, "label_defaulted": defaulted,
                "label_source": w.get("_label_source", "input_label"), "evidence_source": None, "evidence_ref": None}
        if e <= s:
            steps.append({**base, "utensil": None, "ingredient": None, "action": None, "quantity": None, "unit": None,
                          "state_change_or_density_note": None, "confidence_reason": "window outside video duration; skipped",
                          "gate_note": None, "gate_violation": False})
            continue
        frames = grab_frames(cap, fps, n_total, s, e, args.frames_per_window, args.max_width)
        audio = extract_audio(video, max(0.0, s - args.audio_pad), min(duration, e + args.audio_pad)) if use_audio else None
        prev = "; ".join(f"{st['action']} ({st['ingredient'] or 'unknown ingredient'})" for st in steps[-2:] if st.get("action"))
        trig = w.get("trigger_event") if "trigger_event" in df.columns else None
        text = (f"{GATE_RULES[label]}\n\nWindow {base['window_id']}: {s:.1f}s to {e:.1f}s of the video. "
                f"Tracker hint (what the detector saw, NOT evidence): {trig if isinstance(trig, str) else 'none'}. "
                f"{len(frames)} frames follow" + (", then the window's audio." if audio else ". No audio is available for this window.")
                + (f"\nPrevious steps (continuity only, never a source of quantities): {prev}" if prev else ""))
        row: dict[str, Any] = {"utensil": None, "ingredient": None, "action": None, "quantity": None, "unit": None,
                               "evidence_source": None, "evidence_ref": None, "state_change_or_density_note": None,
                               "confidence_reason": None, "gate_note": None, "gate_violation": False}
        if not frames:
            row["confidence_reason"] = "could not decode any frame in this window"
        elif args.dry_run:
            row["confidence_reason"] = f"dry run: {len(frames)} frames, audio={'yes' if audio else 'no'}, prompt {len(text)} chars"
        else:
            try:
                out: StepOut = call_gemini(client, args.model, SYSTEM, text, frames, audio, StepOut)
                q, unit, note, violated = enforce_gate(label, out)
                out_fields = out.model_dump()
                row.update({"utensil": out.utensil, "ingredient": out.ingredient, "action": out.action, "quantity": q, "unit": unit,
                            "evidence_source": out_fields.get("evidence_source"), "evidence_ref": out_fields.get("evidence_ref"),
                            "state_change_or_density_note": out.state_change_or_density_note,
                            "confidence_reason": out.confidence_reason, "gate_note": note, "gate_violation": violated})
            except Exception as exc:
                row["confidence_reason"] = f"model call failed: {exc}"
        steps.append({**base, **row})
        print(f"  [{i + 1}/{len(df)}] {base['window_id']} {label}{'*' if defaulted else ''}: {row['action'] or row['confidence_reason']}")
    cap.release()

    dish = "unknown"
    done = [st for st in steps if st.get("action")]
    if client is not None and done:
        gcap = cv2.VideoCapture(str(video))
        gframes = grab_frames(gcap, fps, n_total, 0.0, duration, 3, args.max_width)
        gcap.release()
        listing = "\n".join(f"- {st['utensil'] or '?'} | {st['ingredient'] or '?'} | {st['action']}" for st in done)
        try:
            dish = call_gemini(client, args.model, "You name dishes from cooking evidence. Answer with the most likely dish name only "
                               "(e.g. 'Gajar ka Halwa'); if truly unclear answer 'unknown'.",
                               f"Cooking steps observed (utensil | ingredient | action):\n{listing}", gframes, None, DishOut).dish_name
        except Exception as exc:
            print(f"[warn] dish-name call failed: {exc}")

    result = {
        "video_id": video_id, "dish_name_inferred": dish, "total_windows": len(steps),
        "total_active_cooking_sec": round(union_seconds([(st["start_sec"], st["end_sec"]) for st in steps if st["duration_sec"] > 0]), 2),
        "steps": steps,
        "meta": {"provider": args.provider, "model": args.model, "audio_used": use_audio, "dry_run": args.dry_run,
                 "labels_defaulted": n_def, "gate_violations": sum(bool(st["gate_violation"]) for st in steps),
                 "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    def cut(x: Any, n: int) -> str:
        x = "-" if x is None else str(x)
        return x if len(x) <= n else x[: n - 1] + "~"
    print(f"\nDish: {dish} | video: {video_id} | windows: {len(steps)} | active cooking: {result['total_active_cooking_sec']}s "
          f"| gate violations stripped/dropped: {result['meta']['gate_violations']}")
    print(f"{'window':<22}{'time (s)':<15}{'gate label':<19}{'ingredient':<16}{'action':<28}{'qty':<10}{'unit':<8}")
    print("-" * 118)
    for st in steps:
        lab = st["honesty_gate_label"] + ("*" if st["label_defaulted"] else "")
        print(f"{cut(st['window_id'], 21):<22}{st['start_sec']:>6.1f}-{st['end_sec']:<7.1f}{lab:<19}{cut(st['ingredient'], 15):<16}"
              f"{cut(st['action'], 27):<28}{cut(st['quantity'], 9):<10}{cut(st['unit'], 7):<8}")
    print("(* = label missing, defaulted to Approximate)\n[saved] " + str(Path(args.out).resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
