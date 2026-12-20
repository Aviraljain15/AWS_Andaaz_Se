#!/usr/bin/env python3
"""
layer5_booklet.py  --  Andaaz Se, Layer 5: Dual-Edition Recipe Booklet

Takes the honesty-gated telemetry from layer4_recipe_engine.py and produces:
  * chef_booklet.json  (structured Chef's Standard Edition + Gap Diff)
  * booklet.html       (self-contained, print-ready, evidence-locked booklet)

Honesty principles enforced IN CODE (not just in the prompt):
  - The original recipe.json is never mutated (deep-copied, read-only).
  - Servings are overwritten with the CLI value after the model responds.
  - Any ingredient the model labels "verified_from_video" must be backed by a
    non-violating Explicit / Visually Counted step with a quantity; otherwise
    it is downgraded and the downgrade is counted in the audit footer.
"""
from __future__ import annotations

import argparse
import base64
import copy
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Pydantic schemas (strict structured output)
# --------------------------------------------------------------------------- #
SourceStatus = Literal["verified_from_video", "converted_from_andaaz", "chef_completed"]
GateLabel = Literal["Explicit", "Visually Counted", "Approximate", "Unverifiable", "Not in video"]


class IngredientRow(BaseModel):
    ingredient: str
    metric_qty: str = Field(description="Numeric string such as '250' or '0.5', or 'to taste'.")
    metric_unit: str = Field(description="g, ml, tsp, tbsp, pcs, or '' when qty is 'to taste'.")
    household_equiv: str = Field(description="Household measure, e.g. '1 cup' or '2 tbsp'.")
    prep_note: str = Field(description="e.g. 'grated', 'finely chopped'. Empty string if none.")
    source_status: SourceStatus


class MethodStep(BaseModel):
    step_no: int
    instruction: str
    heat_level: str = Field(description="e.g. 'Low', 'Medium-high', 'Off-heat'.")
    doneness_cue: str = Field(description="Visual / texture / aroma marker that signals the step is done.")
    chef_tip: str = Field(description="One short tip. Empty string if none.")


class ChefEdition(BaseModel):
    title: str
    cuisine_region: str
    difficulty: Literal["Easy", "Medium", "Hard"]
    prep_time_min: int
    cook_time_min: int
    servings: int
    headnote: str
    ingredients: List[IngredientRow]
    method: List[MethodStep]


class GapRow(BaseModel):
    ingredient_or_step: str
    video_observed: str
    video_gate_label: GateLabel
    chef_standard: str
    delta_reason: str


class ChefBookletOut(BaseModel):
    chef_edition: ChefEdition
    gap_diff: List[GapRow]


# --------------------------------------------------------------------------- #
# Environment / API key
# --------------------------------------------------------------------------- #
def _parse_env_file(path: Path) -> dict:
    out = {}
    try:
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.lower().startswith("export "):
                line = line[7:]
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def load_gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"):
            if candidate.exists():
                key = _parse_env_file(candidate).get("GEMINI_API_KEY")
                if key:
                    break
    if not key:
        sys.exit("ERROR: GEMINI_API_KEY not found in environment or .env")
    # google-genai prefers GOOGLE_API_KEY if both are set; remove it to avoid conflicts.
    os.environ.pop("GOOGLE_API_KEY", None)
    return key


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def e(x) -> str:
    return "" if x is None else html.escape(str(x))


def mmss(sec) -> str:
    try:
        s = max(0, int(round(float(sec))))
    except (TypeError, ValueError):
        return "--:--"
    return f"{s // 60:02d}:{s % 60:02d}"


def slug(label: str) -> str:
    return re.sub(r"[^a-z]+", "-", (label or "").lower()).strip("-") or "unknown"


def _tok(s: str) -> set:
    return {t for t in re.findall(r"[a-z]+", (s or "").lower()) if len(t) > 2}


def _has_qty(q) -> bool:
    return q not in (None, "", 0, "0", "null", "None")


# --------------------------------------------------------------------------- #
# Gemini call (ONE logical call, 3 retries w/ exponential backoff)
# --------------------------------------------------------------------------- #
def build_prompt(recipe: dict, servings: int) -> str:
    slim_steps = []
    for s in recipe.get("steps", []):
        slim_steps.append({
            "window_id": s.get("window_id"),
            "time": f"{mmss(s.get('start_sec'))}-{mmss(s.get('end_sec'))}",
            "gate_label": s.get("honesty_gate_label"),
            "utensil": s.get("utensil"),
            "ingredient": s.get("ingredient"),
            "action": s.get("action"),
            "quantity": s.get("quantity"),
            "unit": s.get("unit"),
            "state_note": s.get("state_change_or_density_note"),
            "gate_violation_stripped": s.get("gate_violation"),
            "gate_note": s.get("gate_note"),
        })
    telemetry = json.dumps(
        {
            "dish_name_inferred": recipe.get("dish_name_inferred"),
            "total_active_cooking_sec": recipe.get("total_active_cooking_sec"),
            "steps": slim_steps,
        },
        ensure_ascii=False,
        indent=1,
    )
    return f"""You are a professional Indian recipe developer and test-kitchen editor.
Below is honesty-gated telemetry extracted from a cooking video by an automated pipeline ("Andaaz Se").
Labels: Explicit (quantity stated in audio/text), Visually Counted (countable on screen),
Approximate (eyeballed), Unverifiable (no reliable quantity).
Steps with gate_violation_stripped=true had a hallucinated number removed; treat that quantity as unknown.

TASK: Produce a reliable, standardized kitchen recipe for {servings} servings plus a gap diff.

RULES:
1. Never claim the video showed something that the telemetry does not contain.
2. Ingredient source_status:
   - "verified_from_video": quantity came directly from an Explicit or Visually Counted step (convert units only).
   - "converted_from_andaaz": ingredient/action seen in the video but its quantity was Approximate/Unverifiable/missing and you converted it into a metric estimate.
   - "chef_completed": not seen in the video at all (e.g. salt, water, standard tempering) and added by chef knowledge to make the recipe complete.
3. Scale quantities sensibly to {servings} servings. Use metric (g, ml, tsp, tbsp, pcs) with a household equivalent.
4. Method: crisp numbered steps, each with a heat level, a visual/texture/aroma doneness cue, and a short chef tip (empty string if none).
5. prep_time_min and cook_time_min are realistic full-kitchen estimates, not the video's active cooking time.
6. gap_diff: one row per ingredient or step where the video was vague, approximate, unverifiable, or silent.
   video_observed must quote what the telemetry actually said (or "Not shown" if absent);
   video_gate_label must be the telemetry's label, or "Not in video";
   delta_reason must explain concretely how the vague input became a reliable instruction.
7. Keep the dish authentic to its Indian regional tradition. Return JSON only.

TELEMETRY:
{telemetry}
"""


def call_gemini(api_key: str, model: str, prompt: str, retries: int = 3) -> ChefBookletOut:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ChefBookletOut,
                    temperature=0.3,
                ),
            )
            parsed = getattr(resp, "parsed", None)
            if isinstance(parsed, ChefBookletOut):
                return parsed
            return ChefBookletOut.model_validate_json(resp.text)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                wait = 2 ** attempt
                print(f"  [retry {attempt}/{retries - 1}] {type(exc).__name__}: {exc} -> sleeping {wait}s")
                time.sleep(wait)
    sys.exit(f"ERROR: Gemini call failed after {retries} attempts: {last_err}")


# --------------------------------------------------------------------------- #
# Code-enforced honesty audit on the model's source_status claims
# --------------------------------------------------------------------------- #
def enforce_source_status(out: ChefBookletOut, recipe: dict) -> int:
    evidence = []
    for st in recipe.get("steps", []):
        ing = st.get("ingredient")
        if not ing:
            continue
        strong = (
            st.get("honesty_gate_label") in ("Explicit", "Visually Counted")
            and not st.get("gate_violation")
            and _has_qty(st.get("quantity"))
        )
        evidence.append((_tok(str(ing)), strong))

    downgrades = 0
    for row in out.chef_edition.ingredients:
        toks = _tok(row.ingredient)
        matches = [strong for t, strong in evidence if t & toks]
        if row.source_status == "verified_from_video" and not any(matches):
            row.source_status = "converted_from_andaaz" if matches else "chef_completed"
            downgrades += 1
        elif row.source_status == "converted_from_andaaz" and not matches:
            row.source_status = "chef_completed"
            downgrades += 1
    return downgrades


# --------------------------------------------------------------------------- #
# Keyframes
# --------------------------------------------------------------------------- #
def extract_keyframes(video_path: Path, steps: list, max_width: int = 420) -> dict:
    """Return {window_id: data_uri} for the midpoint of each step. Never raises."""
    thumbs: dict = {}
    try:
        import cv2
    except ImportError:
        print("  [warn] opencv-python not installed; skipping keyframes.")
        return thumbs
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [warn] Could not open video {video_path}; skipping keyframes.")
        return thumbs
    try:
        for st in steps:
            try:
                mid = (float(st["start_sec"]) + float(st["end_sec"])) / 2.0
                cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                h, w = frame.shape[:2]
                if w > max_width:
                    frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    thumbs[st.get("window_id")] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] keyframe failed for window {st.get('window_id')}: {exc}")
    finally:
        cap.release()
    return thumbs


# --------------------------------------------------------------------------- #
# HTML rendering
# --------------------------------------------------------------------------- #
CSS = """
:root{--ink:#1c1917;--muted:#78716c;--line:#e7e5e4;--paper:#fffdf9;--accent:#9a3412;
--em-bg:#d1fae5;--em-fg:#065f46;--bl-bg:#dbeafe;--bl-fg:#1e40af;--am-bg:#fef3c7;--am-fg:#92400e;
--sl-bg:#e2e8f0;--sl-fg:#334155;--vi-bg:#ede9fe;--vi-fg:#5b21b6}
*{box-sizing:border-box}
body{margin:0;background:#f5f5f4;color:var(--ink);font-family:"Segoe UI",Helvetica,Arial,sans-serif;line-height:1.5;
-webkit-print-color-adjust:exact;print-color-adjust:exact}
.page{max-width:900px;margin:24px auto;background:var(--paper);padding:40px 48px;border:1px solid var(--line);
box-shadow:0 2px 12px rgba(0,0,0,.06)}
h1,h2,h3{font-family:Georgia,"Times New Roman",serif;margin:0}
.cover{border-bottom:3px double var(--accent);padding-bottom:18px;margin-bottom:22px}
.kicker{font-size:11px;letter-spacing:.18em;text-transform:uppercase;color:var(--accent);font-weight:600}
.cover h1{font-size:40px;line-height:1.1;margin:6px 0 12px}
.pills{display:flex;flex-wrap:wrap;gap:8px}
.pill{font-size:12px;padding:4px 11px;border-radius:999px;background:#f5f5f4;border:1px solid var(--line);color:#44403c}
.pill.audit{background:var(--em-bg);color:var(--em-fg);border-color:#6ee7b7;font-weight:600}
.pill.audit.warn{background:var(--am-bg);color:var(--am-fg);border-color:#fcd34d}
h2.sec{font-size:24px;color:var(--accent);margin-bottom:4px}
.sub{color:var(--muted);font-size:13px;margin:0 0 18px}
.badge{display:inline-block;font-size:11px;font-weight:700;padding:2px 9px;border-radius:6px;letter-spacing:.02em;white-space:nowrap}
.b-explicit,.s-verified-from-video{background:var(--em-bg);color:var(--em-fg)}
.b-visually-counted,.s-converted-from-andaaz{background:var(--bl-bg);color:var(--bl-fg)}
.b-approximate{background:var(--am-bg);color:var(--am-fg)}
.b-unverifiable{background:var(--sl-bg);color:var(--sl-fg)}
.b-not-in-video{background:#fff;color:var(--muted);border:1px dashed #a8a29e}
.s-chef-completed{background:var(--vi-bg);color:var(--vi-fg)}
.legend{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px;font-size:12px;align-items:center;color:var(--muted)}
.card{display:flex;gap:16px;border:1px solid var(--line);border-radius:10px;padding:12px;margin-bottom:12px;background:#fff;
break-inside:avoid;page-break-inside:avoid}
.thumb{flex:0 0 190px}
.thumb img{width:100%;border-radius:6px;display:block}
.thumb .ph{height:110px;border-radius:6px;background:repeating-linear-gradient(45deg,#f5f5f4,#f5f5f4 8px,#fafaf9 8px,#fafaf9 16px);
display:flex;align-items:center;justify-content:center;font-size:11px;color:var(--muted)}
.cbody{flex:1;min-width:0}
.ctop{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px}
.ts{font-family:Consolas,monospace;font-size:13px;font-weight:700}
.wid{font-size:11px;color:var(--muted);margin-left:6px}
.kv{font-size:13px;margin:2px 0}.kv b{color:#57534e;font-weight:600}
.note{margin-top:6px;font-size:12px;padding:6px 9px;border-left:3px solid #dc2626;background:#fef2f2;color:#7f1d1d;border-radius:0 6px 6px 0}
.conf{font-size:12px;color:var(--muted);margin-top:4px;font-style:italic}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);border-bottom:2px solid var(--ink);padding:6px 8px}
td{padding:8px;border-bottom:1px solid var(--line);vertical-align:top}
tr{break-inside:avoid;page-break-inside:avoid}
.headnote{font-family:Georgia,serif;font-size:15px;font-style:italic;color:#44403c;margin:8px 0 14px;border-left:3px solid var(--accent);padding-left:12px}
.meta-row{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px}
ol.method{padding:0;list-style:none;margin:0}
ol.method li{display:flex;gap:14px;padding:12px 0;border-bottom:1px solid var(--line);break-inside:avoid;page-break-inside:avoid}
.num{flex:0 0 34px;height:34px;border-radius:50%;background:var(--accent);color:#fff;font-family:Georgia,serif;font-weight:700;
display:flex;align-items:center;justify-content:center}
.mi{font-size:14px}
.cues{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.cue{font-size:12px;padding:3px 9px;border-radius:6px;background:#f5f5f4}
.cue.heat{background:#ffedd5;color:#9a3412}.cue.done{background:var(--em-bg);color:var(--em-fg)}.cue.tip{background:#fef9c3;color:#713f12}
.audit-foot{margin-top:26px;padding:14px 16px;border:1px solid var(--line);border-radius:10px;background:#fafaf9;font-size:12px;color:#44403c}
.audit-foot h3{font-size:14px;margin-bottom:6px;color:var(--ink)}
.audit-foot code{font-family:Consolas,monospace;background:#fff;border:1px solid var(--line);padding:1px 5px;border-radius:4px}
.chain{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:6px 0 10px}
.chain span.node{background:#fff;border:1px solid var(--line);border-radius:6px;padding:3px 8px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px 18px}
@page{size:A4;margin:12mm}
@media print{
body{background:#fff}
.page{max-width:none;margin:0;border:none;box-shadow:none;padding:0;page-break-after:always;break-after:page}
.page:last-of-type{page-break-after:auto;break-after:auto}
.thumb{flex-basis:160px}
}
@media (max-width:640px){.page{padding:22px}.card{flex-direction:column}.thumb{flex-basis:auto}.grid{grid-template-columns:1fr}}
"""


def render_timeline_card(st: dict, thumb: Optional[str]) -> str:
    label = st.get("honesty_gate_label") or "Unverifiable"
    img = f'<img src="{thumb}" alt="Keyframe for window {e(st.get("window_id"))}">' if thumb else '<div class="ph">no keyframe</div>'
    qty = ""
    if _has_qty(st.get("quantity")):
        qty = f'{e(st.get("quantity"))} {e(st.get("unit") or "")}'.strip()
    rows = [
        ("Utensil", st.get("utensil")),
        ("Ingredient", st.get("ingredient")),
        ("Action", st.get("action")),
        ("Quantity", qty or None),
        ("Label source", st.get("label_source")),
        ("Evidence", st.get("evidence_source")),
        ("State / density", st.get("state_change_or_density_note")),
    ]
    kv = "".join(f'<div class="kv"><b>{k}:</b> {e(v)}</div>' for k, v in rows if v not in (None, ""))
    flags = ""
    if st.get("label_defaulted"):
        flags += ' <span class="badge b-unverifiable" title="Label defaulted by engine">defaulted</span>'
    note = ""
    if st.get("gate_note") or st.get("gate_violation"):
        note = f'<div class="note"><b>Gate:</b> {e(st.get("gate_note") or "Hallucinated value stripped by code-enforced gate.")}</div>'
    conf = f'<div class="conf">{e(st.get("confidence_reason"))}</div>' if st.get("confidence_reason") else ""
    return f"""
<div class="card">
  <div class="thumb">{img}</div>
  <div class="cbody">
    <div class="ctop">
      <div><span class="ts">{mmss(st.get("start_sec"))} &rarr; {mmss(st.get("end_sec"))}</span>
      <span class="wid">window #{e(st.get("window_id"))} &middot; {e(st.get("duration_sec"))}s</span></div>
      <div><span class="badge b-{slug(label)}">{e(label)}</span>{flags}</div>
    </div>
    {kv}{conf}{note}
  </div>
</div>"""


def render_html(recipe: dict, out: ChefBookletOut, thumbs: dict, downgrades: int, cli_model: str) -> str:
    meta = recipe.get("meta", {}) or {}
    steps = recipe.get("steps", [])
    ce = out.chef_edition
    violations = meta.get("gate_violations")
    if violations is None:
        violations = sum(1 for s in steps if s.get("gate_violation"))
    defaulted = meta.get("labels_defaulted")
    if defaulted is None:
        defaulted = sum(1 for s in steps if s.get("label_defaulted"))
    active = recipe.get("total_active_cooking_sec")
    windows = recipe.get("total_windows", len(steps))
    audit_cls = "pill audit" + ("" if violations == 0 else " warn")

    cover = f"""
<div class="cover">
  <div class="kicker">Andaaz Se &middot; Verifiable Recipe Booklet</div>
  <h1>{e(ce.title)}</h1>
  <div class="pills">
    <span class="pill">Active cooking: {e(active)}s</span>
    <span class="pill">{e(windows)} windows analyzed</span>
    <span class="pill">Serves {e(ce.servings)}</span>
    <span class="pill">Difficulty: {e(ce.difficulty)}</span>
    <span class="pill">{e(ce.cuisine_region)}</span>
    <span class="{audit_cls}">Honesty Gate Audit: {e(violations)} violation{'s' if violations != 1 else ''} stripped</span>
  </div>
</div>"""

    legend = ('<div class="legend"><b>Honesty Gate:</b>'
              '<span class="badge b-explicit">Explicit</span> stated in audio/on-screen text'
              '<span class="badge b-visually-counted">Visually Counted</span> countable on screen'
              '<span class="badge b-approximate">Approximate</span> VLM estimate'
              '<span class="badge b-unverifiable">Unverifiable</span> no reliable number</div>')

    page1 = f"""
<section class="page">
  {cover}
  <h2 class="sec">Page 1 &mdash; As Seen in the Video</h2>
  <p class="sub">Policy-filtered extraction: Explicit values are model-reported from audio/on-screen text; Visually Counted values are model-reported visual counts; Approximate values are VLM estimates; Unverifiable entries carry no reliable number. This is not independent verification.</p>
  {legend}
  {''.join(render_timeline_card(s, thumbs.get(s.get("window_id"))) for s in steps)}
</section>"""

    ing_rows = "".join(
        f"""<tr><td><b>{e(r.ingredient)}</b></td>
<td>{e(r.metric_qty)} {e(r.metric_unit)}</td><td>{e(r.household_equiv)}</td><td>{e(r.prep_note)}</td>
<td><span class="badge s-{slug(r.source_status)}">{e(r.source_status.replace('_', ' '))}</span></td></tr>"""
        for r in ce.ingredients
    )
    method = "".join(
        f"""<li><div class="num">{e(m.step_no)}</div><div class="mi">{e(m.instruction)}
<div class="cues">
{f'<span class="cue heat">Heat: {e(m.heat_level)}</span>' if m.heat_level else ''}
{f'<span class="cue done">Done when: {e(m.doneness_cue)}</span>' if m.doneness_cue else ''}
{f'<span class="cue tip">Chef tip: {e(m.chef_tip)}</span>' if m.chef_tip else ''}
</div></div></li>"""
        for m in ce.method
    )
    page2 = f"""
<section class="page">
  <h2 class="sec">Page 2 &mdash; Chef&rsquo;s Standard Edition</h2>
  <p class="sub">Model-authored standard recipe. Ingredient source tags are checked against telemetry with a heuristic keyword match, not independent verification.</p>
  <div class="headnote">{e(ce.headnote)}</div>
  <div class="meta-row">
    <span class="pill">Prep {e(ce.prep_time_min)} min</span><span class="pill">Cook {e(ce.cook_time_min)} min</span>
    <span class="pill">Serves {e(ce.servings)}</span><span class="pill">{e(ce.difficulty)}</span>
    <span class="pill">{e(ce.cuisine_region)}</span>
  </div>
  <div class="legend"><b>Ingredient source:</b>
    <span class="badge s-verified-from-video">verified from video</span> matched to explicit/count telemetry by heuristic
    <span class="badge s-converted-from-andaaz">converted from andaaz</span> seen, quantity estimated
    <span class="badge s-chef-completed">chef completed</span> chef knowledge</div>
  <table><thead><tr><th>Ingredient</th><th>Metric</th><th>Household</th><th>Prep</th><th>Source</th></tr></thead>
  <tbody>{ing_rows}</tbody></table>
  <h3 style="margin:24px 0 6px;font-size:20px">Method</h3>
  <ol class="method">{method}</ol>
</section>"""

    gap_rows = "".join(
        f"""<tr><td><b>{e(g.ingredient_or_step)}</b></td><td>{e(g.video_observed)}</td>
<td><span class="badge b-{slug(g.video_gate_label)}">{e(g.video_gate_label)}</span></td>
<td>{e(g.chef_standard)}</td><td>{e(g.delta_reason)}</td></tr>"""
        for g in out.gap_diff
    )
    page3 = f"""
<section class="page">
  <h2 class="sec">Page 3 &mdash; Video vs. Chef Gap Diff</h2>
  <p class="sub">Shows the model's proposed standardization against telemetry; source-tag downgrades use heuristic keyword matching.</p>
  <table><thead><tr><th>Item</th><th>Video observed</th><th>Gate</th><th>Chef standard</th><th>Why it changed</th></tr></thead>
  <tbody>{gap_rows}</tbody></table>
  <div class="audit-foot">
    <h3>Pipeline Audit</h3>
    <div class="chain">
      <span class="node">L1 Tracker &middot; YOLO26 + BoT-SORT (uniform-grid fallback)</span>&rarr;
      <span class="node">L4 Honesty-Gated VLM &middot; <code>{e(meta.get('model', 'n/a'))}</code> + <code>enforce_gate()</code></span>&rarr;
      <span class="node">L5 Chef Composer &middot; <code>{e(cli_model)}</code></span>
    </div>
    <div class="grid">
      <div><b>Provider:</b> {e(meta.get('provider', 'n/a'))}</div>
      <div><b>Audio used:</b> {e(meta.get('audio_used', 'n/a'))}</div>
      <div><b>Dry run:</b> {e(meta.get('dry_run', 'n/a'))}</div>
      <div><b>Labels defaulted:</b> {e(defaulted)}</div>
      <div><b>Gate violations stripped:</b> {e(violations)}</div>
      <div><b>L5 source-tag downgrades (heuristic):</b> {e(downgrades)}</div>
      <div><b>Windows:</b> {e(windows)}</div>
      <div><b>Active cooking:</b> {e(active)}s</div>
      <div><b>L4 generated (UTC):</b> {e(meta.get('generated_utc', 'n/a'))}</div>
      <div><b>Booklet generated (UTC):</b> {e(datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'))}</div>
      <div><b>Video ID:</b> {e(recipe.get('video_id', 'n/a'))}</div>
    </div>
    <p style="margin:10px 0 0">Page 1 is policy-filtered telemetry. Pages 2&ndash;3 are model-authored chef knowledge; ingredient source tags are checked with heuristic keyword matches, not independent verification. The original recipe JSON is never modified.</p>
  </div>
</section>"""

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(ce.title)} &mdash; Andaaz Se Booklet</title>
<style>{CSS}</style></head>
<body>{page1}{page2}{page3}</body></html>"""


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Andaaz Se Layer 5: dual-edition recipe booklet")
    ap.add_argument("--recipe", required=True, help="Layer 4 recipe JSON")
    ap.add_argument("--video", default=None, help="Optional source MP4 for keyframes")
    ap.add_argument("--out-html", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--servings", type=int, default=4)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    args = ap.parse_args()

    recipe_path = Path(args.recipe)
    if not recipe_path.exists():
        sys.exit(f"ERROR: recipe file not found: {recipe_path}")
    with open(recipe_path, "r", encoding="utf-8") as f:
        original = json.load(f)
    recipe = copy.deepcopy(original)  # telemetry is never mutated

    print(f"[L5] Recipe: {recipe_path.name} | dish: {recipe.get('dish_name_inferred')} | steps: {len(recipe.get('steps', []))}")
    api_key = load_gemini_key()

    print(f"[L5] Calling {args.model} (single structured call, servings={args.servings}) ...")
    out = call_gemini(api_key, args.model, build_prompt(recipe, args.servings))
    out.chef_edition.servings = args.servings  # code-enforced
    downgrades = enforce_source_status(out, recipe)
    if downgrades:
        print(f"[L5] Source-tag heuristic: downgraded {downgrades} ingredient tag(s) with no telemetry keyword match.")

    thumbs: dict = {}
    if args.video:
        vp = Path(args.video)
        if vp.exists():
            print(f"[L5] Extracting midpoint keyframes from {vp.name} ...")
            thumbs = extract_keyframes(vp, recipe.get("steps", []))
            print(f"[L5] Keyframes embedded: {len(thumbs)}/{len(recipe.get('steps', []))}")
        else:
            print(f"[warn] Video not found ({vp}); continuing without keyframes.")

    doc = render_html(recipe, out, thumbs, downgrades, args.model)
    Path(args.out_html).write_text(doc, encoding="utf-8")

    payload = {
        "chef_edition": out.chef_edition.model_dump(),
        "gap_diff": [g.model_dump() for g in out.gap_diff],
        "layer5_meta": {
            "model": args.model,
            "source_recipe": recipe_path.name,
            "source_video_id": recipe.get("video_id"),
            "servings": args.servings,
            "source_status_downgrades": downgrades,
            "keyframes_embedded": len(thumbs),
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Layer 5 complete ===")
    print(f"  Dish            : {out.chef_edition.title} ({out.chef_edition.cuisine_region}, {out.chef_edition.difficulty})")
    print(f"  Ingredients     : {len(out.chef_edition.ingredients)} | Method steps: {len(out.chef_edition.method)} | Gap rows: {len(out.gap_diff)}")
    print(f"  HTML booklet    : saved -> {Path(args.out_html).resolve()}")
    print(f"  Chef JSON       : saved -> {Path(args.out_json).resolve()}")
    print("  Tip: open the HTML in Chrome/Edge, then Ctrl+P -> Save as PDF (enable 'Background graphics').")


if __name__ == "__main__":
    main()
