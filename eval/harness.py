#!/usr/bin/env python
"""
eval/harness.py
===============
Reproducible, cheap baselines for Andaaz Se.

  System A : single-prompt VLM on N uniformly sampled frames (+ optional transcript)
  System B : your existing Scout -> Deep Zoom -> Critic loop in agent.py

How the cache works
-------------------
Instead of wrapping each system's code, the harness monkeypatches the provider SDK call
itself, so A and B are cached, counted and timed by the SAME code path:

  * google-genai : google.genai.models.Models.generate_content
  * Amazon Bedrock : botocore BaseClient._make_api_call for the "Converse" operation

The cache key is sha256(backend, model, canonicalised request) where images/bytes are
hashed by content. Same request -> same stored response, so reruns cost $0 and are
deterministic. Latency stored in the cache is the ORIGINAL live latency, so replays report
honest latency numbers (wall_s reports the actual replay time).

Cache modes: readwrite (default) | refresh (ignore reads, overwrite) | offline (miss = error) | off

Equal frame budgets
-------------------
B decides its own frames, so the budget is measured, not assumed: images_sent counts every
image attached to every VLM request. With --budget auto (default) B runs first and A is given
the same number of images (capped at --max-images-per-call, flagged if capped).

Known limits (be honest about them in the README):
  * Only synchronous generate_content (Gemini) and Converse (Bedrock) are intercepted. Streaming,
    async clients (client.aio) and InvokeModel are not.
  * On a Gemini cache hit the response is rebuilt from JSON; response.parsed (if you use
    response_schema) comes back as a dict, not a Pydantic object. response.text is exact.

Examples
--------
  python -m eval.harness --backend mock --video gajarhalwawidaud.mp4
  python -m eval.harness --backend gemini --model <your-gemini-model-id> --video gajarhalwawidaud.mp4
  python -m eval.harness --backend nova --model <nova-pro-model-or-inference-profile-id> --region <aws-region>
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import enum
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ======================================================================================
# Prompts (System A)
# ======================================================================================
SYSTEM_PROMPT = (
    "You are a careful analyst of Indian home-cooking videos. Cooking here is done by 'andaaz' "
    "(estimation): there are usually no measuring tools, hands occlude the pan, and steam hides contents. "
    "Report only what the frames and transcript actually support. If a quantity cannot be determined "
    "from the evidence, set quantity and unit to null and evidence to \"unverifiable\". Never guess a number."
)

USER_INSTRUCTIONS = """Below are {n} frames sampled uniformly from one cooking video, each preceded by its timestamp.
{transcript_block}
List every ingredient whose quantity is stated or visible. Return ONLY JSON in exactly this shape:
{{"claims": [{{"ingredient": "<name>", "quantity": <number or null>, "unit": "<unit or null>",
"evidence": "explicit|visually_counted|approximate|unverifiable", "timestamp_sec": <number or null>,
"reasoning": "<one short sentence>"}}]}}"""

MOCK_RESPONSE = {
    "claims": [
        {"ingredient": "carrot", "quantity": 1000, "unit": "g", "evidence": "approximate", "timestamp_sec": 12.0, "reasoning": "mock"},
        {"ingredient": "sugar", "quantity": None, "unit": None, "evidence": "unverifiable", "timestamp_sec": 40.0, "reasoning": "mock"},
        {"ingredient": "ghee", "quantity": 2, "unit": "tbsp", "evidence": "visually_counted", "timestamp_sec": 8.0, "reasoning": "mock"},
    ]
}


# ======================================================================================
# Disk cache
# ======================================================================================
class CacheMiss(RuntimeError):
    pass


class DiskCache:
    def __init__(self, root: str | Path, mode: str = "readwrite"):
        self.root = Path(root)
        self.mode = mode
        if mode != "off":
            self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(payload: Any) -> str:
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if self.mode in ("off", "refresh"):
            return None
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def put(self, key: str, entry: dict) -> None:
        if self.mode in ("off", "offline"):
            return
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, p)  # atomic on Windows and POSIX


# ======================================================================================
# Canonicalisation + image counting
# ======================================================================================
def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canon(obj: Any) -> Any:
    """JSON-able, content-hashed canonical form of an SDK request (bytes/PIL/numpy hashed by content)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return {"__bytes_sha256__": _sha_bytes(bytes(obj)), "n": len(obj)}
    if isinstance(obj, np.ndarray):
        return {"__ndarray_sha256__": _sha_bytes(obj.tobytes()), "shape": list(obj.shape), "dtype": str(obj.dtype)}
    if isinstance(obj, dict):
        return {str(k): canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [canon(v) for v in obj]
    try:
        from PIL.Image import Image as PILImage
        if isinstance(obj, PILImage):
            return {"__pil_sha256__": _sha_bytes(obj.tobytes()), "size": list(obj.size), "mode": obj.mode}
    except ImportError:
        pass
    if isinstance(obj, enum.Enum):
        return canon(obj.value)
    if hasattr(obj, "model_dump"):
        try:
            return canon(obj.model_dump(exclude_none=True))
        except Exception:
            pass
    return repr(obj)


def _mime_is_image(m: Any) -> bool:
    return isinstance(m, str) and m.startswith("image/")


def count_images_genai(obj: Any) -> int:
    if obj is None or isinstance(obj, (str, bytes, bytearray, int, float, bool)):
        return 0
    try:
        from PIL.Image import Image as PILImage
        if isinstance(obj, PILImage):
            return 1
    except ImportError:
        pass
    if isinstance(obj, (list, tuple)):
        return sum(count_images_genai(v) for v in obj)
    if isinstance(obj, dict):
        inline = obj.get("inline_data") or obj.get("inlineData")
        if isinstance(inline, dict):
            return 1 if _mime_is_image(inline.get("mime_type") or inline.get("mimeType")) else 0
        return sum(count_images_genai(v) for v in obj.values())
    inline = getattr(obj, "inline_data", None)
    if inline is not None:
        return 1 if _mime_is_image(getattr(inline, "mime_type", None)) else 0
    fdata = getattr(obj, "file_data", None)
    if fdata is not None:
        return 1 if _mime_is_image(getattr(fdata, "mime_type", None)) else 0
    parts = getattr(obj, "parts", None)
    if parts is not None:
        return count_images_genai(list(parts))
    if _mime_is_image(getattr(obj, "mime_type", None)):  # uploaded types.File
        return 1
    return 0


def count_images_converse(api_params: dict) -> int:
    n = 0
    for msg in api_params.get("messages", []) or []:
        for block in msg.get("content", []) or []:
            if isinstance(block, dict) and "image" in block:
                n += 1
    return n


# ======================================================================================
# Instrumentation (patches SDKs, caches, logs)
# ======================================================================================
@dataclass
class CallRecord:
    system: str
    backend: str
    model: str | None
    key: str
    cached: bool
    latency_s: float          # ORIGINAL live latency (stable across replays)
    tokens_in: int | None
    tokens_out: int | None
    n_images: int
    ts_utc: str


class _ShimResponse:
    """Minimal stand-in for GenerateContentResponse when a cached payload cannot be re-validated."""

    def __init__(self, text: str, tin: int | None, tout: int | None):
        self.text = text
        self.parsed = None
        self.candidates: list = []
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=tin, candidates_token_count=tout,
            total_token_count=(tin or 0) + (tout or 0), thoughts_token_count=None,
        )


def _safe_text(resp: Any) -> str | None:
    try:
        return resp.text
    except Exception:
        return None


def _gemini_usage(resp: Any) -> tuple[int | None, int | None]:
    um = getattr(resp, "usage_metadata", None)
    if um is None:
        return None, None
    tin = getattr(um, "prompt_token_count", None)
    tout = (getattr(um, "candidates_token_count", None) or 0) + (getattr(um, "thoughts_token_count", None) or 0)
    return tin, (tout if tin is not None else None)


def _bedrock_usage(resp: dict) -> tuple[int | None, int | None]:
    u = resp.get("usage") or {}
    return u.get("inputTokens"), u.get("outputTokens")


class Instrument:
    def __init__(self, cache: DiskCache, mock: bool = False):
        self.cache = cache
        self.mock = mock
        self.records: list[CallRecord] = []
        self._system = "unlabeled"

    def begin(self, system: str) -> None:
        self._system = system

    # ---- shared cache-or-call core ----
    def _cached_call(self, *, backend: str, model: str | None, payload: dict, n_images: int,
                     live: Callable[[], Any], encode: Callable[[Any], dict],
                     decode: Callable[[dict], Any], usage: Callable[[Any], tuple]) -> Any:
        key = DiskCache.make_key(payload)
        entry = self.cache.get(key)
        if entry is not None:
            resp = decode(entry)
            cached, latency = True, float(entry.get("latency_s", 0.0))
            tin, tout = entry.get("tokens_in"), entry.get("tokens_out")
        else:
            if self.cache.mode == "offline":
                raise CacheMiss(f"offline cache mode and no cached response for key {key[:12]} ({backend}/{model})")
            t0 = time.perf_counter()
            resp = live()
            latency = time.perf_counter() - t0
            cached = False
            tin, tout = usage(resp)
            stored = {"key": key, "created_utc": datetime.now(timezone.utc).isoformat(), "backend": backend,
                      "model": model, "latency_s": latency, "tokens_in": tin, "tokens_out": tout,
                      "n_images": n_images}
            stored.update(encode(resp))
            self.cache.put(key, stored)
        self.records.append(CallRecord(self._system, backend, model, key, cached, latency, tin, tout, n_images,
                                       datetime.now(timezone.utc).isoformat()))
        return resp

    # ---- google-genai ----
    def _patch_genai(self) -> list[tuple[Any, str, Any]]:
        try:
            from google.genai import models as gm
            from google.genai import types
        except ImportError:
            return []
        owner = gm.Models
        original = owner.generate_content
        inst = self

        def mock_live(models_self, **kwargs):
            time.sleep(0.05)
            return types.GenerateContentResponse(
                candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=json.dumps(MOCK_RESPONSE))]),
                                            finish_reason=types.FinishReason.STOP)],
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=1000, candidates_token_count=120, total_token_count=1120),
            )

        def encode(resp: Any) -> dict:
            out: dict[str, Any] = {"text": _safe_text(resp)}
            try:
                out["response"] = resp.model_dump(mode="json", exclude_none=True)
            except Exception:
                out["response"] = None
            return out

        def decode(entry: dict) -> Any:
            text = entry.get("text")
            if entry.get("response"):
                try:
                    obj = types.GenerateContentResponse.model_validate(entry["response"])
                    if _safe_text(obj) == text:
                        return obj
                except Exception:
                    pass
            return _ShimResponse(text or "", entry.get("tokens_in"), entry.get("tokens_out"))

        def wrapped(models_self, **kwargs):
            model = kwargs.get("model")
            payload = {"backend": "gemini", "model": model, "contents": canon(kwargs.get("contents")),
                       "config": canon(kwargs.get("config"))}
            live_fn = (lambda: mock_live(models_self, **kwargs)) if inst.mock else (lambda: original(models_self, **kwargs))
            return inst._cached_call(
                backend="gemini", model=model, payload=payload,
                n_images=count_images_genai(kwargs.get("contents")),
                live=live_fn, encode=encode, decode=decode, usage=_gemini_usage)

        owner.generate_content = wrapped
        return [(owner, "generate_content", original)]

    # ---- Amazon Bedrock Converse ----
    def _patch_bedrock(self) -> list[tuple[Any, str, Any]]:
        try:
            from botocore.client import BaseClient
        except ImportError:
            return []
        original = BaseClient._make_api_call
        inst = self

        def wrapped(client_self, operation_name, api_params):
            if operation_name != "Converse":
                return original(client_self, operation_name, api_params)
            model = api_params.get("modelId")
            payload = {"backend": "bedrock", "model": model, "params": canon(api_params)}
            return inst._cached_call(
                backend="bedrock", model=model, payload=payload,
                n_images=count_images_converse(api_params),
                live=lambda: original(client_self, operation_name, api_params),
                encode=lambda r: {"response": r},
                decode=lambda e: e["response"],
                usage=_bedrock_usage)

        BaseClient._make_api_call = wrapped
        return [(BaseClient, "_make_api_call", original)]

    @contextlib.contextmanager
    def patched(self):
        restore: list[tuple[Any, str, Any]] = []
        try:
            restore += self._patch_genai()
            restore += self._patch_bedrock()
            yield self
        finally:
            for owner, name, original in restore:
                setattr(owner, name, original)

    # ---- summaries ----
    def summarize(self, system: str, wall_s: float) -> dict[str, Any]:
        recs = [r for r in self.records if r.system == system]
        lat = np.array([r.latency_s for r in recs], dtype=float)
        tin_known = [r.tokens_in for r in recs if r.tokens_in is not None]
        tout_known = [r.tokens_out for r in recs if r.tokens_out is not None]
        return {
            "system": system,
            "vlm_calls": len(recs),
            "cache_hits": sum(r.cached for r in recs),
            "images_sent": sum(r.n_images for r in recs),
            "tokens_in": int(sum(tin_known)) if tin_known else None,
            "tokens_out": int(sum(tout_known)) if tout_known else None,
            "tokens_complete": len(tin_known) == len(recs) and len(tout_known) == len(recs),
            "latency_sum_s": float(lat.sum()) if len(lat) else 0.0,
            "latency_p50_s": float(np.percentile(lat, 50)) if len(lat) else None,
            "latency_p95_s": float(np.percentile(lat, 95)) if len(lat) else None,
            "wall_s": wall_s,
            "calls": [dataclasses.asdict(r) for r in recs],
        }


# ======================================================================================
# Claim parsing / normalisation (shared by A and B so outputs are comparable)
# ======================================================================================
def parse_json_loose(text: str | None) -> Any:
    if not text:
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        a, b = s.find(open_c), s.rfind(close_c)
        if a != -1 and b > a:
            try:
                return json.loads(s[a:b + 1])
            except json.JSONDecodeError:
                continue
    return None


_FRAC = re.compile(r"^\s*(?:(\d+)\s+)?(\d+)\s*/\s*(\d+)\s*(.*)$")
_NUM = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(.*)$")
_RANGE_TAIL = re.compile(r"^(?:-|to)\s*(\d+(?:\.\d+)?)\s*(.*)$")


def parse_quantity(v: Any) -> tuple[float | None, str | None]:
    """'1 1/2 cups' -> (1.5, 'cups'); '2-3 katori' -> (2.5, 'katori'); 'to taste' -> (None, None)."""
    if v is None or isinstance(v, bool):
        return None, None
    if isinstance(v, (int, float)):
        f = float(v)
        return (f if math.isfinite(f) else None), None
    s = str(v).strip().lower()
    m = _FRAC.match(s)
    if m:
        den = int(m.group(3))
        if den == 0:
            return None, None
        return int(m.group(1) or 0) + int(m.group(2)) / den, (m.group(4).strip() or None)
    m = _NUM.match(s)
    if m:
        num, rest = float(m.group(1)), m.group(2).strip()
        r = _RANGE_TAIL.match(rest)
        if r:
            return (num + float(r.group(1))) / 2.0, (r.group(2).strip() or None)
        return num, (rest or None)
    return None, None


_ING_KEYS = ("ingredient", "name", "item", "ingredient_name")
_QTY_KEYS = ("quantity", "amount", "qty", "value")
_UNIT_KEYS = ("unit", "units", "uom")
_EVID_KEYS = ("evidence", "evidence_class", "reliability", "verdict", "confidence_label")
_TIME_KEYS = ("timestamp_sec", "timestamp", "time", "t", "start_sec")
_LIST_KEYS = ("claims", "ingredients", "ingredient_claims", "final_claims", "results", "items", "final", "recipe")


def _to_plain(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_plain(dataclasses.asdict(obj))
    if hasattr(obj, "model_dump"):
        try:
            return _to_plain(obj.model_dump(mode="json"))
        except Exception:
            pass
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_plain(v) for v in obj]
    return str(obj)


def _first(d: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _find_items(obj: Any, depth: int = 0) -> list[dict]:
    if depth > 3:
        return []
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        for key in _LIST_KEYS:
            if key in obj:
                sub = obj[key]
                if isinstance(sub, list):
                    items = [x for x in sub if isinstance(x, dict)]
                    if items:
                        return items
                elif isinstance(sub, dict):
                    items = [({"ingredient": n, **v} if isinstance(v, dict) else {"ingredient": n, "quantity": v})
                             for n, v in sub.items()]
                    if items:
                        return items
                found = _find_items(sub, depth + 1)
                if found:
                    return found
        if any(k in obj for k in _ING_KEYS):
            return [obj]
    return []


def extract_claims(result: Any) -> list[dict[str, Any]]:
    obj = _to_plain(result)
    if isinstance(obj, str):
        obj = parse_json_loose(obj)
    claims = []
    for item in _find_items(obj):
        ing = _first(item, _ING_KEYS) or item.get("claim") or item.get("text")
        qty, unit_from_text = parse_quantity(_first(item, _QTY_KEYS))
        unit = _first(item, _UNIT_KEYS) or unit_from_text
        ts = _first(item, _TIME_KEYS)
        try:
            ts = float(ts) if ts is not None else None
        except (TypeError, ValueError):
            ts = None
        claims.append({
            "ingredient": str(ing) if ing is not None else None,
            "quantity": qty,
            "unit": str(unit) if unit is not None else None,
            "evidence": _first(item, _EVID_KEYS),
            "timestamp_sec": ts,
            "raw": item,
        })
    return claims


def load_transcript(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix.lower() == ".json":
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                if "results" in data and data["results"].get("transcripts"):
                    return data["results"]["transcripts"][0].get("transcript", "")  # Amazon Transcribe
                if "transcript" in data:
                    return str(data["transcript"])
        except json.JSONDecodeError:
            pass
    return text.strip()


# ======================================================================================
# Frames
# ======================================================================================
def sample_uniform_frames(video: Path, n: int, max_side: int, jpeg_quality: int) -> list[tuple[float, bytes]]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if total <= 0:
        cap.release()
        raise RuntimeError("video reports no frame count; re-encode to mp4/H.264")
    n = max(1, min(n, total))
    idxs = [min(total - 1, int((i + 0.5) * total / n)) for i in range(n)]  # centres of n equal segments
    out: list[tuple[float, bytes]] = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            out.append((idx / fps, buf.tobytes()))
    cap.release()
    if not out:
        raise RuntimeError("could not decode any frames")
    return out


# ======================================================================================
# System A
# ======================================================================================
def run_system_a(*, video: Path, n_frames: int, backend: str, model: str | None, region: str | None,
                 seed: int, max_tokens: int, max_side: int, jpeg_quality: int, transcript: str) -> dict[str, Any]:
    frames = sample_uniform_frames(video, n_frames, max_side, jpeg_quality)
    transcript_block = f"\nTranscript of the audio:\n\"\"\"{transcript}\"\"\"\n" if transcript else ""
    intro = USER_INSTRUCTIONS.format(n=len(frames), transcript_block=transcript_block)

    if backend in ("gemini", "mock"):
        from google import genai
        from google.genai import types
        client = genai.Client(api_key="mock-key") if backend == "mock" else genai.Client()
        parts = [types.Part.from_text(text=intro)]
        for i, (t, jpg) in enumerate(frames, 1):
            parts.append(types.Part.from_text(text=f"Frame {i}/{len(frames)} (t={t:.1f}s):"))
            parts.append(types.Part.from_bytes(data=jpg, mime_type="image/jpeg"))
        resp = client.models.generate_content(
            model=model or "mock-model",
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.0, seed=seed,
                                               max_output_tokens=max_tokens, response_mime_type="application/json"),
        )
        text = _safe_text(resp)
    elif backend == "nova":
        import boto3
        client = boto3.client("bedrock-runtime", region_name=region)
        content: list[dict] = [{"text": intro}]
        for i, (t, jpg) in enumerate(frames, 1):
            content.append({"text": f"Frame {i}/{len(frames)} (t={t:.1f}s):"})
            content.append({"image": {"format": "jpeg", "source": {"bytes": jpg}}})
        resp = client.converse(
            modelId=model, system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": content}],
            inferenceConfig={"temperature": 0.0, "maxTokens": max_tokens},
        )
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
    else:
        raise ValueError(f"unknown backend {backend}")

    parsed = parse_json_loose(text)
    return {"claims": extract_claims(parsed) if parsed is not None else [], "parse_ok": parsed is not None,
            "raw_text": text, "frames_used": len(frames), "frame_times_sec": [round(t, 2) for t, _ in frames]}


# ======================================================================================
# System B (existing agent.py)
# ======================================================================================
_VIDEO_ARG_NAMES = ("video_path", "video", "path", "input_path", "source", "video_file", "filepath")
_ENTRY_CANDIDATES = ("run", "run_agent", "run_pipeline", "analyze_video", "analyze", "process_video", "main")


def _load_agent_entry(spec: str) -> Callable[..., Any]:
    module_name, _, func_name = spec.partition(":")
    module = importlib.import_module(module_name or "agent")
    if func_name:
        return getattr(module, func_name)
    for name in _ENTRY_CANDIDATES:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    raise RuntimeError(f"no entrypoint found in module '{module.__name__}'. Pass --agent-entry module:function "
                       f"(tried {_ENTRY_CANDIDATES}).")


def run_system_b(*, video: Path, entry_spec: str, extra_kwargs: dict[str, Any]) -> dict[str, Any]:
    fn = _load_agent_entry(entry_spec)
    sig = inspect.signature(fn)
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    video_bound = False
    for name in _VIDEO_ARG_NAMES:
        if name in sig.parameters:
            kwargs[name] = str(video)
            video_bound = True
            break
    if not video_bound:
        required = [p for p in sig.parameters.values()
                    if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if required:
            args.append(str(video))
        else:
            raise RuntimeError(f"cannot tell how to pass the video to {fn.__name__}{sig}; use --agent-entry or add a "
                               f"'video_path' parameter")
    accepts_var_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    for k, v in extra_kwargs.items():
        if k in sig.parameters or accepts_var_kw:
            kwargs[k] = v
    result = asyncio.run(fn(*args, **kwargs)) if inspect.iscoroutinefunction(fn) else fn(*args, **kwargs)
    claims = extract_claims(result)
    return {"claims": claims, "parse_ok": bool(claims), "raw_result": _to_plain(result), "entry": f"{fn.__module__}:{fn.__name__}"}


# ======================================================================================
# CLI
# ======================================================================================
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare System A (single-prompt VLM) vs System B (Scout->Zoom->Critic).")
    p.add_argument("--video", default="gajarhalwawidaud.mp4")
    p.add_argument("--systems", default="A,B", help="comma list from A,B")
    p.add_argument("--backend", choices=["gemini", "nova", "mock"], default="gemini")
    p.add_argument("--model", default=os.environ.get("ANDAAZ_VLM_MODEL"), help="model / inference-profile id (or env ANDAAZ_VLM_MODEL)")
    p.add_argument("--region", default=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"))
    p.add_argument("--budget", default="auto", help="'auto' (match images B sent) or an integer frame count for A")
    p.add_argument("--default-budget", type=int, default=12, help="A's frames when B is not run and --budget auto")
    p.add_argument("--max-images-per-call", type=int, default=50)
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-output-tokens", type=int, default=4096)
    p.add_argument("--transcript", default=None, help="path to .txt or Amazon Transcribe .json (given to System A only)")
    p.add_argument("--agent-entry", default="agent", help="'module' (auto-discover) or 'module:function'")
    p.add_argument("--agent-kwargs", default="{}", help="JSON dict of extra kwargs for the agent entrypoint")
    p.add_argument("--cache-dir", default="eval_cache")
    p.add_argument("--cache-mode", choices=["readwrite", "refresh", "offline", "off"], default="readwrite")
    p.add_argument("--out-dir", default="eval_runs")
    return p.parse_args(argv)


def _fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def print_table(summaries: dict[str, dict]) -> None:
    cols = [("system", "sys"), ("vlm_calls", "calls"), ("cache_hits", "hits"), ("images_sent", "images"),
            ("tokens_in", "tok_in"), ("tokens_out", "tok_out"), ("latency_sum_s", "lat_sum_s"),
            ("latency_p50_s", "p50_s"), ("latency_p95_s", "p95_s"), ("wall_s", "wall_s"),
            ("claims_emitted", "claims"), ("numeric_claims", "numeric"), ("null_claims", "null")]
    print("\n" + " | ".join(f"{h:>9}" for _, h in cols))
    print("-" * (12 * len(cols)))
    for s in summaries.values():
        print(" | ".join(f"{_fmt(s.get(k)):>9}" for k, _ in cols))


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    args = parse_args(argv)
    video = Path(args.video)
    if not video.exists():
        print(f"[error] video not found: {video.resolve()}")
        return 2
    if args.backend != "mock" and not args.model:
        print("[error] --model (or env ANDAAZ_VLM_MODEL) is required for live backends")
        return 2
    if args.backend == "nova" and not args.region:
        print("[error] --region (or env AWS_REGION) is required for --backend nova")
        return 2
    systems = [s.strip().upper() for s in args.systems.split(",") if s.strip()]
    extra_kwargs = json.loads(args.agent_kwargs)
    transcript = load_transcript(args.transcript)

    cache = DiskCache(args.cache_dir, args.cache_mode)
    inst = Instrument(cache, mock=(args.backend == "mock"))
    summaries: dict[str, dict] = {}
    outputs: dict[str, dict] = {}

    with inst.patched():
        if "B" in systems:
            inst.begin("B")
            t0 = time.perf_counter()
            try:
                outputs["B"] = run_system_b(video=video, entry_spec=args.agent_entry, extra_kwargs=extra_kwargs)
                outputs["B"]["error"] = None
            except Exception as exc:
                traceback.print_exc()
                outputs["B"] = {"claims": [], "parse_ok": False, "error": f"{type(exc).__name__}: {exc}"}
            summaries["B"] = inst.summarize("B", time.perf_counter() - t0)

        if "A" in systems:
            if str(args.budget).lower() == "auto":
                budget = summaries.get("B", {}).get("images_sent") or args.default_budget
            else:
                budget = int(args.budget)
            n_frames = min(budget, args.max_images_per_call)
            inst.begin("A")
            t0 = time.perf_counter()
            try:
                outputs["A"] = run_system_a(video=video, n_frames=n_frames, backend=args.backend, model=args.model,
                                            region=args.region, seed=args.seed, max_tokens=args.max_output_tokens,
                                            max_side=args.max_side, jpeg_quality=args.jpeg_quality, transcript=transcript)
                outputs["A"]["error"] = None
            except Exception as exc:
                traceback.print_exc()
                outputs["A"] = {"claims": [], "parse_ok": False, "error": f"{type(exc).__name__}: {exc}"}
            outputs["A"].update({"requested_budget": budget, "budget_capped": budget > args.max_images_per_call})
            summaries["A"] = inst.summarize("A", time.perf_counter() - t0)

    for name, s in summaries.items():
        claims = outputs[name]["claims"]
        s["claims_emitted"] = len(claims)
        s["numeric_claims"] = sum(c["quantity"] is not None for c in claims)
        s["null_claims"] = sum(c["quantity"] is None for c in claims)
        s["parse_ok"] = outputs[name].get("parse_ok")
        s["error"] = outputs[name].get("error")
    ordered = {k: summaries[k] for k in ("A", "B") if k in summaries}

    print_table(ordered)
    for name, s in ordered.items():
        if s["error"]:
            print(f"\n[{name}] ERROR: {s['error']}")
        if outputs[name].get("budget_capped"):
            print(f"[{name}] WARNING: requested budget {outputs[name]['requested_budget']} capped at {args.max_images_per_call} images/call; "
                  f"A and B are NOT equal-budget in this run")
        if name == "B" and "A" in ordered and s["images_sent"] != ordered["A"]["images_sent"]:
            print(f"[budget] images sent  A={ordered['A']['images_sent']}  B={s['images_sent']}")
        print(f"\n[{name}] emitted claims:")
        for c in outputs[name]["claims"]:
            q = "null" if c["quantity"] is None else f"{c['quantity']:g}"
            print(f"  - {c['ingredient']}: {q} {c['unit'] or ''}  evidence={c['evidence']}  t={c['timestamp_sec']}")
    if "A" in ordered and "B" in ordered and ordered["A"]["tokens_in"] and ordered["B"]["tokens_in"]:
        print(f"\n[ratio] B/A calls={ordered['B']['vlm_calls'] / max(ordered['A']['vlm_calls'], 1):.1f}x  "
              f"tokens_in={ordered['B']['tokens_in'] / ordered['A']['tokens_in']:.1f}x")

    run_dir = Path(args.out_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"video": str(video), "backend": args.backend, "model": args.model, "seed": args.seed,
            "cache_mode": args.cache_mode, "cache_dir": args.cache_dir, "systems": systems,
            "created_utc": datetime.now(timezone.utc).isoformat()}
    (run_dir / "results.json").write_text(
        json.dumps({"meta": meta, "summary": ordered, "outputs": outputs}, indent=2, default=str, ensure_ascii=False),
        encoding="utf-8")
    for name, out in outputs.items():
        (run_dir / f"claims_{name}.json").write_text(json.dumps(out["claims"], indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {run_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
