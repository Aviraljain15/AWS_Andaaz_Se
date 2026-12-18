"""
eval/schemas.py
===============
Pydantic v2 schemas for the Andaaz Se evaluation + gating stack.

Key design points
-----------------
* `Layer2Features` is the single source of truth for feature names:
  `FEATURE_COLUMNS` is derived from it and imported by `train_honesty_model.py`.
* `HardGatedClaim` enforces the anti-hallucination gate IN CODE, not in a prompt.
  When `gate_verdict == "Unverifiable"`:
    - quantity, unit, interval_low, interval_high, interval_coverage -> None
    - provenance -> "abstained"
    - the number the VLM tried to emit is preserved in `raw_vlm_attempted_number`
      (and `raw_vlm_attempted_unit`) for audit
    - `stripped_fields` lists exactly what was removed
    - `violation_logged` -> True whenever the VLM actually attempted to emit a
      gated value (a clean abstention with nothing to strip is NOT a violation,
      otherwise "violation rate" would just equal the abstention rate).
* The model is frozen, so nobody can mutate a number back in after validation.
  (Note: `model_copy(update=...)` and `model_construct()` bypass validation in
  Pydantic v2 -- always build claims through the constructor / `from_gate`.)

Run the self-test:   python -m eval.schemas
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "EVIDENCE_CLASSES",
    "FEATURE_COLUMNS",
    "Layer2Features",
    "Window",
    "ClaimSlot",
    "GoldLabel",
    "ShapAttribution",
    "HardGatedClaim",
    "gate_verdict_from_probs",
]

EVIDENCE_CLASSES: tuple[str, ...] = ("Explicit", "Visually Counted", "Approximate", "Unverifiable")

EvidenceClass = Literal["Explicit", "Visually Counted", "Approximate", "Unverifiable"]
Provenance = Literal["observed", "transcript", "prior_inferred", "abstained"]
ClaimType = Literal["ingredient_quantity", "cooking_duration", "heat_level", "utensil_size", "other"]
GoldSource = Literal["scale_measured", "transcript_explicit", "caption_explicit", "human_adjudicated"]

# Fields the hard gate is allowed to wipe.
_GATED_FIELDS: tuple[str, ...] = (
    "quantity",
    "unit",
    "interval_low",
    "interval_high",
    "interval_coverage",
)


def _is_missing(v: Any) -> bool:
    """True for None and for NaN of any numeric type (python float, numpy float32/64...)."""
    if v is None:
        return True
    return isinstance(v, numbers.Real) and math.isnan(float(v))


def _try_float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# --------------------------------------------------------------------------------------
# Layer 2 features (window-level aggregates)
# --------------------------------------------------------------------------------------
class Layer2Features(BaseModel):
    """Window-level physical + tracker-derived signals. No LLM calls involved.

    The six core features are required. Everything else is optional (None -> NaN in the
    feature table, which XGBoost handles natively as 'missing').
    """

    model_config = ConfigDict(extra="forbid")

    # ---- core Layer 2 signals (window means) ----
    blur_score: float = Field(ge=0, allow_inf_nan=False, description="Laplacian variance of fixed-size ROI")
    motion_delta: float = Field(ge=0, allow_inf_nan=False, description="Camera-compensated flow / frame-diff magnitude")
    steam_ratio: float = Field(ge=0, le=1, allow_inf_nan=False, description="Haze-mask fraction inside the kadhai ROI")
    edge_density: float = Field(ge=0, le=1, allow_inf_nan=False, description="Canny edge fraction inside pan ROI")
    hand_occlusion_iou: float = Field(ge=0, le=1, allow_inf_nan=False, description="Fraction of target ROI covered by hand/spoon")
    dwell_time_sec: float = Field(ge=0, allow_inf_nan=False, description="Seconds the interaction persisted")

    # ---- optional window aggregates ----
    global_blur_score: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    blur_score_min: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    motion_delta_std: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    steam_ratio_slope: float | None = Field(default=None, allow_inf_nan=False)
    hand_occlusion_iou_max: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    # ---- optional Layer 1 / OOD uncertainty signals ----
    mean_det_conf: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    det_conf_std: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    track_age_sec: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    id_switches: int | None = Field(default=None, ge=0)
    ood_distance: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    def as_vector(self) -> dict[str, float]:
        """Flat dict for the feature table; None -> NaN."""
        out: dict[str, float] = {}
        for name in type(self).model_fields:
            v = getattr(self, name)
            out[name] = float("nan") if v is None else float(v)
        return out

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "Layer2Features":
        """Build from a parquet/CSV row: unknown keys ignored, NaN -> None."""
        clean: dict[str, Any] = {}
        for name in cls.model_fields:
            if name in row:
                v = row[name]
                clean[name] = None if _is_missing(v) else v
        return cls(**clean)


# Single source of truth for the training script.
FEATURE_COLUMNS: tuple[str, ...] = tuple(Layer2Features.model_fields.keys())


# --------------------------------------------------------------------------------------
# Window / ClaimSlot / GoldLabel
# --------------------------------------------------------------------------------------
class Window(BaseModel):
    """A 2-4 s interaction window produced by Layer 1 event triggers."""

    model_config = ConfigDict(extra="forbid")

    window_id: str
    video_id: str
    dish_id: str | None = None
    start_sec: float = Field(ge=0)
    end_sec: float = Field(ge=0)
    trigger_event: str = "unspecified"  # e.g. "spoon#2 x kadhai#1"
    track_ids: list[int] = Field(default_factory=list)
    frame_paths: list[str] = Field(default_factory=list)
    transcript_text: str = ""
    features: Layer2Features

    @model_validator(mode="after")
    def _check_times(self) -> "Window":
        if self.end_sec <= self.start_sec:
            raise ValueError(f"end_sec ({self.end_sec}) must be > start_sec ({self.start_sec})")
        return self

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec

    def to_row(self) -> dict[str, Any]:
        """Row for dataset/cooking_features.parquet (label is added by the labeler)."""
        row: dict[str, Any] = {
            "window_id": self.window_id,
            "video_id": self.video_id,
            "dish_id": self.dish_id,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "trigger_event": self.trigger_event,
        }
        row.update(self.features.as_vector())
        return row


class ClaimSlot(BaseModel):
    """One question we ask about one window, e.g. 'how much sugar was added at 01:12-01:16?'.

    The (window, claim-slot) pair is the unit of analysis for the honesty classifier.
    """

    model_config = ConfigDict(extra="forbid")

    slot_id: str
    window_id: str
    video_id: str
    claim_type: ClaimType = "ingredient_quantity"
    ingredient: str | None = None
    expected_unit: str | None = None
    question: str
    window: Window | None = None

    @model_validator(mode="after")
    def _check_ingredient(self) -> "ClaimSlot":
        if self.claim_type == "ingredient_quantity" and not self.ingredient:
            raise ValueError("ingredient is required when claim_type == 'ingredient_quantity'")
        return self


class GoldLabel(BaseModel):
    """Human-adjudicated / scale-measured ground truth for one ClaimSlot."""

    model_config = ConfigDict(extra="forbid")

    slot_id: str
    evidence_class: EvidenceClass
    gold_value: float | None = Field(default=None, allow_inf_nan=False)
    gold_unit: str | None = None
    source: GoldSource = "human_adjudicated"
    annotator_id: str = "annotator_1"
    adjudicated: bool = False

    @model_validator(mode="after")
    def _check_value(self) -> "GoldLabel":
        if self.evidence_class == "Unverifiable" and self.gold_value is not None:
            raise ValueError("Unverifiable gold labels must have gold_value=None (nothing is determinable)")
        if self.evidence_class in ("Explicit", "Visually Counted") and self.gold_value is None:
            raise ValueError(f"{self.evidence_class!r} gold labels require a gold_value")
        return self

    @property
    def determinable(self) -> bool:
        return self.evidence_class != "Unverifiable"


# --------------------------------------------------------------------------------------
# Gate
# --------------------------------------------------------------------------------------
class ShapAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    value: float | None = None
    shap: float


def gate_verdict_from_probs(probs: Mapping[str, float], threshold: float) -> tuple[str, float]:
    """Gate rule used everywhere (training script, inference, harness).

    Block iff calibrated P(Unverifiable) >= threshold. Otherwise the verdict is the argmax
    over the three verifiable classes. Returns (verdict, probability_of_that_verdict).
    """
    p_unv = float(probs["Unverifiable"])
    if p_unv >= threshold:
        return "Unverifiable", p_unv
    rest = {k: float(v) for k, v in probs.items() if k != "Unverifiable"}
    verdict = max(rest, key=lambda k: rest[k])
    return verdict, rest[verdict]


class HardGatedClaim(BaseModel):
    """A claim as it leaves Layer 4. Numbers cannot survive an 'Unverifiable' verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slot_id: str
    claim_text: str = ""

    # gate outputs (from XGBoost + calibration)
    gate_verdict: EvidenceClass
    gate_confidence: float = Field(ge=0, le=1)
    p_unverifiable: float | None = Field(default=None, ge=0, le=1)
    gate_threshold: float | None = Field(default=None, ge=0, le=1)
    shap_top_features: list[ShapAttribution] = Field(default_factory=list)

    # VLM payload (all gated)
    quantity: float | None = Field(default=None, allow_inf_nan=False)
    unit: str | None = None
    interval_low: float | None = Field(default=None, allow_inf_nan=False)
    interval_high: float | None = Field(default=None, allow_inf_nan=False)
    interval_coverage: float | None = Field(default=None, gt=0, lt=1)
    provenance: Provenance = "abstained"

    # audit trail
    raw_vlm_attempted_number: float | None = Field(default=None, allow_inf_nan=False)
    raw_vlm_attempted_unit: str | None = None
    violation_logged: bool = False
    stripped_fields: list[str] = Field(default_factory=list)

    # ---- the hard gate (runs BEFORE field validation, on the raw input dict) ----
    @model_validator(mode="before")
    @classmethod
    def _enforce_hard_gate(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("gate_verdict") != "Unverifiable":
            return data

        out = dict(data)  # never mutate the caller's dict
        stripped = list(out.get("stripped_fields") or [])
        raw_num = out.get("raw_vlm_attempted_number")
        raw_unit = out.get("raw_vlm_attempted_unit")

        for name in _GATED_FIELDS:
            val = out.get(name)
            if val is not None:
                if name == "quantity" and raw_num is None:
                    raw_num = _try_float(val)
                if name == "unit" and raw_unit is None:
                    raw_unit = str(val)
                if name not in stripped:
                    stripped.append(name)
            out[name] = None

        out["raw_vlm_attempted_number"] = raw_num
        out["raw_vlm_attempted_unit"] = raw_unit
        out["stripped_fields"] = stripped
        out["provenance"] = "abstained"
        out["violation_logged"] = bool(out.get("violation_logged")) or bool(stripped) or raw_num is not None
        return out

    # ---- belt and braces: catches model_construct() style bypasses at dump/validate time ----
    @model_validator(mode="after")
    def _check_invariants(self) -> "HardGatedClaim":
        if self.gate_verdict == "Unverifiable":
            leaked = [f for f in _GATED_FIELDS if getattr(self, f) is not None]
            if leaked or self.provenance != "abstained":
                raise ValueError(f"hard gate invariant violated: leaked={leaked}, provenance={self.provenance}")
            return self

        if self.quantity is not None and self.provenance == "abstained":
            raise ValueError("a claim that carries a quantity must declare provenance (observed|transcript|prior_inferred)")
        if (self.interval_low is None) != (self.interval_high is None):
            raise ValueError("interval_low and interval_high must be given together")
        if self.interval_low is not None and self.interval_high is not None and self.interval_low > self.interval_high:
            raise ValueError("interval_low must be <= interval_high")
        return self

    @property
    def emitted_number(self) -> bool:
        return self.quantity is not None

    @classmethod
    def from_gate(
        cls,
        *,
        slot_id: str,
        probs: Mapping[str, float],
        threshold: float,
        vlm_output: Mapping[str, Any],
        claim_text: str = "",
        shap_top_features: list[Mapping[str, Any] | ShapAttribution] | None = None,
    ) -> "HardGatedClaim":
        """Apply the gate rule to calibrated class probabilities and wrap raw VLM output."""
        verdict, conf = gate_verdict_from_probs(probs, threshold)
        return cls(
            slot_id=slot_id,
            claim_text=claim_text,
            gate_verdict=verdict,  # type: ignore[arg-type]
            gate_confidence=min(max(conf, 0.0), 1.0),
            p_unverifiable=float(probs["Unverifiable"]),
            gate_threshold=threshold,
            shap_top_features=list(shap_top_features or []),  # type: ignore[arg-type]
            quantity=vlm_output.get("quantity"),
            unit=vlm_output.get("unit"),
            interval_low=vlm_output.get("interval_low"),
            interval_high=vlm_output.get("interval_high"),
            interval_coverage=vlm_output.get("interval_coverage"),
            provenance=vlm_output.get("provenance", "observed"),
        )


# --------------------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------------------
def _selftest() -> None:
    # 1) Unverifiable: every gated field is wiped, attempt is logged.
    c = HardGatedClaim(
        slot_id="s1",
        gate_verdict="Unverifiable",
        gate_confidence=0.93,
        quantity=250,
        unit="g",
        interval_low=200,
        interval_high=300,
        interval_coverage=0.9,
        provenance="observed",
    )
    assert c.quantity is None and c.unit is None
    assert c.interval_low is None and c.interval_high is None and c.interval_coverage is None
    assert c.provenance == "abstained"
    assert c.raw_vlm_attempted_number == 250.0 and c.raw_vlm_attempted_unit == "g"
    assert c.violation_logged is True
    assert set(c.stripped_fields) == set(_GATED_FIELDS)

    # 2) Idempotent round-trip (re-validating a dumped claim must not change it).
    c2 = HardGatedClaim.model_validate(c.model_dump())
    assert c2 == c

    # 3) Clean abstention (nothing attempted) is NOT a violation.
    c3 = HardGatedClaim(slot_id="s2", gate_verdict="Unverifiable", gate_confidence=0.9)
    assert c3.violation_logged is False and c3.provenance == "abstained"

    # 4) Frozen: cannot sneak a number back in.
    try:
        c.quantity = 5.0  # type: ignore[misc]
    except Exception:
        pass
    else:
        raise AssertionError("claim should be frozen")

    # 5) Verifiable claim keeps its numbers, but must declare provenance.
    ok = HardGatedClaim(
        slot_id="s3", gate_verdict="Visually Counted", gate_confidence=0.8,
        quantity=2, unit="katori", provenance="observed",
    )
    assert ok.quantity == 2.0 and ok.violation_logged is False
    try:
        HardGatedClaim(slot_id="s4", gate_verdict="Approximate", gate_confidence=0.6, quantity=2)
    except ValueError:
        pass
    else:
        raise AssertionError("quantity without provenance must be rejected")

    # 6) from_gate applies the threshold.
    probs = {"Explicit": 0.05, "Visually Counted": 0.10, "Approximate": 0.15, "Unverifiable": 0.70}
    g = HardGatedClaim.from_gate(slot_id="s5", probs=probs, threshold=0.6, vlm_output={"quantity": 3, "unit": "tbsp"})
    assert g.gate_verdict == "Unverifiable" and g.quantity is None and g.violation_logged
    g2 = HardGatedClaim.from_gate(slot_id="s6", probs=probs, threshold=0.8, vlm_output={"quantity": 3, "unit": "tbsp"})
    assert g2.gate_verdict == "Approximate" and g2.quantity == 3.0

    # 7) Layer2Features / Window / GoldLabel sanity.
    f = Layer2Features(blur_score=120.5, motion_delta=1.2, steam_ratio=0.3, edge_density=0.08,
                       hand_occlusion_iou=0.2, dwell_time_sec=2.5)
    w = Window(window_id="w1", video_id="v1", start_sec=1.0, end_sec=4.0, features=f)
    assert w.duration_sec == 3.0 and "steam_ratio" in w.to_row()
    try:
        GoldLabel(slot_id="s1", evidence_class="Unverifiable", gold_value=3.0)
    except ValueError:
        pass
    else:
        raise AssertionError("Unverifiable gold with a value must be rejected")
    try:
        Layer2Features(blur_score=1, motion_delta=1, steam_ratio=1.5, edge_density=0.1,
                       hand_occlusion_iou=0.1, dwell_time_sec=1)
    except ValueError:
        pass
    else:
        raise AssertionError("steam_ratio > 1 must be rejected")

    print("eval.schemas self-test: OK")
    print(f"FEATURE_COLUMNS ({len(FEATURE_COLUMNS)}): {', '.join(FEATURE_COLUMNS)}")


if __name__ == "__main__":
    _selftest()
