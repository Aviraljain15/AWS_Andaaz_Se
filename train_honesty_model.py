#!/usr/bin/env python
"""
train_honesty_model.py
======================
Layer 3 of Andaaz Se: the evidence-reliability classifier + hard anti-hallucination gate.

Classes (in this fixed order): Explicit | Visually Counted | Approximate | Unverifiable

Protocol (no leakage, no isotonic overfitting)
----------------------------------------------
1. Outer loop: GroupKFold by `video_id` (adjacent windows are near-duplicates, so whole
   videos are held out). Optionally `--stratified-groups` for StratifiedGroupKFold.
2. Inside each outer-train pool: a group-wise split into FIT videos and CALIBRATION videos.
   The shallow XGBoost booster (max_depth 3-4, balanced sample weights) trains on FIT only;
   temperature scaling (default) or one-vs-rest Platt scaling is fit on CALIBRATION only.
3. Out-of-fold (OOF) calibrated probabilities -> every metric below:
   Macro-F1, per-class recall (Unverifiable highlighted), equal-mass-bin classwise ECE,
   Brier, NLL, all with video-level cluster-bootstrap 95% CIs.
4. SHAP: shap.TreeExplainer on the BASE booster (calibration is a monotone transform of the
   margins, so attributions explain the same ranking). Output shapes are normalised to
   (n_classes, n_samples, n_features) and cross-checked against XGBoost's native TreeSHAP.
   Plus a deletion sanity test: masking top-SHAP features must hurt more than random masking.
5. Gate: block the VLM iff calibrated P(Unverifiable) >= tau. tau is chosen on the OOF
   predictions by minimising  cost = (ratio * #emitted-but-Unverifiable + 1 * #blocked-but-determinable) / N
   Risk-coverage curve + AURC are reported (risk = fraction of emitted claims that are Unverifiable).
6. Final model: group-wise fit/calibration split on ALL data, saved to models/ with metadata.
7. Optional: `--holdout-dishes halwa,poha` removes whole dishes BEFORE anything is tuned and
   evaluates the frozen model + frozen tau on them exactly once.

Expected columns in dataset/cooking_features.parquet (or .csv):
    video_id, label (Explicit|Visually Counted|Approximate|Unverifiable), <feature columns>
    optional: window_id, dish_id
Feature columns default to eval.schemas.FEATURE_COLUMNS (whichever are present).

Leakage guard: columns starting with transcript_, label, gold, vlm_, caption_, ocr_ are
refused as features (anchored 'Explicit' labels come from transcripts/captions, so those
inputs would let the model read the answer). Override with --allow-leaky-features.

Usage
-----
    python train_honesty_model.py --synthetic            # smoke test only, numbers are meaningless
    python train_honesty_model.py                        # real run
    python train_honesty_model.py --holdout-dishes poha --cost-ratio 5 --calibrator temperature
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold

try:
    import shap
except Exception:  # pragma: no cover - fallback path uses native TreeSHAP
    shap = None

from eval.schemas import EVIDENCE_CLASSES, FEATURE_COLUMNS, gate_verdict_from_probs

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

CLASSES = list(EVIDENCE_CLASSES)
K = len(CLASSES)
UNV = CLASSES.index("Unverifiable")
LABEL_ALIASES = {re.sub(r"[^a-z]", "", c.lower()): c for c in CLASSES}
LABEL_COL_CANDIDATES = ("label", "evidence_class", "gold_class", "reliability_label")
RESERVED_COLS = {
    "video_id", "window_id", "slot_id", "dish_id", "start_sec", "end_sec", "trigger_event",
    "annotator_id", "split", "fold", "_label", "_y",
}
LEAKY_PREFIXES = ("transcript_", "label", "gold", "vlm_", "caption_", "ocr_")

SHAP_BACKEND = {"name": "unset"}


# ======================================================================================
# Data loading / preparation
# ======================================================================================
def utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def normalize_label(v) -> str | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return LABEL_ALIASES.get(re.sub(r"[^a-z]", "", str(v).lower()))


def load_table(path: Path) -> tuple[pd.DataFrame, Path]:
    csv_path = path.with_suffix(".csv")
    if path.suffix.lower() == ".parquet" and path.exists():
        try:
            return pd.read_parquet(path), path
        except Exception as exc:  # missing pyarrow, corrupt file, ...
            print(f"[warn] could not read {path} ({exc}); trying CSV fallback {csv_path}")
    if path.suffix.lower() == ".csv" and path.exists():
        return pd.read_csv(path), path
    if csv_path.exists():
        return pd.read_csv(csv_path), csv_path
    raise SystemExit(f"[error] neither {path} nor {csv_path} exists. Use --synthetic for a smoke test.")


def make_synthetic(seed: int, n_videos: int = 24, per_video: int = 28) -> pd.DataFrame:
    """SMOKE-TEST DATA ONLY. Latent 'evidence quality' -> noisy features, 12% label noise."""
    rng = np.random.default_rng(seed)
    dishes = ["halwa", "poha", "kadhi", "dal_tadka", "sabzi", "paneer"]
    quality = {0: 0.85, 1: 0.65, 2: 0.40, 3: 0.15}
    rows = []
    for v in range(n_videos):
        shift = rng.normal(0, 0.08, size=4)  # per-video nuisance (camera / kitchen)
        for w in range(per_video):
            cls = int(rng.choice(K, p=[0.20, 0.25, 0.30, 0.25]))
            q = quality[cls] + rng.normal(0, 0.18)
            label = cls if rng.random() > 0.12 else int(rng.integers(0, K))
            rows.append({
                "video_id": f"vid_{v:02d}",
                "window_id": f"vid_{v:02d}_w{w:03d}",
                "dish_id": dishes[v % len(dishes)],
                "label": CLASSES[label],
                "blur_score": max(5.0, 60 + 250 * q + rng.normal(0, 40) + 30 * shift[0]),
                "motion_delta": max(0.0, 2.5 - 1.5 * q + rng.normal(0, 0.5) + shift[1]),
                "steam_ratio": float(np.clip(0.5 - 0.45 * q + rng.normal(0, 0.10) + shift[2], 0, 1)),
                "edge_density": float(np.clip(0.02 + 0.12 * q + rng.normal(0, 0.03), 0, 1)),
                "hand_occlusion_iou": float(np.clip(0.6 - 0.5 * q + rng.normal(0, 0.12), 0, 1)),
                "dwell_time_sec": max(0.1, 1.0 + 3 * q + rng.normal(0, 0.8)),
                "mean_det_conf": float(np.clip(0.4 + 0.5 * q + rng.normal(0, 0.08), 0, 1)),
                "ood_distance": max(0.0, 1.5 - q + rng.normal(0, 0.3) + shift[3]),
            })
    return pd.DataFrame(rows)


def select_features(df: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    if args.features:
        feats = [c.strip() for c in args.features.split(",") if c.strip()]
        missing = [c for c in feats if c not in df.columns]
        if missing:
            raise SystemExit(f"[error] --features not in table: {missing}")
        leaky = [c for c in feats if c.lower().startswith(LEAKY_PREFIXES)]
        if leaky and not args.allow_leaky_features:
            raise SystemExit(f"[error] leaky feature columns refused: {leaky} (use --allow-leaky-features to override)")
    else:
        feats = [c for c in FEATURE_COLUMNS if c in df.columns]
        if len(feats) < 3:
            feats = [
                c for c in df.columns
                if c not in RESERVED_COLS and not c.lower().startswith(LEAKY_PREFIXES)
                and pd.api.types.is_numeric_dtype(df[c])
            ]
            print(f"[info] fewer than 3 schema features found; auto-selected numeric columns: {feats}")
    feats = [c for c in feats if df[c].notna().any()]
    if len(feats) < 2:
        raise SystemExit("[error] fewer than 2 usable feature columns")
    return feats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ======================================================================================
# Model pieces
# ======================================================================================
def balanced_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=K).astype(float)
    present = max(int((counts > 0).sum()), 1)
    per_class = np.where(counts > 0, len(y) / (present * np.maximum(counts, 1.0)), 0.0)
    return per_class[y]


def xgb_params(args: argparse.Namespace) -> dict:
    return {
        "objective": "multi:softprob",
        "num_class": K,
        "eval_metric": "mlogloss",
        "max_depth": args.max_depth,
        "eta": args.eta,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 2.0,
        "reg_lambda": 5.0,
        "gamma": 0.0,
        "tree_method": "hist",
        "seed": args.seed,
        "verbosity": 0,
    }


def train_booster(X, y, features, params, rounds) -> xgb.Booster:
    dtrain = xgb.DMatrix(X, label=y, weight=balanced_weights(y), feature_names=features)
    return xgb.train(params, dtrain, num_boost_round=rounds, verbose_eval=False)


def margins(booster: xgb.Booster, X, features) -> np.ndarray:
    return booster.predict(xgb.DMatrix(X, feature_names=features), output_margin=True).reshape(len(X), K)


def booster_proba(booster: xgb.Booster, X, features) -> np.ndarray:
    return booster.predict(xgb.DMatrix(X, feature_names=features)).reshape(len(X), K)


class Calibrator:
    """Temperature scaling (1 parameter) or one-vs-rest Platt scaling on raw booster margins."""

    def __init__(self, kind: str, params: dict):
        self.kind = kind
        self.params = params

    @classmethod
    def identity(cls, kind: str) -> "Calibrator":
        if kind == "temperature":
            return cls(kind, {"T": 1.0})
        return cls(kind, {"coef": [1.0] * K, "intercept": [0.0] * K, "fallback": [True] * K})

    @classmethod
    def fit(cls, kind: str, m: np.ndarray, y: np.ndarray) -> "Calibrator":
        if len(y) == 0:
            return cls.identity(kind)
        idx = np.arange(len(y))
        if kind == "temperature":
            def nll(log_t: float) -> float:
                return -float(np.mean(log_softmax(m / math.exp(log_t), axis=1)[idx, y]))
            res = minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded")
            return cls(kind, {"T": float(math.exp(res.x))})
        coef, inter, fb = [], [], []
        for k in range(K):
            yk = (y == k).astype(int)
            if yk.sum() < 2 or (len(yk) - yk.sum()) < 2:
                coef.append(1.0); inter.append(0.0); fb.append(True)
                continue
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(m[:, [k]], yk)
            coef.append(float(lr.coef_[0, 0])); inter.append(float(lr.intercept_[0])); fb.append(False)
        return cls(kind, {"coef": coef, "intercept": inter, "fallback": fb})

    def transform(self, m: np.ndarray) -> np.ndarray:
        if self.kind == "temperature":
            return softmax(m / self.params["T"], axis=1)
        coef = np.asarray(self.params["coef"])[None, :]
        inter = np.asarray(self.params["intercept"])[None, :]
        fb = np.asarray(self.params["fallback"], dtype=bool)[None, :]
        p = np.where(fb, softmax(m, axis=1), expit(m * coef + inter))
        return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "params": self.params}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        return cls(d["kind"], d["params"])


def fit_model(Xfit, yfit, Xcal, ycal, features, params, args) -> tuple[xgb.Booster, Calibrator]:
    booster = train_booster(Xfit, yfit, features, params, args.rounds)
    calibrator = (
        Calibrator.fit(args.calibrator, margins(booster, Xcal, features), ycal)
        if len(ycal) else Calibrator.identity(args.calibrator)
    )
    return booster, calibrator


def split_fit_calib(groups: np.ndarray, pool: np.ndarray, calib_frac: float, seed: int):
    """Group-wise split of `pool` into FIT and CALIBRATION indices (no video in both)."""
    if len(np.unique(groups[pool])) < 3:
        return pool, np.array([], dtype=int)
    gss = GroupShuffleSplit(n_splits=1, test_size=calib_frac, random_state=seed)
    fit_rel, cal_rel = next(gss.split(pool, groups=groups[pool]))
    return pool[fit_rel], pool[cal_rel]


def outer_splits(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int, stratified: bool):
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(n_splits, n_groups))
    dummy = np.zeros(len(y))
    if stratified:
        return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(dummy, y, groups))
    return list(GroupKFold(n_splits=n_splits).split(dummy, y, groups))


# ======================================================================================
# SHAP (shape-pinned) + deletion test
# ======================================================================================
def _normalize_shap(sv, n: int, f: int, k: int) -> np.ndarray:
    """Return (k, n, f) regardless of shap version (list-of-arrays vs 3-D ndarray layouts)."""
    if isinstance(sv, list):
        return np.stack([np.asarray(a) for a in sv], axis=0)
    arr = np.asarray(sv)
    if arr.ndim == 3:
        if arr.shape == (n, f, k):
            return np.transpose(arr, (2, 0, 1))
        if arr.shape == (k, n, f):
            return arr
        if arr.shape == (n, k, f):
            return np.transpose(arr, (1, 0, 2))
    raise ValueError(f"unexpected SHAP output shape {arr.shape} for n={n}, f={f}, k={k}")


def native_shap(booster: xgb.Booster, X, features) -> np.ndarray:
    contrib = booster.predict(xgb.DMatrix(X, feature_names=features), pred_contribs=True)  # (n, k, f+1)
    return np.transpose(contrib[:, :, : len(features)], (1, 0, 2))


def shap_by_class(booster: xgb.Booster, X, features) -> np.ndarray:
    """(n_classes, n_samples, n_features) SHAP values on the BASE booster (log-odds margin space)."""
    if shap is not None:
        try:
            explainer = shap.TreeExplainer(booster)
            sv = explainer.shap_values(pd.DataFrame(X, columns=features), check_additivity=False)
            arr = _normalize_shap(sv, X.shape[0], X.shape[1], K)
            SHAP_BACKEND["name"] = f"shap.TreeExplainer (shap {shap.__version__})"
            return arr
        except Exception as exc:
            print(f"[warn] shap.TreeExplainer failed ({exc!r}); using xgboost native TreeSHAP instead")
    SHAP_BACKEND["name"] = "xgboost native pred_contribs (TreeSHAP)"
    return native_shap(booster, X, features)


def deletion_pass(booster, X, y, shap_pred, baseline, features, rng, n_random: int = 8) -> dict:
    """Mask the top-k SHAP features (most supportive of the predicted class first) with train means
    and track P(original predicted class) and accuracy; compare with random-k masking."""
    n, F = X.shape
    rows = np.arange(n)[:, None]
    pred = booster_proba(booster, X, features).argmax(1)

    def curve(order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.zeros(F + 1)
        ok = np.zeros(F + 1)
        for k in range(F + 1):
            Xm = X.copy()
            if k > 0:
                cols = order[:, :k]
                Xm[rows, cols] = baseline[cols]
            P = booster_proba(booster, Xm, features)
            p[k] = P[np.arange(n), pred].sum()
            ok[k] = (P.argmax(1) == y).sum()
        return p, ok

    s_p, s_ok = curve(np.argsort(-shap_pred, axis=1))
    r_p = np.zeros(F + 1)
    r_ok = np.zeros(F + 1)
    for _ in range(n_random):
        order = rng.permuted(np.tile(np.arange(F), (n, 1)), axis=1)
        p, ok = curve(order)
        r_p += p / n_random
        r_ok += ok / n_random
    return {"shap_p": s_p, "shap_ok": s_ok, "rand_p": r_p, "rand_ok": r_ok, "n": n}


# ======================================================================================
# Metrics
# ======================================================================================
def default_bins(n: int) -> int:
    return int(np.clip(n // 25, 3, 10))


def equal_mass_ece(p: np.ndarray, t: np.ndarray, n_bins: int) -> float:
    n = len(p)
    if n == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ece = 0.0
    for b in np.array_split(order, min(n_bins, n)):
        if len(b):
            ece += len(b) / n * abs(float(p[b].mean()) - float(t[b].mean()))
    return float(ece)


def reliability_points(p: np.ndarray, t: np.ndarray, n_bins: int):
    order = np.argsort(p, kind="mergesort")
    bins = [b for b in np.array_split(order, min(n_bins, len(p))) if len(b)]
    return np.array([p[b].mean() for b in bins]), np.array([t[b].mean() for b in bins])


def compute_metrics(y: np.ndarray, P: np.ndarray, n_bins: int) -> dict[str, float]:
    n = len(y)
    pred = P.argmax(1)
    present = np.unique(y)
    out: dict[str, float] = {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
    }
    eces = []
    for k, name in enumerate(CLASSES):
        mask = y == k
        out[f"recall/{name}"] = float((pred[mask] == k).mean()) if mask.any() else float("nan")
        if mask.any():
            e = equal_mass_ece(P[:, k], mask.astype(float), n_bins)
            out[f"ece/{name}"] = e
            eces.append(e)
        else:
            out[f"ece/{name}"] = float("nan")
    out["ece_classwise_mean"] = float(np.mean(eces)) if eces else float("nan")
    conf = P.max(1)
    out["ece_top_label"] = equal_mass_ece(conf, (pred == y).astype(float), n_bins)
    onehot = np.eye(K)[y]
    out["brier"] = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))
    out["nll"] = float(-np.mean(np.log(np.clip(P[np.arange(n), y], 1e-12, 1.0))))
    return out


def cluster_bootstrap(groups: np.ndarray, fn, n_boot: int, seed: int) -> dict[str, tuple[float, float]]:
    """Resample whole videos with replacement; return 95% percentile CIs for every scalar in fn(idx)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(uniq))]
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        draws.append(fn(np.concatenate([members[i] for i in pick])))
    ci: dict[str, tuple[float, float]] = {}
    for key in draws[0]:
        vals = np.array([d[key] for d in draws], dtype=float)
        vals = vals[~np.isnan(vals)]
        ci[key] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (float("nan"), float("nan"))
    return ci


def metrics_with_ci(y, raw, cal, groups, n_bins, n_boot, seed):
    point = {f"raw/{k}": v for k, v in compute_metrics(y, raw, n_bins).items()}
    point.update({f"cal/{k}": v for k, v in compute_metrics(y, cal, n_bins).items()})
    if len(np.unique(groups)) < 3 or n_boot <= 0:
        return point, {}

    def fn(idx):
        o = {f"raw/{k}": v for k, v in compute_metrics(y[idx], raw[idx], n_bins).items()}
        o.update({f"cal/{k}": v for k, v in compute_metrics(y[idx], cal[idx], n_bins).items()})
        return o

    return point, cluster_bootstrap(groups, fn, n_boot, seed)


def fmt(v: float) -> str:
    return "  n/a " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:6.3f}"


def print_metric_table(title: str, point: dict, ci: dict) -> None:
    print(f"\n{title}")
    print(f"{'metric':<32}{'raw':>8}{'calibrated':>12}   95% CI (calibrated, video-cluster bootstrap)")
    names = ["macro_f1", "accuracy", f"recall/{CLASSES[UNV]}", "ece_classwise_mean", f"ece/{CLASSES[UNV]}",
             "ece_top_label", "brier", "nll"]
    for name in names:
        r, c = point.get(f"raw/{name}", float("nan")), point.get(f"cal/{name}", float("nan"))
        lo, hi = ci.get(f"cal/{name}", (float("nan"), float("nan")))
        print(f"{name:<32}{fmt(r):>8}{fmt(c):>12}   [{fmt(lo).strip()}, {fmt(hi).strip()}]")
    print("per-class recall (calibrated): " + ", ".join(f"{n}={fmt(point[f'cal/recall/{n}']).strip()}" for n in CLASSES))


# ======================================================================================
# Gate: risk-coverage + cost-based threshold
# ======================================================================================
def risk_coverage(score: np.ndarray, is_bad: np.ndarray):
    """Emit claims in ascending P(Unverifiable). risk(c) = fraction of emitted claims that are Unverifiable."""
    order = np.argsort(score, kind="mergesort")
    bad = is_bad[order].astype(float)
    k = np.arange(1, len(score) + 1)
    risk = np.cumsum(bad) / k
    return k / len(score), risk, float(risk.mean())


def gate_cost_curve(p_unv: np.ndarray, y: np.ndarray, ratio: float, grid: np.ndarray) -> np.ndarray:
    is_unv = y == UNV
    blocked = p_unv[None, :] >= grid[:, None]
    fn = ((~blocked) & is_unv[None, :]).sum(1)      # Unverifiable but emitted  -> hallucination risk
    fp = (blocked & (~is_unv)[None, :]).sum(1)      # determinable but blocked  -> lost coverage
    return (ratio * fn + fp) / len(y)


def choose_threshold(p_unv, y, ratio, grid) -> tuple[float, np.ndarray]:
    costs = gate_cost_curve(p_unv, y, ratio, grid)
    return float(grid[int(np.argmin(costs))]), costs  # argmin ties -> lowest tau (safest)


def gate_stats(p_unv: np.ndarray, y: np.ndarray, tau: float) -> dict[str, float]:
    is_unv = y == UNV
    blocked = p_unv >= tau
    emitted = ~blocked
    tp = int((blocked & is_unv).sum()); fp = int((blocked & ~is_unv).sum())
    fn = int((emitted & is_unv).sum()); tn = int((emitted & ~is_unv).sum())
    nan = float("nan")
    return {
        "coverage": float(emitted.mean()),
        "fabrication_risk_among_emitted": fn / max(fn + tn, 1) if (fn + tn) else nan,
        "abstention_recall": tp / (tp + fn) if (tp + fn) else nan,
        "abstention_precision": tp / (tp + fp) if (tp + fp) else nan,
        "over_abstention_rate": fp / (fp + tn) if (fp + tn) else nan,
    }


# ======================================================================================
# Cross-validation
# ======================================================================================
def run_cv(X, y, groups, features, args, params) -> dict:
    n, F = X.shape
    raw = np.zeros((n, K)); cal = np.zeros((n, K)); fold_of = np.full(n, -1)
    shap_abs = np.zeros((K, F)); shap_n = 0
    deletion = {"shap_p": np.zeros(F + 1), "rand_p": np.zeros(F + 1), "shap_ok": np.zeros(F + 1), "rand_ok": np.zeros(F + 1), "n": 0}
    rng = np.random.default_rng(args.seed)
    native_diff = None
    splits = outer_splits(y, groups, args.n_splits, args.seed, args.stratified_groups)
    print(f"\n[cv] {len(splits)}-fold {'StratifiedGroupKFold' if args.stratified_groups else 'GroupKFold'} by '{args.group_col}' "
          f"| {len(np.unique(groups))} videos | {n} windows | calibrator={args.calibrator} | max_depth={args.max_depth} | rounds={args.rounds}")

    for fold, (tr, te) in enumerate(splits):
        fit_idx, cal_idx = split_fit_calib(groups, tr, args.calib_frac, args.seed + fold)
        booster, calibrator = fit_model(X[fit_idx], y[fit_idx], X[cal_idx], y[cal_idx], features, params, args)
        m = margins(booster, X[te], features)
        raw[te] = softmax(m, axis=1)
        cal[te] = calibrator.transform(m)
        fold_of[te] = fold

        sv = shap_by_class(booster, X[te], features)
        if native_diff is None:
            native_diff = float(np.max(np.abs(sv - native_shap(booster, X[te], features))))
        shap_abs += np.abs(sv).sum(axis=1)
        shap_n += len(te)
        pred = raw[te].argmax(1)
        shap_pred = sv[pred, np.arange(len(te)), :]
        baseline = pd.DataFrame(X[fit_idx]).mean().fillna(0.0).to_numpy()
        d = deletion_pass(booster, X[te], y[te], shap_pred, baseline, features, rng)
        for key in ("shap_p", "rand_p", "shap_ok", "rand_ok"):
            deletion[key] += d[key]
        deletion["n"] += d["n"]

        f1 = f1_score(y[te], cal[te].argmax(1), labels=np.unique(y[te]), average="macro", zero_division=0)
        extra = f" T={calibrator.params['T']:.2f}" if calibrator.kind == "temperature" else ""
        print(f"  fold {fold}: test videos={len(np.unique(groups[te]))} windows={len(te)} "
              f"fit/calib videos={len(np.unique(groups[fit_idx]))}/{len(np.unique(groups[cal_idx]))} macroF1={f1:.3f}{extra}")

    return {"raw": raw, "cal": cal, "fold": fold_of, "shap_abs": shap_abs / max(shap_n, 1),
            "deletion": deletion, "native_diff": native_diff}


def summarize_deletion(deletion: dict, F: int) -> dict:
    n = max(deletion["n"], 1)
    s, r = deletion["shap_p"] / n, deletion["rand_p"] / n
    sa, ra = deletion["shap_ok"] / n, deletion["rand_ok"] / n
    print("\n[shap] deletion sanity test (mask top-k features with train means; lower P(pred) = more faithful)")
    print(f"{'k':>3}  {'P(pred) SHAP-order':>20}  {'P(pred) random':>16}  {'acc SHAP-order':>15}  {'acc random':>11}")
    for k in range(F + 1):
        print(f"{k:>3}  {s[k]:>20.3f}  {r[k]:>16.3f}  {sa[k]:>15.3f}  {ra[k]:>11.3f}")
    passed = bool(s.mean() < r.mean() - 1e-6)
    print(f"mean P(pred): SHAP-order={s.mean():.3f} vs random={r.mean():.3f} -> {'PASS (SHAP ranking is faithful)' if passed else 'FAIL (ranking no better than random)'}")
    return {"passed": passed, "p_pred_shap_order": s.tolist(), "p_pred_random": r.tolist(),
            "acc_shap_order": sa.tolist(), "acc_random": ra.tolist()}


# ======================================================================================
# Plots
# ======================================================================================
def make_plots(out_dir: Path, y, raw, cal, p_unv, tau, n_bins, shap_imp_unv: dict) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warn] matplotlib unavailable ({exc}); skipping plots")
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    t = (y == UNV).astype(float)
    for label, P in (("raw", raw), ("calibrated", cal)):
        px, py = reliability_points(P[:, UNV], t, n_bins)
        ax.plot(px, py, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("mean predicted P(Unverifiable)"); ax.set_ylabel("observed frequency")
    ax.set_title("Reliability (equal-mass bins), Unverifiable"); ax.legend()
    fig.tight_layout(); path = out_dir / "reliability_unverifiable.png"; fig.savefig(path, dpi=150); plt.close(fig); saved.append(str(path))

    fig, ax = plt.subplots(figsize=(5, 4.5))
    is_bad = y == UNV
    cov, risk, aurc = risk_coverage(p_unv, is_bad)
    ocov, orisk, oaurc = risk_coverage(is_bad.astype(float), is_bad)
    ax.plot(cov, risk, label=f"gate (AURC={aurc:.3f})")
    ax.plot(ocov, orisk, "g:", label=f"oracle ({oaurc:.3f})")
    ax.axhline(is_bad.mean(), color="k", ls="--", lw=1, label=f"no gate ({is_bad.mean():.3f})")
    emitted_cov = float((p_unv < tau).mean())
    ax.axvline(emitted_cov, color="r", lw=1, label=f"tau={tau:.2f} (coverage {emitted_cov:.2f})")
    ax.set_xlabel("coverage (fraction of claims emitted)"); ax.set_ylabel("risk (fraction Unverifiable among emitted)")
    ax.set_title("Risk-coverage"); ax.legend(fontsize=8)
    fig.tight_layout(); path = out_dir / "risk_coverage.png"; fig.savefig(path, dpi=150); plt.close(fig); saved.append(str(path))

    fig, ax = plt.subplots(figsize=(5.5, 0.4 * max(len(shap_imp_unv), 3) + 1.2))
    items = sorted(shap_imp_unv.items(), key=lambda kv: kv[1])
    ax.barh([k for k, _ in items], [v for _, v in items])
    ax.set_xlabel("mean |SHAP| (margin space), class = Unverifiable"); ax.set_title("Global attributions (OOF)")
    fig.tight_layout(); path = out_dir / "shap_unverifiable.png"; fig.savefig(path, dpi=150); plt.close(fig); saved.append(str(path))
    return saved


# ======================================================================================
# Inference helper (import this from Layer 4)
# ======================================================================================
class HonestyGate:
    """Load the frozen model and produce gate decisions + SHAP attributions for new windows.

        gate = HonestyGate("models")
        decision = gate.predict({"blur_score": 80, ...})[0]
        claim = HardGatedClaim.from_gate(slot_id=..., probs=decision["probs"], threshold=gate.threshold,
                                         vlm_output={...}, shap_top_features=decision["top_shap"])
    """

    def __init__(self, models_dir: str | Path = "models"):
        d = Path(models_dir)
        self.meta = json.loads((d / "honesty_meta.json").read_text(encoding="utf-8"))
        self.features: list[str] = list(self.meta["features"])
        self.threshold = float(self.meta["gate"]["threshold"])
        self.booster = xgb.Booster()
        self.booster.load_model(str(d / self.meta["model_file"]))
        self.calibrator = Calibrator.from_dict(json.loads((d / self.meta["calibrator_file"]).read_text(encoding="utf-8")))

    def _matrix(self, rows) -> np.ndarray:
        if isinstance(rows, dict):
            rows = [rows]
        df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        return df.reindex(columns=self.features).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

    def predict_proba(self, rows) -> np.ndarray:
        X = self._matrix(rows)
        return self.calibrator.transform(margins(self.booster, X, self.features))

    def predict(self, rows, top_k: int = 3) -> list[dict]:
        X = self._matrix(rows)
        P = self.calibrator.transform(margins(self.booster, X, self.features))
        sv = shap_by_class(self.booster, X, self.features)
        out = []
        for i in range(len(X)):
            probs = {c: float(P[i, j]) for j, c in enumerate(CLASSES)}
            verdict, conf = gate_verdict_from_probs(probs, self.threshold)
            cls_idx = CLASSES.index(verdict)
            top = np.argsort(-np.abs(sv[cls_idx, i, :]))[:top_k]
            out.append({
                "probs": probs, "verdict": verdict, "confidence": conf,
                "p_unverifiable": probs["Unverifiable"], "blocked": verdict == "Unverifiable",
                "top_shap": [{"feature": self.features[j],
                              "value": None if np.isnan(X[i, j]) else float(X[i, j]),
                              "shap": float(sv[cls_idx, i, j])} for j in top],
            })
        return out


# ======================================================================================
# Main
# ======================================================================================
def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Layer-3 honesty (evidence reliability) model.")
    p.add_argument("--data", default="dataset/cooking_features.parquet")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--group-col", default="video_id")
    p.add_argument("--label-col", default=None)
    p.add_argument("--features", default=None, help="comma-separated feature columns (default: schema columns present)")
    p.add_argument("--allow-leaky-features", action="store_true")
    p.add_argument("--holdout-dishes", default="", help="comma-separated dish_id values removed before any tuning")
    p.add_argument("--dish-col", default="dish_id")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--stratified-groups", action="store_true")
    p.add_argument("--calib-frac", type=float, default=0.25)
    p.add_argument("--calibrator", choices=["temperature", "platt"], default="temperature")
    p.add_argument("--max-depth", type=int, default=3, choices=[3, 4])
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--cost-ratio", type=float, default=5.0, help="cost of emitting a number for an Unverifiable window, relative to blocking a determinable one")
    p.add_argument("--ece-bins", type=int, default=0, help="0 = auto (n//25 clipped to 3..10)")
    p.add_argument("--n-boot", type=int, default=300)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--synthetic", action="store_true", help="smoke test on synthetic data (numbers are meaningless)")
    args = p.parse_args(argv)
    if args.synthetic and args.models_dir == "models":
        args.models_dir = "models_synthetic"
        args.reports_dir = "reports_synthetic"
    return args


def main(argv=None) -> int:
    utf8_console()
    args = parse_args(argv)
    np.random.seed(args.seed)

    # ---------------- data ----------------
    if args.synthetic:
        print("=" * 78)
        print("SYNTHETIC SMOKE TEST: results below are meaningless. Never report them.")
        print("=" * 78)
        df = make_synthetic(args.seed)
        data_path, data_sha = None, None
    else:
        df, data_path = load_table(Path(args.data))
        data_sha = sha256_file(data_path)
        print(f"[data] loaded {len(df)} rows from {data_path}")

    label_col = args.label_col or next((c for c in LABEL_COL_CANDIDATES if c in df.columns), None)
    if label_col is None:
        raise SystemExit(f"[error] no label column found (tried {LABEL_COL_CANDIDATES})")
    if args.group_col not in df.columns:
        raise SystemExit(f"[error] group column '{args.group_col}' missing; grouped CV needs it")
    df = df.copy()
    df["_label"] = df[label_col].map(normalize_label)
    bad = df["_label"].isna() & df[label_col].notna()
    if bad.any():
        raise SystemExit(f"[error] unknown labels: {sorted(df.loc[bad, label_col].astype(str).unique())}; expected {CLASSES}")
    df = df[df["_label"].notna()].reset_index(drop=True)
    if "window_id" in df.columns and df["window_id"].duplicated().any():
        print("[warn] duplicate window_id values found")

    held = pd.DataFrame()
    if args.holdout_dishes:
        dishes = {d.strip() for d in args.holdout_dishes.split(",") if d.strip()}
        if args.dish_col not in df.columns:
            raise SystemExit(f"[error] --holdout-dishes needs column '{args.dish_col}'")
        mask = df[args.dish_col].astype(str).isin(dishes)
        held, df = df[mask].reset_index(drop=True), df[~mask].reset_index(drop=True)
        overlap = set(held[args.group_col]) & set(df[args.group_col])
        if overlap:
            raise SystemExit(f"[error] videos appear in both held-out and train dishes: {sorted(overlap)[:5]}")
        print(f"[holdout] dishes {sorted(dishes)} -> {len(held)} windows held out; {len(df)} remain for CV/training")

    features = select_features(df, args)
    X = df[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    y = df["_label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(dtype=int)
    groups = df[args.group_col].astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    counts = np.bincount(y, minlength=K)
    print(f"[data] features ({len(features)}): {features}")
    print("[data] class counts: " + ", ".join(f"{c}={counts[i]}" for i, c in enumerate(CLASSES)) + f" | videos={n_groups}")
    if n_groups < 4:
        raise SystemExit("[error] need at least 4 distinct videos for grouped CV + calibration split")
    if counts[UNV] < 10:
        print(f"[warn] only {counts[UNV]} Unverifiable examples: gate threshold and recall will be unreliable")

    params = xgb_params(args)
    n_bins = args.ece_bins or default_bins(len(y))

    # ---------------- cross-validation ----------------
    cv = run_cv(X, y, groups, features, args, params)
    raw, cal = cv["raw"], cv["cal"]
    print(f"[shap] backend: {SHAP_BACKEND['name']} | max |shap - native TreeSHAP| on fold 0 = {cv['native_diff']:.2e}")

    point, ci = metrics_with_ci(y, raw, cal, groups, n_bins, args.n_boot, args.seed)
    print_metric_table(f"OOF metrics (n={len(y)}, equal-mass bins={n_bins})", point, ci)
    deletion = summarize_deletion(cv["deletion"], len(features))

    # ---------------- gate ----------------
    p_unv = cal[:, UNV]
    is_unv = y == UNV
    grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
    tau, costs = choose_threshold(p_unv, y, args.cost_ratio, grid)
    cov, risk, aurc = risk_coverage(p_unv, is_unv)
    _, _, aurc_oracle = risk_coverage(is_unv.astype(float), is_unv)
    aurc_random = float(is_unv.mean())
    never_block = args.cost_ratio * float(is_unv.mean())
    always_block = float((~is_unv).mean())
    best_i = int(np.argmin(costs))
    stats = gate_stats(p_unv, y, tau)

    def gate_fn(idx):
        o = gate_stats(p_unv[idx], y[idx], tau)
        t_star, _ = choose_threshold(p_unv[idx], y[idx], args.cost_ratio, grid)
        o["tau_star"] = t_star
        o["aurc"] = risk_coverage(p_unv[idx], is_unv[idx])[2]
        return o

    gate_ci = cluster_bootstrap(groups, gate_fn, args.n_boot, args.seed + 1) if args.n_boot > 0 else {}
    print("\n[gate] rule: block VLM numbers iff calibrated P(Unverifiable) >= tau")
    print(f"[gate] cost = ({args.cost_ratio:g} x emitted-but-Unverifiable + 1 x blocked-but-determinable) / N")
    print(f"[gate] AURC={aurc:.4f}  (no-gate={aurc_random:.4f}, oracle={aurc_oracle:.4f})")
    print(f"[gate] tau={tau:.2f}  cost={costs[best_i]:.4f}  | never-block cost={never_block:.4f}  always-block cost={always_block:.4f}")
    lo, hi = gate_ci.get("tau_star", (float("nan"), float("nan")))
    print(f"[gate] bootstrap spread of tau* (95%): [{fmt(lo).strip()}, {fmt(hi).strip()}]  (wide = threshold is not stable at this n)")
    for k, v in stats.items():
        l2, h2 = gate_ci.get(k, (float("nan"), float("nan")))
        print(f"[gate] {k:<34}{fmt(v)}   [{fmt(l2).strip()}, {fmt(h2).strip()}]")
    print("[gate] NOTE: tau was selected on these same OOF predictions, so these gate numbers are mildly optimistic; "
          "the held-out dishes (if provided) are the honest estimate.")

    # ---------------- final fit ----------------
    all_idx = np.arange(len(y))
    fit_idx, cal_idx = split_fit_calib(groups, all_idx, args.calib_frac, args.seed)
    booster, calibrator = fit_model(X[fit_idx], y[fit_idx], X[cal_idx], y[cal_idx], features, params, args)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(models_dir / "honesty_xgb.json"))
    (models_dir / "honesty_calibrator.json").write_text(json.dumps(clean_json(calibrator.to_dict()), indent=2), encoding="utf-8")
    print(f"\n[final] fit videos={len(np.unique(groups[fit_idx]))} calibration videos={len(np.unique(groups[cal_idx]))} "
          f"calibrator={calibrator.kind} {calibrator.params if calibrator.kind == 'temperature' else ''}")

    # ---------------- held-out dishes (evaluated ONCE, nothing tuned on them) ----------------
    heldout = None
    if len(held):
        Xh = held[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        yh = held["_label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(dtype=int)
        gh = held[args.group_col].astype(str).to_numpy()
        mh = margins(booster, Xh, features)
        rawh, calh = softmax(mh, axis=1), calibrator.transform(mh)
        ph, cih = metrics_with_ci(yh, rawh, calh, gh, default_bins(len(yh)), args.n_boot, args.seed + 2)
        print_metric_table(f"HELD-OUT DISHES (frozen model, frozen tau={tau:.2f}, n={len(yh)})", ph, cih)
        gs = gate_stats(calh[:, UNV], yh, tau)
        print("[heldout gate] " + ", ".join(f"{k}={fmt(v).strip()}" for k, v in gs.items()))
        heldout = {"n": len(yh), "dishes": sorted(set(held[args.dish_col].astype(str))), "metrics": ph, "metrics_ci": cih, "gate": gs}

    # ---------------- reports + artifacts ----------------
    shap_imp_unv = {f: float(v) for f, v in zip(features, cv["shap_abs"][UNV])}
    print("\n[shap] global mean |SHAP| for class Unverifiable (OOF): "
          + ", ".join(f"{k}={v:.3f}" for k, v in sorted(shap_imp_unv.items(), key=lambda kv: -kv[1])))
    plots = make_plots(Path(args.reports_dir), y, raw, cal, p_unv, tau, n_bins, shap_imp_unv)

    oof = pd.DataFrame({"group": groups, "y_true": [CLASSES[i] for i in y], "fold": cv["fold"]})
    if "window_id" in df.columns:
        oof.insert(0, "window_id", df["window_id"].to_numpy())
    for j, c in enumerate(CLASSES):
        oof[f"raw_p/{c}"] = raw[:, j]
        oof[f"cal_p/{c}"] = cal[:, j]
    Path(args.reports_dir).mkdir(parents=True, exist_ok=True)
    oof.to_csv(Path(args.reports_dir) / "honesty_oof_predictions.csv", index=False)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic": bool(args.synthetic),
        "classes": CLASSES,
        "unverifiable_index": UNV,
        "features": features,
        "model_file": "honesty_xgb.json",
        "calibrator_file": "honesty_calibrator.json",
        "gate": {
            "rule": "block iff calibrated P(Unverifiable) >= threshold",
            "threshold": tau,
            "cost_ratio_hallucination_vs_overabstain": args.cost_ratio,
            "selected_on": "grouped out-of-fold calibrated probabilities",
            "oof_stats": stats,
            "oof_stats_ci95": gate_ci,
            "oof_cost": float(costs[best_i]),
            "never_block_cost": never_block,
            "always_block_cost": always_block,
        },
        "risk_coverage": {"aurc": aurc, "aurc_random": aurc_random, "aurc_oracle": aurc_oracle},
        "cv_metrics": point,
        "cv_metrics_ci95": ci,
        "shap": {"backend": SHAP_BACKEND["name"], "max_abs_diff_vs_native": cv["native_diff"],
                 "global_mean_abs_unverifiable": shap_imp_unv, "deletion_test": deletion},
        "heldout": heldout,
        "training": {
            "xgb_params": params, "rounds": args.rounds, "calibrator": args.calibrator, "calib_frac": args.calib_frac,
            "n_windows": int(len(y)), "n_videos": int(n_groups),
            "class_counts": {c: int(counts[i]) for i, c in enumerate(CLASSES)},
            "group_col": args.group_col, "n_splits": args.n_splits, "stratified_groups": args.stratified_groups,
            "seed": args.seed, "ece_bins": n_bins, "holdout_dishes": args.holdout_dishes,
        },
        "feature_means": {f: float(v) for f, v in zip(features, pd.DataFrame(X).mean().fillna(0.0).to_numpy())},
        "dataset": {"path": str(data_path) if data_path else None, "sha256": data_sha, "n_rows": int(len(df) + len(held))},
        "versions": {
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "xgboost": xgb.__version__, "shap": getattr(shap, "__version__", None),
        },
    }
    (models_dir / "honesty_meta.json").write_text(json.dumps(clean_json(meta), indent=2), encoding="utf-8")

    print("\n[saved]")
    for name in ("honesty_xgb.json", "honesty_calibrator.json", "honesty_meta.json"):
        print(f"  {models_dir / name}")
    print(f"  {Path(args.reports_dir) / 'honesty_oof_predictions.csv'}")
    for pth in plots:
        print(f"  {pth}")
    print(f"\nFROZEN gate threshold tau = {tau:.2f}. Do not retune it after looking at held-out dishes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
