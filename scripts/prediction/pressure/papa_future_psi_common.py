#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

TARGET_COL = "psi_ema_max_hl40"
CADENCE_S_DEFAULT = 20
WINDOW_STEPS_DEFAULT = 30

# Predictor inputs only. Request rate, replica count, latency, and failures are
# intentionally excluded from the model input.
FEATURE_SETS: Dict[str, List[str]] = {
    "PSI": [TARGET_COL],
    "CPU": ["cpu_quota_mean"],
    "Throttle": ["throttle_mean"],
    "PSI+CPU": [TARGET_COL, "cpu_quota_mean"],
    "PSI+Throttle": [TARGET_COL, "throttle_mean"],
    "Full": [TARGET_COL, "throttle_mean", "cpu_quota_mean"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from scipy.stats import spearmanr

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 3:
        return math.nan
    result = spearmanr(y_true[mask], y_pred[mask])
    return float(result.statistic)


def load_development_csv(path: Path, cadence_s: int) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {
        "run_name", "segment", "role", "replicas",
        "canonical_elapsed_s", TARGET_COL,
        "cpu_quota_mean", "throttle_mean",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Hard guard: Stage 4 development must not inspect D/E/F.
    segments = set(df["segment"].astype(str).unique())
    if not segments.issubset({"A", "B", "C"}):
        raise RuntimeError(
            "Stage-4 development is restricted to A/B/C. "
            f"Found segments: {sorted(segments)}"
        )

    roles = set(df["role"].astype(str).str.lower().unique())
    if not roles.issubset({"train", "validation"}):
        raise RuntimeError(f"Unexpected roles: {sorted(roles)}")

    # Preserve the frozen A+B train / C validation contract.
    if set(df.loc[df["role"].str.lower() == "train", "segment"].astype(str)) - {"A", "B"}:
        raise RuntimeError("Training rows must come only from segments A/B")
    if set(df.loc[df["role"].str.lower() == "validation", "segment"].astype(str)) - {"C"}:
        raise RuntimeError("Validation rows must come only from segment C")

    numeric = [
        "canonical_elapsed_s", TARGET_COL,
        "cpu_quota_mean", "throttle_mean", "replicas",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for run_name, g in df.groupby("run_name", sort=False):
        t = np.sort(g["canonical_elapsed_s"].dropna().to_numpy(float))
        if len(t) < 2:
            raise RuntimeError(f"{run_name}: fewer than 2 canonical timestamps")
        dt = np.diff(t)
        if not np.allclose(dt, cadence_s, atol=1e-6, rtol=0):
            bad = dt[~np.isclose(dt, cadence_s, atol=1e-6, rtol=0)]
            raise RuntimeError(
                f"{run_name}: non-{cadence_s}s canonical grid; "
                f"example deltas={bad[:10].tolist()}"
            )

    return df.sort_values(["run_name", "canonical_elapsed_s"]).reset_index(drop=True)


@dataclass
class WindowData:
    X: np.ndarray
    y: np.ndarray
    current_psi: np.ndarray
    run_name: np.ndarray
    segment: np.ndarray
    role: np.ndarray
    replicas: np.ndarray
    anchor_s: np.ndarray
    target_s: np.ndarray


def build_windows(
    df: pd.DataFrame,
    features: Sequence[str],
    horizon_s: int,
    window_steps: int = WINDOW_STEPS_DEFAULT,
    cadence_s: int = CADENCE_S_DEFAULT,
) -> WindowData:
    if horizon_s <= 0 or horizon_s % cadence_s != 0:
        raise ValueError("horizon_s must be a positive multiple of cadence_s")
    if window_steps <= 1:
        raise ValueError("window_steps must be > 1")

    h_steps = horizon_s // cadence_s
    Xs, ys, currents = [], [], []
    runs, segs, roles, reps, anchors, targets = [], [], [], [], [], []

    for run_name, g in df.groupby("run_name", sort=False):
        g = g.sort_values("canonical_elapsed_s").reset_index(drop=True)

        feat = g[list(features)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        target = pd.to_numeric(g[TARGET_COL], errors="coerce").to_numpy(float)
        times = pd.to_numeric(g["canonical_elapsed_s"], errors="coerce").to_numpy(float)

        first_anchor = window_steps - 1
        last_anchor = len(g) - h_steps - 1

        for end in range(first_anchor, last_anchor + 1):
            start = end - window_steps + 1
            target_idx = end + h_steps

            x = feat[start:end + 1]
            y = target[target_idx]
            cur = target[end]

            if x.shape != (window_steps, len(features)):
                continue
            if not np.isfinite(x).all() or not np.isfinite(y) or not np.isfinite(cur):
                continue

            # Defensive target-time check.
            if not math.isclose(
                float(times[target_idx] - times[end]),
                float(horizon_s),
                abs_tol=1e-6,
            ):
                raise RuntimeError(
                    f"{run_name}: target delta mismatch at anchor {times[end]}"
                )

            Xs.append(x)
            ys.append(y)
            currents.append(cur)
            runs.append(run_name)
            segs.append(str(g.loc[end, "segment"]))
            roles.append(str(g.loc[end, "role"]).lower())
            reps.append(int(g.loc[end, "replicas"]))
            anchors.append(float(times[end]))
            targets.append(float(times[target_idx]))

    if not Xs:
        raise RuntimeError("No usable temporal windows")

    return WindowData(
        X=np.stack(Xs),
        y=np.asarray(ys, dtype=float),
        current_psi=np.asarray(currents, dtype=float),
        run_name=np.asarray(runs, dtype=object),
        segment=np.asarray(segs, dtype=object),
        role=np.asarray(roles, dtype=object),
        replicas=np.asarray(reps, dtype=int),
        anchor_s=np.asarray(anchors, dtype=float),
        target_s=np.asarray(targets, dtype=float),
    )


def train_val_masks(w: WindowData) -> Tuple[np.ndarray, np.ndarray]:
    train = w.role == "train"
    val = w.role == "validation"
    if not train.any() or not val.any():
        raise RuntimeError("Both train and validation windows are required")
    return train, val


def fit_feature_normalizer(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # One mean/std per input feature, shared across all temporal positions.
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = np.mean(flat, axis=0)
    std = np.std(flat, axis=0, ddof=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(float), std.astype(float)


def apply_feature_normalizer(
    X: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (X - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "spearman": safe_spearman(y, pred),
        "bias": float(np.mean(pred - y)),
        "pred_min": float(np.min(pred)),
        "pred_max": float(np.max(pred)),
    }


def threshold_metrics(
    y: np.ndarray,
    pred: np.ndarray,
    current_psi: np.ndarray,
    threshold: float,
) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    cur = np.asarray(current_psi, dtype=float)

    actual = y >= threshold
    predicted = pred >= threshold

    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))

    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0
        else math.nan
    )

    lead = (cur < threshold) & actual
    quiet = (cur < threshold) & (~actual)

    lead_recall = float(np.mean(predicted[lead])) if lead.any() else math.nan
    early_false_alarm = float(np.mean(predicted[quiet])) if quiet.any() else math.nan

    return {
        "threshold": float(threshold),
        "future_high_count": int(actual.sum()),
        "future_high_fraction": float(actual.mean()),
        "predicted_high_count": int(predicted.sum()),
        "predicted_high_fraction": float(predicted.mean()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision) if np.isfinite(precision) else math.nan,
        "recall": float(recall) if np.isfinite(recall) else math.nan,
        "f1": float(f1) if np.isfinite(f1) else math.nan,
        "lead_opportunity_count": int(lead.sum()),
        "lead_opportunity_recall": lead_recall,
        "current_low_future_low_count": int(quiet.sum()),
        "early_false_alarm_rate": early_false_alarm,
    }


def per_run_metrics(
    w: WindowData,
    mask: np.ndarray,
    pred: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    rows = []
    idx = np.flatnonzero(mask)
    pred = np.asarray(pred, dtype=float)

    for run in sorted(set(w.run_name[idx])):
        local_global = idx[w.run_name[idx] == run]
        # pred is aligned to idx order, so map through positions.
        pos = np.flatnonzero(w.run_name[idx] == run)
        y = w.y[local_global]
        p = pred[pos]
        cur = w.current_psi[local_global]

        row = {
            "run_name": run,
            "segment": str(w.segment[local_global][0]),
            "replicas": int(w.replicas[local_global][0]),
            "n": len(local_global),
        }
        row.update(regression_metrics(y, p))
        row.update({
            f"nom_{k}": v
            for k, v in threshold_metrics(y, p, cur, threshold).items()
            if k != "threshold"
        })
        rows.append(row)

    return pd.DataFrame(rows)


def read_freeze_thresholds(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    t = obj.get("thresholds", {})

    # Support both current and prior freeze-record key names.
    low = t.get("low", t.get("scale_out_sensitive_low"))
    nominal = t.get("nominal")
    high = t.get("high", t.get("less_sensitive_high"))
    if low is None or nominal is None or high is None:
        raise ValueError(f"Freeze record lacks low/nominal/high thresholds: {path}")
    return {"low": float(low), "nominal": float(nominal), "high": float(high)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
