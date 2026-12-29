#!/usr/bin/env python3
"""Train and compare H20, H40 and H60 multi-replica Ridge predictors."""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from resnet_multireplica_data import (
    CADENCE_SECONDS,
    EMA_HALF_LIFE_SECONDS,
    HISTORY_STEPS,
    PRESSURE_THRESHOLD,
    Sample,
    read_samples,
)


FEATURES = ["psi_ema_max_hl40", "throttle_mean"]
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def arrays(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray([sample.x for sample in samples], dtype=float),
        np.asarray([sample.y for sample in samples], dtype=float),
        np.asarray([sample.workload_group for sample in samples]),
    )


def hierarchical_weights(samples: list[Sample]) -> np.ndarray:
    """Equal replica, family, run and then sample weight."""
    by_replica_family: dict[tuple[int, str], set[str]] = defaultdict(set)
    samples_per_run = Counter(sample.run_id for sample in samples)
    families_by_replica: dict[int, set[str]] = defaultdict(set)
    replicas = sorted({sample.replicas for sample in samples})
    if not replicas:
        raise ValueError("empty training sample set")
    for sample in samples:
        by_replica_family[(sample.replicas, sample.family)].add(sample.run_id)
        families_by_replica[sample.replicas].add(sample.family)
    weights = []
    for sample in samples:
        replica_weight = 1.0 / len(replicas)
        family_weight = 1.0 / len(families_by_replica[sample.replicas])
        run_weight = 1.0 / len(by_replica_family[(sample.replicas, sample.family)])
        sample_weight = 1.0 / samples_per_run[sample.run_id]
        weights.append(replica_weight * family_weight * run_weight * sample_weight)
    output = np.asarray(weights, dtype=float)
    return output * (len(output) / output.sum())


def normalization(x: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shaped = x.reshape(len(x), HISTORY_STEPS, len(FEATURES))
    repeated = np.repeat(weights, HISTORY_STEPS)
    mean = np.empty(len(FEATURES), dtype=float)
    std = np.empty(len(FEATURES), dtype=float)
    for feature in range(len(FEATURES)):
        values = shaped[:, :, feature].reshape(-1)
        mean[feature] = np.average(values, weights=repeated)
        variance = np.average((values - mean[feature]) ** 2, weights=repeated)
        std[feature] = math.sqrt(variance)
    if np.any(std <= 0) or not np.isfinite(std).all():
        raise ValueError("training data contains a constant or invalid feature")
    return mean, std


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    shaped = x.reshape(len(x), HISTORY_STEPS, len(FEATURES)).copy()
    return ((shaped - mean) / std).reshape(len(x), -1)


def fit_residual_ridge(samples: list[Sample], alpha: float) -> dict:
    x, y, _ = arrays(samples)
    weights = hierarchical_weights(samples)
    mean, std = normalization(x, weights)
    z = normalize(x, mean, std)
    residual = y - x[:, -2]
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(z, residual, sample_weight=weights)
    coefficients = np.asarray(model.coef_, dtype=float)
    coefficients[-2] += std[0]
    intercept = float(model.intercept_ + mean[0])
    return {
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "coefficients": coefficients.tolist(),
        "intercept": intercept,
    }


def predict(parameters: dict, x: np.ndarray) -> np.ndarray:
    mean = np.asarray(parameters["normalization_mean"], dtype=float)
    std = np.asarray(parameters["normalization_std"], dtype=float)
    coefficients = np.asarray(parameters["coefficients"], dtype=float)
    return normalize(x, mean, std) @ coefficients + float(parameters["intercept"])


def weighted_regression(y: np.ndarray, predicted: np.ndarray, weights: np.ndarray) -> dict:
    normalized = weights / weights.sum()
    error = predicted - y
    y_mean = float(np.sum(normalized * y))
    denominator = float(np.sum(normalized * (y - y_mean) ** 2))
    squared = float(np.sum(normalized * error ** 2))
    return {
        "n": int(len(y)),
        "mae": float(np.sum(normalized * np.abs(error))),
        "rmse": math.sqrt(squared),
        "bias": float(np.sum(normalized * error)),
        "r2": None if denominator == 0 else 1.0 - squared / denominator,
    }


def weighted_threshold(
    y: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray,
    threshold: float,
) -> dict:
    actual = y >= threshold
    signal = predicted >= threshold
    tp = float(weights[actual & signal].sum())
    fp = float(weights[~actual & signal].sum())
    fn = float(weights[actual & ~signal].sum())
    tn = float(weights[~actual & ~signal].sum())
    return {
        "threshold": threshold,
        "weighted_tp": tp,
        "weighted_fp": fp,
        "weighted_fn": fn,
        "weighted_tn": tn,
        "precision": None if tp + fp == 0 else tp / (tp + fp),
        "recall": None if tp + fn == 0 else tp / (tp + fn),
        "f1": None if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn),
    }


def future_entry_metrics(
    samples: list[Sample],
    predicted: np.ndarray,
    weights: np.ndarray,
    threshold: float,
) -> dict:
    current = np.asarray([sample.current_psi for sample in samples], dtype=float)
    target = np.asarray([sample.y for sample in samples], dtype=float)
    entry = (current < threshold) & (target >= threshold)
    eligible_negative = (current < threshold) & (target < threshold)
    signal = predicted >= threshold
    entry_weight = float(weights[entry].sum())
    negative_weight = float(weights[eligible_negative].sum())
    return {
        "events": int(entry.sum()),
        "detected_events": int((entry & signal).sum()),
        "weighted_recall": None if entry_weight == 0 else float(weights[entry & signal].sum() / entry_weight),
        "weighted_false_alarm_rate": (
            None
            if negative_weight == 0
            else float(weights[eligible_negative & signal].sum() / negative_weight)
        ),
    }


def crossing_event_metrics(
    samples: list[Sample],
    predicted: np.ndarray,
    threshold: float,
    horizon_seconds: int,
) -> dict:
    by_run: dict[str, list[tuple[Sample, float]]] = defaultdict(list)
    for sample, value in zip(samples, predicted):
        by_run[sample.run_id].append((sample, float(value)))
    events = 0
    leads: list[float] = []
    for rows in by_run.values():
        ordered = sorted(rows, key=lambda item: item[0].target_epoch)
        for (before, _), (after, _) in zip(ordered, ordered[1:]):
            if abs(after.target_epoch - before.target_epoch - CADENCE_SECONDS) > 2.0:
                continue
            if not (before.y < threshold <= after.y):
                continue
            events += 1
            crossing_epoch = after.target_epoch
            signals = [
                sample.source_epoch
                for sample, value in ordered
                if crossing_epoch - horizon_seconds - 0.5 <= sample.source_epoch < crossing_epoch - 0.5
                and sample.current_psi < threshold
                and value >= threshold
            ]
            if signals:
                leads.append(crossing_epoch - min(signals))
    ordered_leads = sorted(leads)
    median = None
    if ordered_leads:
        middle = len(ordered_leads) // 2
        median = (
            ordered_leads[middle]
            if len(ordered_leads) % 2
            else (ordered_leads[middle - 1] + ordered_leads[middle]) / 2.0
        )
    return {
        "events": events,
        "detected_events": len(leads),
        "recall": None if events == 0 else len(leads) / events,
        "lead_seconds": {
            "min": None if not leads else min(leads),
            "median": median,
            "mean": None if not leads else sum(leads) / len(leads),
            "max": None if not leads else max(leads),
        },
    }


def evaluate(
    samples: list[Sample],
    predicted: np.ndarray,
    threshold: float,
    horizon_seconds: int,
) -> dict:
    x, y, _ = arrays(samples)
    weights = hierarchical_weights(samples)
    persistence = x[:, -2]
    output = {
        "ridge": {
            "regression": weighted_regression(y, predicted, weights),
            "threshold": weighted_threshold(y, predicted, weights, threshold),
            "future_entry": future_entry_metrics(samples, predicted, weights, threshold),
            "crossing_events": crossing_event_metrics(
                samples, predicted, threshold, horizon_seconds
            ),
        },
        "persistence": {
            "regression": weighted_regression(y, persistence, weights),
            "threshold": weighted_threshold(y, persistence, weights, threshold),
            "future_entry": future_entry_metrics(samples, persistence, weights, threshold),
            "crossing_events": crossing_event_metrics(
                samples, persistence, threshold, horizon_seconds
            ),
        },
        "by_replica": {},
        "by_family": {},
        "by_source": {},
    }
    for attribute, destination in (
        ("replicas", "by_replica"),
        ("family", "by_family"),
        ("source", "by_source"),
    ):
        values = sorted({str(getattr(sample, attribute)) for sample in samples})
        for value in values:
            indices = [index for index, sample in enumerate(samples) if str(getattr(sample, attribute)) == value]
            subset = [samples[index] for index in indices]
            subset_prediction = predicted[indices]
            subset_x, subset_y, _ = arrays(subset)
            subset_weights = hierarchical_weights(subset)
            subset_persistence = subset_x[:, -2]
            output[destination][value] = {
                "ridge": weighted_regression(subset_y, subset_prediction, subset_weights),
                "persistence": weighted_regression(subset_y, subset_persistence, subset_weights),
                "ridge_threshold": weighted_threshold(subset_y, subset_prediction, subset_weights, threshold),
                "persistence_threshold": weighted_threshold(subset_y, subset_persistence, subset_weights, threshold),
                "ridge_future_entry": future_entry_metrics(
                    subset, subset_prediction, subset_weights, threshold
                ),
                "persistence_future_entry": future_entry_metrics(
                    subset, subset_persistence, subset_weights, threshold
                ),
                "ridge_crossing_events": crossing_event_metrics(
                    subset, subset_prediction, threshold, horizon_seconds
                ),
                "persistence_crossing_events": crossing_event_metrics(
                    subset, subset_persistence, threshold, horizon_seconds
                ),
            }
    return output


def grouped_oof(samples: list[Sample], alpha: float) -> np.ndarray:
    x, y, groups = arrays(samples)
    unique_groups = sorted(set(groups.tolist()))
    if len(unique_groups) < 5:
        raise ValueError("at least five workload groups are required")
    splitter = GroupKFold(n_splits=5)
    output = np.full(len(samples), np.nan)
    for train_index, test_index in splitter.split(x, y, groups):
        fold_samples = [samples[index] for index in train_index]
        parameters = fit_residual_ridge(fold_samples, alpha)
        output[test_index] = predict(parameters, x[test_index])
    if not np.isfinite(output).all():
        raise RuntimeError("grouped validation did not predict every sample")
    return output


def gain(baseline: float, candidate: float) -> float:
    return 0.0 if baseline == 0 else (baseline - candidate) / baseline


def candidate_gate(evaluation: dict) -> dict:
    ridge = evaluation["ridge"]
    persistence = evaluation["persistence"]
    mae_gain = gain(persistence["regression"]["mae"], ridge["regression"]["mae"])
    rmse_gain = gain(persistence["regression"]["rmse"], ridge["regression"]["rmse"])
    ridge_recall = ridge["threshold"]["recall"]
    persistence_recall = persistence["threshold"]["recall"]
    checks = {
        "mae_improvement_at_least_10_percent": mae_gain >= 0.10,
        "rmse_improvement_at_least_10_percent": rmse_gain >= 0.10,
        "threshold_recall_at_least_0p75": ridge_recall is not None and ridge_recall >= 0.75,
        "threshold_recall_not_below_persistence": (
            ridge_recall is not None
            and (persistence_recall is None or ridge_recall >= persistence_recall)
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "mae_improvement_fraction": mae_gain,
        "rmse_improvement_fraction": rmse_gain,
    }


def artifact(parameters: dict, horizon_seconds: int, alpha: float, metadata: dict) -> dict:
    return {
        "schema_version": 1,
        "model_type": "ridge-normalized-linear",
        "features": FEATURES,
        "flatten_order": "time-major-feature-minor",
        "history_steps": HISTORY_STEPS,
        "cadence_seconds": int(CADENCE_SECONDS),
        "horizon_seconds": horizon_seconds,
        "ema_half_life_seconds": int(EMA_HALF_LIFE_SECONDS),
        "metric_window_seconds": 60,
        **parameters,
        "metadata": metadata,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curated-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=PRESSURE_THRESHOLD)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "schema": "resnet-multireplica-ridge-training-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_contract": {
            "horizons_seconds": [20, 40, 60],
            "alpha_candidates": args.alphas,
            "split_unit": "workload_group",
            "folds": 5,
            "weighting": "equal replica, then equal steady/dynamic family, then equal run, then equal sample",
            "gate": {
                "mae_improvement_over_persistence": 0.10,
                "rmse_improvement_over_persistence": 0.10,
                "threshold_recall_minimum": 0.75,
                "threshold_recall_not_below_persistence": True,
            },
            "selection": "longest horizon passing every gate",
            "external_holdout_use": "approval only; never horizon selection",
            "sha_verification": False,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "candidates": [],
    }

    for horizon in (20, 40, 60):
        samples = read_samples(args.curated_dir / f"samples-h{horizon}.csv")
        weights = hierarchical_weights(samples)
        alpha_rows = []
        predictions: dict[float, np.ndarray] = {}
        for alpha in args.alphas:
            oof = grouped_oof(samples, alpha)
            predictions[alpha] = oof
            metrics = weighted_regression(
                np.asarray([sample.y for sample in samples]),
                oof,
                weights,
            )
            alpha_rows.append({"alpha": alpha, "weighted_oof_regression": metrics})
        selected_alpha = min(
            args.alphas,
            key=lambda alpha: (
                next(row for row in alpha_rows if row["alpha"] == alpha)["weighted_oof_regression"]["rmse"],
                alpha,
            ),
        )
        oof = predictions[selected_alpha]
        evaluation = evaluate(samples, oof, args.threshold, horizon)
        gate = candidate_gate(evaluation)
        parameters = fit_residual_ridge(samples, selected_alpha)
        model_name = f"resnet-ridge-multireplica-h{horizon}.json"
        model_metadata = {
            "training_method": "hierarchically weighted residual Ridge",
            "ridge_alpha": selected_alpha,
            "training_runs": len({sample.run_id for sample in samples}),
            "training_workload_groups": len({sample.workload_group for sample in samples}),
            "training_samples": len(samples),
            "replicas": sorted({sample.replicas for sample in samples}),
            "grouped_oof_gate": gate,
            "external_holdout_required": True,
        }
        (args.output_dir / model_name).write_text(
            json.dumps(
                artifact(parameters, horizon, selected_alpha, model_metadata),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )
        report["candidates"].append({
            "model": model_name,
            "horizon_seconds": horizon,
            "selected_alpha": selected_alpha,
            "samples": len(samples),
            "runs": len({sample.run_id for sample in samples}),
            "workload_groups": len({sample.workload_group for sample in samples}),
            "alpha_comparison": alpha_rows,
            "grouped_oof_evaluation": evaluation,
            "gate": gate,
        })

    passed = [candidate for candidate in report["candidates"] if candidate["gate"]["passed"]]
    selected = max(passed, key=lambda candidate: candidate["horizon_seconds"], default=None)
    report["provisional_selection"] = (
        {
            "status": "selected_pending_external_holdout",
            "model": selected["model"],
            "horizon_seconds": selected["horizon_seconds"],
            "reason": "longest horizon passing the predeclared grouped-validation gate",
        }
        if selected is not None
        else {
            "status": "no_candidate_passed",
            "model": None,
            "reason": "predictive advantage was not established against persistence",
        }
    )
    (args.output_dir / "training-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["provisional_selection"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
