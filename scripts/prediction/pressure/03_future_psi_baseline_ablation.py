#!/usr/bin/env python3
"""
Stage 4B: future-PSI baseline + feature ablation.

Models:
  * Persistence: yhat(t+H) = PSI(t)
  * Ridge: 30-step temporal window flattened after TRAIN-ONLY feature
    normalization. Ridge alpha is chosen by leave-one-TRAIN-RUN-out CV on A/B.

Feature sets:
  PSI
  CPU
  Throttle
  PSI+CPU
  PSI+Throttle
  Full

Primary continuous metrics:
  validation RMSE / MAE / Spearman.

Operational diagnostics use the already-frozen PSI thresholds; no probability
threshold is fitted. A forecast triggers when predicted future PSI >= theta.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

from papa_future_psi_common import (
    FEATURE_SETS,
    TARGET_COL,
    apply_feature_normalizer,
    build_windows,
    fit_feature_normalizer,
    load_development_csv,
    per_run_metrics,
    read_freeze_thresholds,
    regression_metrics,
    sha256_file,
    threshold_metrics,
    train_val_masks,
)


def choose_ridge_alpha(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: list[float],
) -> tuple[float, pd.DataFrame]:
    rows = []
    unique_runs = sorted(set(groups))

    for alpha in alphas:
        fold_rmse = []
        for held in unique_runs:
            fit = groups != held
            test = groups == held
            if fit.sum() == 0 or test.sum() == 0:
                continue

            # Fold-local normalization prevents held-out train run leakage.
            mean, std = fit_feature_normalizer(X[fit])
            xfit = apply_feature_normalizer(X[fit], mean, std).reshape(fit.sum(), -1)
            xtest = apply_feature_normalizer(X[test], mean, std).reshape(test.sum(), -1)

            model = Ridge(alpha=alpha)
            model.fit(xfit, y[fit])
            pred = model.predict(xtest)
            rmse = float(np.sqrt(mean_squared_error(y[test], pred)))
            fold_rmse.append(rmse)
            rows.append({
                "alpha": alpha,
                "held_out_train_run": held,
                "rmse": rmse,
                "n": int(test.sum()),
            })

        rows.append({
            "alpha": alpha,
            "held_out_train_run": "__MEAN__",
            "rmse": float(np.mean(fold_rmse)),
            "n": int(len(fold_rmse)),
        })

    table = pd.DataFrame(rows)
    mean_rows = table[table["held_out_train_run"] == "__MEAN__"]
    best = (
        mean_rows.sort_values(["rmse", "alpha"], ascending=[True, True])
        .iloc[0]
    )
    return float(best["alpha"]), table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("canonical_csv", type=Path)
    ap.add_argument("--freeze", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=[20, 40, 60])
    ap.add_argument("--window-steps", type=int, default=30)
    ap.add_argument("--cadence-seconds", type=int, default=20)
    ap.add_argument(
        "--ridge-alphas",
        nargs="+",
        type=float,
        default=[0.01, 0.1, 1.0, 10.0, 100.0],
    )
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = load_development_csv(args.canonical_csv, args.cadence_seconds)
    thresholds = read_freeze_thresholds(args.freeze)

    metric_rows = []
    threshold_rows = []
    cv_tables = []
    per_run_tables = []
    prediction_tables = []

    for horizon in args.horizons:
        # Persistence is feature-independent; use Full only to establish windows.
        w_base = build_windows(
            df,
            FEATURE_SETS["Full"],
            horizon,
            window_steps=args.window_steps,
            cadence_s=args.cadence_seconds,
        )
        trb, vab = train_val_masks(w_base)

        persistence_pred = w_base.current_psi[vab]
        row = {
            "model": "Persistence",
            "feature_set": "PSI(current)",
            "horizon_s": horizon,
            "split": "validation_C",
            "n": int(vab.sum()),
            "ridge_alpha": np.nan,
        }
        row.update(regression_metrics(w_base.y[vab], persistence_pred))
        metric_rows.append(row)

        for tname, thr in thresholds.items():
            tm = threshold_metrics(
                w_base.y[vab], persistence_pred,
                w_base.current_psi[vab], thr,
            )
            threshold_rows.append({
                "model": "Persistence",
                "feature_set": "PSI(current)",
                "horizon_s": horizon,
                "split": "validation_C",
                "threshold_name": tname,
                **tm,
            })

        pr = per_run_metrics(
            w_base, vab, persistence_pred, thresholds["nominal"]
        )
        pr.insert(0, "model", "Persistence")
        pr.insert(1, "feature_set", "PSI(current)")
        pr.insert(2, "horizon_s", horizon)
        per_run_tables.append(pr)

        for fs_name, features in FEATURE_SETS.items():
            w = build_windows(
                df, features, horizon,
                window_steps=args.window_steps,
                cadence_s=args.cadence_seconds,
            )
            tr, va = train_val_masks(w)

            best_alpha, cv = choose_ridge_alpha(
                w.X[tr], w.y[tr], w.run_name[tr], args.ridge_alphas
            )
            cv.insert(0, "feature_set", fs_name)
            cv.insert(1, "horizon_s", horizon)
            cv_tables.append(cv)

            mean, std = fit_feature_normalizer(w.X[tr])
            xtr = apply_feature_normalizer(w.X[tr], mean, std).reshape(tr.sum(), -1)
            xva = apply_feature_normalizer(w.X[va], mean, std).reshape(va.sum(), -1)

            model = Ridge(alpha=best_alpha)
            model.fit(xtr, w.y[tr])
            pred = model.predict(xva)

            row = {
                "model": "Ridge",
                "feature_set": fs_name,
                "horizon_s": horizon,
                "split": "validation_C",
                "n": int(va.sum()),
                "ridge_alpha": best_alpha,
            }
            row.update(regression_metrics(w.y[va], pred))
            metric_rows.append(row)

            for tname, thr in thresholds.items():
                tm = threshold_metrics(w.y[va], pred, w.current_psi[va], thr)
                threshold_rows.append({
                    "model": "Ridge",
                    "feature_set": fs_name,
                    "horizon_s": horizon,
                    "split": "validation_C",
                    "threshold_name": tname,
                    **tm,
                })

            pr = per_run_metrics(w, va, pred, thresholds["nominal"])
            pr.insert(0, "model", "Ridge")
            pr.insert(1, "feature_set", fs_name)
            pr.insert(2, "horizon_s", horizon)
            per_run_tables.append(pr)

            prediction_tables.append(pd.DataFrame({
                "model": "Ridge",
                "feature_set": fs_name,
                "horizon_s": horizon,
                "run_name": w.run_name[va],
                "segment": w.segment[va],
                "replicas": w.replicas[va],
                "anchor_s": w.anchor_s[va],
                "target_s": w.target_s[va],
                "current_psi": w.current_psi[va],
                "future_psi": w.y[va],
                "predicted_future_psi": pred,
            }))

    metrics = pd.DataFrame(metric_rows).sort_values(
        ["horizon_s", "rmse", "model", "feature_set"]
    )
    thresholds_df = pd.DataFrame(threshold_rows)
    cv_df = pd.concat(cv_tables, ignore_index=True)
    per_run_df = pd.concat(per_run_tables, ignore_index=True)
    preds_df = pd.concat(prediction_tables, ignore_index=True)

    metrics.to_csv(args.out / "future_psi_validation_metrics.csv", index=False)
    thresholds_df.to_csv(args.out / "future_psi_threshold_metrics.csv", index=False)
    cv_df.to_csv(args.out / "ridge_train_run_cv.csv", index=False)
    per_run_df.to_csv(args.out / "future_psi_validation_per_run.csv", index=False)
    preds_df.to_csv(args.out / "future_psi_ridge_validation_predictions.csv", index=False)

    # Human-readable shortlist table, not an automatic freeze.
    ridge = metrics[metrics["model"] == "Ridge"].copy()
    ridge["rank_within_horizon"] = ridge.groupby("horizon_s")["rmse"].rank(
        method="min", ascending=True
    )
    shortlist = ridge[ridge["rank_within_horizon"] <= 3].copy()
    shortlist.to_csv(args.out / "future_psi_ridge_shortlist.csv", index=False)

    interpretation = [
        "PAPA Stage 4B: Future-PSI baseline + feature ablation",
        "=====================================================",
        "",
        "Selection rules:",
        "1. Persistence is the mandatory temporal baseline.",
        "2. Prefer lower validation-C RMSE/MAE, but confirm performance is not driven by one replica run.",
        "3. At the frozen nominal threshold, inspect lead-opportunity recall AND early false-alarm rate.",
        "4. Do not select a feature set from threshold F1 alone: the target is continuous future PSI.",
        "5. Do not open D/E/F yet.",
        "",
        "Best Ridge row per horizon (validation C):",
    ]

    for h in sorted(set(metrics["horizon_s"])):
        r = ridge[ridge["horizon_s"] == h].sort_values("rmse").iloc[0]
        p = metrics[
            (metrics["horizon_s"] == h)
            & (metrics["model"] == "Persistence")
        ].iloc[0]
        interpretation.append(
            f"- H{h}: Ridge {r.feature_set}, RMSE={r.rmse:.5f}; "
            f"Persistence RMSE={p.rmse:.5f}; "
            f"delta={r.rmse - p.rmse:+.5f}"
        )

    (args.out / "future_psi_interpretation.txt").write_text(
        "\n".join(interpretation) + "\n", encoding="utf-8"
    )

    manifest = {
        "schema": "papa-trackb-future-psi-ablation-v1",
        "canonical_csv": str(args.canonical_csv.resolve()),
        "canonical_sha256": sha256_file(args.canonical_csv),
        "freeze_record": str(args.freeze.resolve()),
        "freeze_sha256": sha256_file(args.freeze),
        "target": TARGET_COL,
        "feature_sets": FEATURE_SETS,
        "horizons_s": args.horizons,
        "window_steps": args.window_steps,
        "cadence_s": args.cadence_seconds,
        "ridge_alphas": args.ridge_alphas,
        "normalization": "feature-wise mean/std fit only on A/B train windows",
        "ridge_alpha_selection": "leave-one-train-run-out CV on A/B only",
        "validation": "segment C only",
        "note": "Development result only; D/E/F remain unopened.",
    }
    (args.out / "future_psi_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(metrics.to_string(index=False))
    print()
    print((args.out / "future_psi_interpretation.txt").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
