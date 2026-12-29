#!/usr/bin/env python3
"""
Stage 5D: one-shot held-out offline evaluation on segment D.

The frozen Ridge predictor is evaluated without any refitting or retuning.
Persistence is reported as the mandatory baseline.

D results are descriptive test evidence. This script NEVER changes model,
thresholds, horizon, history length, aggregation, or feature set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from papa_future_psi_common import (
    apply_feature_normalizer,
    build_windows,
    regression_metrics,
    sha256_file,
    threshold_metrics,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("canonical_d", type=Path)
    ap.add_argument("--model-artifact", type=Path, required=True)
    ap.add_argument("--predictor-freeze", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    artifact = joblib.load(args.model_artifact)
    freeze = json.loads(args.predictor_freeze.read_text(encoding="utf-8"))

    if artifact["predictor_freeze_sha256"] != sha256_file(args.predictor_freeze):
        raise RuntimeError(
            "Model artifact was not fit from the supplied predictor-freeze record"
        )

    # Verify frozen coordinates.
    if artifact["model_kind"] != "Ridge":
        raise RuntimeError("Held-out evaluator expects Ridge")
    if artifact["feature_set"] != freeze["feature_set"]:
        raise RuntimeError("Feature-set mismatch")
    if int(artifact["horizon_s"]) != int(freeze["horizon_s"]):
        raise RuntimeError("Horizon mismatch")

    d = pd.read_csv(args.canonical_d)
    if set(d["segment"].astype(str).unique()) != {"D"}:
        raise RuntimeError("Held-out file must contain D only")
    if set(d["role"].astype(str).unique()) != {"offline_test"}:
        raise RuntimeError("Held-out D role must be offline_test")
    if set(pd.to_numeric(d["replicas"]).astype(int).unique()) != {1, 2, 3, 4}:
        raise RuntimeError("Held-out D must contain r1-r4")

    features = artifact["features"]
    target = artifact["target"]
    for c in [*features, target, "canonical_elapsed_s"]:
        if c not in d.columns:
            raise RuntimeError(f"D canonical dataset missing {c}")

    w = build_windows(
        d,
        features,
        int(artifact["horizon_s"]),
        window_steps=int(artifact["window_steps"]),
        cadence_s=int(artifact["cadence_s"]),
    )

    mean = np.asarray(artifact["normalization_mean"], dtype=float)
    std = np.asarray(artifact["normalization_std"], dtype=float)
    Xn = apply_feature_normalizer(w.X, mean, std).reshape(len(w.X), -1)

    ridge_pred = artifact["model"].predict(Xn)
    persistence_pred = w.current_psi.copy()

    pooled_rows = []
    threshold_rows = []

    for model_name, pred in [
        ("Frozen-Ridge", ridge_pred),
        ("Persistence", persistence_pred),
    ]:
        row = {
            "model": model_name,
            "n": int(len(w.y)),
            **regression_metrics(w.y, pred),
        }
        pooled_rows.append(row)

        for tname, thr in artifact["thresholds"].items():
            threshold_rows.append({
                "model": model_name,
                "threshold_name": tname,
                **threshold_metrics(w.y, pred, w.current_psi, float(thr)),
            })

    pooled = pd.DataFrame(pooled_rows)
    threshold_df = pd.DataFrame(threshold_rows)

    # Per-run / replica test metrics.
    per_run = []
    preds = []
    for run in sorted(set(w.run_name)):
        m = w.run_name == run
        for model_name, pred_all in [
            ("Frozen-Ridge", ridge_pred),
            ("Persistence", persistence_pred),
        ]:
            pred = pred_all[m]
            row = {
                "run_name": run,
                "replicas": int(w.replicas[m][0]),
                "model": model_name,
                "n": int(m.sum()),
                **regression_metrics(w.y[m], pred),
            }
            nom = threshold_metrics(
                w.y[m],
                pred,
                w.current_psi[m],
                float(artifact["thresholds"]["nominal"]),
            )
            row.update({
                "nominal_lead_opportunity_count": nom["lead_opportunity_count"],
                "nominal_lead_opportunity_recall": nom["lead_opportunity_recall"],
                "nominal_early_false_alarm_rate": nom["early_false_alarm_rate"],
                "nominal_precision": nom["precision"],
                "nominal_recall": nom["recall"],
                "nominal_f1": nom["f1"],
            })
            per_run.append(row)

        preds.append(pd.DataFrame({
            "run_name": w.run_name[m],
            "replicas": w.replicas[m],
            "anchor_s": w.anchor_s[m],
            "target_s": w.target_s[m],
            "current_psi": w.current_psi[m],
            "future_psi": w.y[m],
            "ridge_predicted_future_psi": ridge_pred[m],
            "persistence_predicted_future_psi": persistence_pred[m],
        }))

    per_run_df = pd.DataFrame(per_run)
    predictions = pd.concat(preds, ignore_index=True)

    pooled.to_csv(args.out / "heldout_D_pooled_metrics.csv", index=False)
    threshold_df.to_csv(args.out / "heldout_D_threshold_metrics.csv", index=False)
    per_run_df.to_csv(args.out / "heldout_D_per_run_metrics.csv", index=False)
    predictions.to_csv(args.out / "heldout_D_predictions.csv", index=False)

    r = pooled.set_index("model")
    ridge_rmse = float(r.loc["Frozen-Ridge", "rmse"])
    pers_rmse = float(r.loc["Persistence", "rmse"])
    ridge_mae = float(r.loc["Frozen-Ridge", "mae"])
    pers_mae = float(r.loc["Persistence", "mae"])

    rmse_improvement = (
        (pers_rmse - ridge_rmse) / pers_rmse
        if pers_rmse > 0 else np.nan
    )
    mae_improvement = (
        (pers_mae - ridge_mae) / pers_mae
        if pers_mae > 0 else np.nan
    )

    wide = per_run_df.pivot(
        index=["run_name", "replicas"],
        columns="model",
        values="rmse",
    )
    runs_better = int(
        (wide["Frozen-Ridge"] < wide["Persistence"]).sum()
    )

    nom = threshold_df[
        threshold_df["threshold_name"] == "nominal"
    ].set_index("model")

    lines = [
        "PAPA held-out D offline evaluation",
        "==================================",
        "",
        "Frozen design:",
        f"  model       : Ridge(alpha={artifact['ridge_alpha']})",
        f"  features    : {artifact['features']}",
        f"  target      : {artifact['target']} @ H{artifact['horizon_s']}",
        f"  history     : {artifact['history_s']} s",
        f"  thresholds  : {artifact['thresholds']}",
        "",
        "Continuous future-PSI test:",
        f"  Ridge RMSE       : {ridge_rmse:.6f}",
        f"  Persistence RMSE : {pers_rmse:.6f}",
        f"  RMSE improvement : {rmse_improvement*100:.2f}%",
        f"  Ridge MAE        : {ridge_mae:.6f}",
        f"  Persistence MAE  : {pers_mae:.6f}",
        f"  MAE improvement  : {mae_improvement*100:.2f}%",
        f"  runs where Ridge RMSE < persistence: {runs_better}/4",
        "",
        "Nominal theta operational diagnostic:",
        f"  true lead opportunities : {int(nom.loc['Frozen-Ridge','lead_opportunity_count'])}",
        f"  Ridge lead recall       : {nom.loc['Frozen-Ridge','lead_opportunity_recall']}",
        f"  Ridge early FAR         : {nom.loc['Frozen-Ridge','early_false_alarm_rate']}",
        f"  Ridge precision         : {nom.loc['Frozen-Ridge','precision']}",
        f"  Ridge recall            : {nom.loc['Frozen-Ridge','recall']}",
        f"  Ridge F1                : {nom.loc['Frozen-Ridge','f1']}",
        "",
        "Interpretation rule:",
        "  D is a one-shot held-out test. Do not retune the frozen predictor from these results.",
        "  Report both success and failure modes as test evidence.",
        "  If D generalization is acceptable, proceed to E shadow timing with the same frozen predictor.",
    ]

    txt = "\n".join(lines) + "\n"
    (args.out / "heldout_D_interpretation.txt").write_text(
        txt, encoding="utf-8"
    )

    manifest = {
        "schema": "papa-trackb-heldout-D-evaluation-v1",
        "canonical_D": {
            "path": str(args.canonical_d.resolve()),
            "sha256": sha256_file(args.canonical_d),
        },
        "model_artifact": {
            "path": str(args.model_artifact.resolve()),
            "sha256": sha256_file(args.model_artifact),
        },
        "predictor_freeze": {
            "path": str(args.predictor_freeze.resolve()),
            "sha256": sha256_file(args.predictor_freeze),
        },
        "rule": "one-shot held-out evaluation; no retuning from D",
    }
    (args.out / "heldout_D_evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
