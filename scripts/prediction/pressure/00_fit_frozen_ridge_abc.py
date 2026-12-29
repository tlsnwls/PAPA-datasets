#!/usr/bin/env python3
"""
Stage 5A: Final-fit the already-frozen Ridge future-PSI predictor on A+B+C.

IMPORTANT
---------
This is NOT another model-selection step.

The predictor design has already been frozen:
  - target       : psi_ema_max_hl40(t+20s)
  - history      : 30 x 20s = 600s
  - feature set  : PSI+Throttle
  - model        : Ridge
  - Ridge alpha  : recovered from the frozen Stage-4 ablation evidence

After model selection on A/B -> C, all development data A+B+C are used once
to fit the final predictor that will be evaluated on untouched segment D.

No D/E/F data are read by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from papa_future_psi_common import (
    FEATURE_SETS,
    TARGET_COL,
    apply_feature_normalizer,
    build_windows,
    fit_feature_normalizer,
    load_development_csv,
    sha256_file,
)


def verify_sha(path: Path, expected: str | None) -> None:
    if expected and sha256_file(path) != expected:
        raise RuntimeError(f"SHA256 mismatch: {path}")


def resolve_ridge_alpha(freeze: dict, model: str, feature_set: str, horizon: int) -> tuple[float, dict]:
    """
    Recover alpha from the Stage-4 ablation evidence referenced by the
    predictor-freeze record. This prevents choosing alpha after D is opened.
    """
    ev = freeze.get("evidence", {}).get("ablation_metrics", {})
    p = Path(ev.get("path", "")).expanduser()
    if not p.exists():
        raise FileNotFoundError(
            "Frozen ablation metrics are required to recover Ridge alpha: "
            f"{p}"
        )
    verify_sha(p, ev.get("sha256"))

    d = pd.read_csv(p)
    q = d[
        (d["model"].astype(str) == model)
        & (d["feature_set"].astype(str) == feature_set)
        & (pd.to_numeric(d["horizon_s"], errors="coerce") == horizon)
    ].copy()

    if len(q) != 1:
        raise RuntimeError(
            f"Expected exactly one frozen ablation row for "
            f"{model}/{feature_set}/H{horizon}; found {len(q)}"
        )

    alpha = float(q.iloc[0]["ridge_alpha"])
    if not np.isfinite(alpha):
        raise RuntimeError("Frozen Ridge alpha is not finite")

    return alpha, {
        "path": str(p.resolve()),
        "sha256": sha256_file(p),
        "selected_row": q.iloc[0].to_dict(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("canonical_abc", type=Path)
    ap.add_argument("--predictor-freeze", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    freeze = json.loads(args.predictor_freeze.read_text(encoding="utf-8"))

    model_name = str(freeze.get("model"))
    feature_set = str(freeze.get("feature_set"))
    horizon = int(freeze.get("horizon_s"))
    window_steps = int(freeze.get("window_steps", 30))
    cadence_s = int(freeze.get("cadence_s", 20))

    if model_name != "Ridge":
        raise RuntimeError(f"Stage-5 script expects frozen model=Ridge, got {model_name}")
    if feature_set != "PSI+Throttle":
        raise RuntimeError(
            f"Stage-5 script expects frozen feature_set=PSI+Throttle, got {feature_set}"
        )
    if horizon != 20:
        raise RuntimeError(f"Stage-5 script expects frozen H20, got H{horizon}")
    if TARGET_COL != freeze.get("target"):
        raise RuntimeError(
            f"Frozen target mismatch: expected {TARGET_COL}, got {freeze.get('target')}"
        )

    alpha, alpha_evidence = resolve_ridge_alpha(
        freeze, model_name, feature_set, horizon
    )

    df = load_development_csv(args.canonical_abc, cadence_s)

    # Hard split guard: all final-fit data must be A/B/C only.
    seen = set(df["segment"].astype(str).unique())
    if seen != {"A", "B", "C"}:
        raise RuntimeError(f"Final fit requires exactly A/B/C, found {sorted(seen)}")

    features = FEATURE_SETS[feature_set]
    w = build_windows(
        df,
        features,
        horizon,
        window_steps=window_steps,
        cadence_s=cadence_s,
    )

    # Final fit intentionally uses every development window from A+B+C.
    X = w.X
    y = w.y

    mean, std = fit_feature_normalizer(X)
    Xn = apply_feature_normalizer(X, mean, std).reshape(len(X), -1)

    model = Ridge(alpha=alpha)
    model.fit(Xn, y)

    artifact = {
        "schema": "papa-frozen-ridge-future-psi-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_kind": "Ridge",
        "ridge_alpha": alpha,
        "feature_set": feature_set,
        "features": features,
        "target": TARGET_COL,
        "horizon_s": horizon,
        "window_steps": window_steps,
        "cadence_s": cadence_s,
        "history_s": window_steps * cadence_s,
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "model": model,
        "fit_population": {
            "segments": ["A", "B", "C"],
            "windows": int(len(y)),
            "runs": int(len(set(w.run_name))),
        },
        "thresholds": freeze["thresholds"],
        "predictor_freeze_path": str(args.predictor_freeze.resolve()),
        "predictor_freeze_sha256": sha256_file(args.predictor_freeze),
        "canonical_abc_path": str(args.canonical_abc.resolve()),
        "canonical_abc_sha256": sha256_file(args.canonical_abc),
        "alpha_evidence": alpha_evidence,
    }

    model_path = args.out / "papa_frozen_ridge_H20_PSI_Throttle.joblib"
    joblib.dump(artifact, model_path)

    manifest = {
        k: v for k, v in artifact.items()
        if k not in {"model"}
    }
    manifest["model_artifact"] = {
        "path": str(model_path.resolve()),
        "sha256": sha256_file(model_path),
    }
    (args.out / "final_fit_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str),
        encoding="utf-8",
    )

    print("Final frozen predictor fit complete")
    print(f"  model         : Ridge(alpha={alpha:g})")
    print(f"  features      : {features}")
    print(f"  target        : {TARGET_COL} @ H{horizon}")
    print(f"  history       : {window_steps} x {cadence_s}s")
    print(f"  dev windows   : {len(y)}")
    print(f"  dev runs      : {len(set(w.run_name))}")
    print(f"  artifact      : {model_path}")
    print(f"  manifest      : {args.out / 'final_fit_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
