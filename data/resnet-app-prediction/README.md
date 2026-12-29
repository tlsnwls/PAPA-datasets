# ResNet-app prediction data

## Training

The corpus includes 119 eligible runs out of 124, grouped into 49 workload groups. Each run has a fixed replica count. Each CSV in `training/` corresponds to one horizon. The 20, 40 and 60 second files contain 2,638, 2,618 and 2,597 windows respectively. They overlap and must be evaluated separately.

- `run_id` identifies the run. `workload_group` keeps related runs together across validation folds. `family` identifies the type of load. `replicas` is the fixed number of instances.
- `source_epoch` and `target_epoch` are times in seconds. The input consists of three pairs at 20-second intervals. Columns x0, x2 and x4 hold smoothed CPU pressure. Columns x1, x3 and x5 hold mean throttling ratios. The most recent observation is the last pair.
- `current_psi` and `target_psi` are the observed pressure at the source and target. Ridge fits their difference. The deployed linear predictor incorporates the addition of current pressure. The Boolean column `future_threshold_entry` is a label, not an input.
- `metadata/` includes the corpus and exclusion manifests, curation report, original training report and fitted models. Local directory names in the attempt field of the manifests have been reduced to the attempt identifier.

## Validation reproducibility

The historical training report records Python 3.12.3, NumPy 2.5.3 and scikit-learn 1.9.1. It does not record individual fold assignments. The original command uses GroupKFold with five splits. With NumPy 2.3.5 and scikit-learn 1.8.0, its default split selected a penalty of 10 at 60 seconds. The archived model and report use 1.

The supplied `metadata/reconstructed-folds.csv` is a reconstruction, not an original experiment output. For each horizon, sort group identifiers lexicographically, apply a stable ascending sort by sample count, reverse that order, and assign each group to the lowest numbered fold with the fewest samples so far. Fold identifiers are zero based. This assignment reproduces the archived weighted validation RMSE and MAE for all 12 combinations of three horizons and four penalties. The reconstruction used training records only. Exact identity with the historical assignments cannot be established from aggregate metrics alone.

The verifier uses the assignment table, selects the penalty that minimizes weighted validation RMSE for each horizon, applies the original selection criteria, and compares the selected model with the archived model before loading the test windows.

## Independent evaluation

The original session is 20261002T051427Z. The test CSV contains 85 aligned windows from each of eight eligible runs covering Ramp and Trace at one through four replicas. The selected attempts are documented in `test/holdout-summary.csv`. The r3-ramp and r3-trace conditions use attempt02 and attempt03 respectively. All other conditions use attempt01.

Each row retains the original controller forecast in `recorded_prediction`. A forecast is matched to the observation approximately 60 seconds later with a tolerance of two seconds. The run and timestamp fields preserve the temporal order needed to evaluate upward crossings at 0.24. The original evaluation is recorded in `test/h60-holdout-report.json`. The threshold recall across windows and the fraction of upward crossings anticipated are different quantities.
