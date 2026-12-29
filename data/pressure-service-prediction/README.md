# Pressure-service prediction data

## Development and evaluation

Each segment contains four runs, one per replica count from one to four. Within each run, 177 aligned observations yield 147 windows using 30 history samples and a one-step forecast. The sampling interval is 20 seconds. A and B train the candidates, C selects inputs, and a final model is fitted on A, B and C. Only D is used to report the held-out errors.

| Location | Contents |
|---|---|
| training/canonical_samples_with_psi_candidates.csv | 2,124 development observations, including C. Use the role and segment columns when selecting inputs. |
| training/future_psi_anchors_H20.csv | 1,764 development windows identified by run and forecast time |
| validation/future_psi_validation_metrics.csv | Candidate errors on C for the feature and horizon comparison |
| metadata/settings.json | Portable copy of the selected settings. The validation evidence path is relative to the repository root and unrelated historical file references were removed. |
| test/canonical_D_20s_with_frozen_psi.csv | 708 aligned observations from D |
| test/heldout_D_predictions.csv | Observed and predicted pressure for 588 test windows |
| test/heldout_D_*metrics.csv | Pooled, per-run and threshold results |

## Reading the data

Use `run_name` and `canonical_elapsed_s` to order each run. Segment identifies the workload split. The columns `anchor_s` and `target_s` give the decision and future measurement times in seconds. The pressure signal is `psi_ema_max_hl40`, the maximum of smoothed per-replica CPU PSI values with a 40-second half-life. The second feature, `throttle_mean`, is the mean throttling ratio. Both are fractions. The CPU comparison uses `cpu_quota_mean`. Other recorded fields are not inputs to the final predictor.

The model standardizes both features using only the fitting split, flattens each history from oldest to newest and predicts future pressure directly. Adding throttling history to PSI reduced validation RMSE by 14.62% at 20 seconds. The nominal crossing threshold is 0.20. The two other thresholds in the evaluation files are sensitivity settings.
