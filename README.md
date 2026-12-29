# PAPA datasets

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25741761.svg)](https://doi.org/10.5281/zenodo.25741761)

These datasets accompany *PAPA: Pressure-Aware Pod Autoscaling for Cloud-Native Containerized Workloads*. They connect CPU Pressure Stall Information (PSI) with resource contention, client latency, pressure forecasts and scaling decisions.

To check the prediction results, follow the [offline verification steps](#verify-the-pressure-forecasts). To compare autoscalers, start with the two `run-metrics.csv` files linked below. Neither task requires a Kubernetes cluster.

## Datasets by research question

| Question | Dataset and documentation | Scope |
|---|---|---|
| RQ1. CPU usage and resource contention | [Single-node contention](data/single-node-contention/README.md) | 20 runs across four combinations of CPU quota and contention. The plateau analysis uses 185 of 200 candidate observations. |
| RQ2. CPU pressure and service performance | [Pressure-service with fixed replica counts](data/pressure-service-fixed-replica/README.md) | 16 runs and 768 windows. Select `steady_primary == 1` for the 400 steady-state windows. |
| RQ3. Prediction of CPU pressure | [Pressure-service prediction](data/pressure-service-prediction/README.md) | 12 runs for the final fit and 4 independent test runs, with 588 test windows. |
| RQ3. Prediction of CPU pressure | [ResNet-app prediction](data/resnet-app-prediction/README.md) | 119 training runs in 49 workload groups and 8 independent test runs, with 680 test windows. |
| RQ4. Autoscaling performance | [Pressure-service autoscaling](data/pressure-service-closed-loop/README.md) | 16 runs for the main comparison and 16 additional runs for threshold sensitivity. |
| RQ4. Autoscaling performance | [ResNet-app autoscaling](data/resnet-app-closed-loop/README.md) | 48 runs covering four policies, three workloads and four randomized rounds. |

The prediction experiments use fixed replica counts. The autoscaling experiments record how the controller changes the number of replicas under load. Use the prediction datasets to evaluate forecasts and the autoscaling datasets to evaluate service performance.

## Verify the pressure forecasts

Run these commands from the repository root with Python 3.12. The checksum command uses GNU `sha256sum` and covers only the prediction files.

```bash
sha256sum -c scripts/prediction/SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/prediction/requirements.txt
python -B scripts/prediction/verify.py
```

The [verification script](scripts/prediction/verify.py) checks validation scores, refits the Ridge models and compares held-out forecasts and errors with the recorded results. It writes intermediate files to a temporary directory. A successful run ends with `PASS: RQ3 validation, refit and test comparisons.` See the [reference output](scripts/prediction/expected-output.txt).

| Application | Horizon | Training windows | Test windows | Ridge RMSE | Persistence RMSE |
|---|---:|---:|---:|---:|---:|
| Pressure-service | 20 s | 1,764 | 588 | 0.01108 | 0.01210 |
| ResNet-app | 60 s | 2,597 | 680 | 0.03779 | 0.04306 |

Root mean squared error (RMSE) is expressed in CPU pressure fractions. Persistence uses the current pressure as the forecast. The reference output also reports mean absolute error and threshold crossings.

For Pressure-service, segments A and B train the candidates, C is used for selection, and the final fit uses A through C. Segment D is reserved for testing. For ResNet-app, the original training report retained aggregate validation scores. The [reconstructed fold assignments](data/resnet-app-prediction/metadata/reconstructed-folds.csv) reproduce those scores for all 12 candidate combinations. The original assignments were not saved, so use the verification script to keep the splits consistent.

## Compare autoscaling policies

| Name in the paper | Pressure-service ID | ResNet-app ID |
|---|---|---|
| PAPA-Reactive | `psi_reactive` | `psi_reactive` |
| PAPA-Proactive | `papa` | `papa` |
| CPU-Reactive | `cpu_matched` | `cpu_reactive` |
| CPU-HPA | `cpu_hpa` | `cpu_hpa` |

- **[Pressure-service run metrics](data/pressure-service-closed-loop/run-metrics.csv).** For the main comparison, keep `threshold` values `cpu80` and `nominal`. The nominal pressure threshold is 0.20. The `low` and `high` settings use 0.15 and 0.25. The controller, service and replica traces are included. The [export script](scripts/export_pressure_service_traces.py) is only needed to regenerate them from the original run directories.
- **[ResNet-app run metrics](data/resnet-app-closed-loop/run-metrics.csv).** Compare policies separately for Step, Ramp and Trace. Both PAPA strategies use a pressure threshold of 0.24. The [workload schedules](data/resnet-app-closed-loop/workloads/) describe the offered load. The attempt log includes retries. Use the 48 selected runs in the metrics file for comparisons.

Within each application, join run tables by `plan_index`. The `block` field identifies a randomized round. Pair policies within the same round and workload. Repeated observations in one run describe its trajectory and do not count as independent repetitions.

## Interpret the measurements

- **CPU pressure.** Where the controller aggregates pressure, it smooths CPU PSI separately for each replica and takes the maximum. A pressure value of 0.20 represents a fraction of 20%.
- **Latency.** The service-level objective (SLO) violation fraction is the proportion of intervals with a computable client p95 in which that p95 exceeds 800 ms. The intervals last 20 seconds for Pressure-service and 60 seconds for ResNet-app. Request failures and dropped iterations are separate outcomes.
- **Ready replica-minutes.** Integrate the number of ready replicas over the load period in minutes. For ResNet-app, count only the inference service. This measures available capacity, not CPU time.
- **Alignment.** Check units and sampling intervals in each dataset README. Align time within a run and preserve missing or inapplicable values.

## Related repositories

- [PAPA](https://github.com/tlsnwls/PAPA) contains the Kubernetes controller and fitted models for inference.
- [PAPA-Benchmarks](https://github.com/tlsnwls/PAPA-Benchmarks) contains the benchmark applications and deployment manifests.

## Licenses

- [CC BY 4.0](LICENSE-DATA) covers the original experimental data, research metadata, analysis outputs and dataset documentation.
- The [MIT License](LICENSE-CODE) covers the original scripts and PAPA Ridge predictor files.

See [LICENSE](LICENSE) for the file mapping, attribution and exclusions. External source materials retain their own terms.
