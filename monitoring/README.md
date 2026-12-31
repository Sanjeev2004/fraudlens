# FraudLens monitoring lab

Run from the project root in the payment lab environment with the monitoring extra installed.
Extract the Windows amd64 Prometheus 3.17.0 and Grafana OSS 13.4.1 distributions under
`artifacts/monitor-runtime/`, retaining their top-level directories.

1. Run `python -m scripts.model_monitor` after all four gold datasets and eight training reports and bundles exist. This imports historical scores and native joblib files into `artifacts/mlops/registry.db`. Keep the runs directory alongside it. The bundles require the original preprocessing code. Registration does not promote or deploy a model.
2. Run `python -m scripts.payment_lab --metrics` for a five-payment snapshot.
3. Run `python -m scripts.monitor_stack --check` to replay that snapshot through Prometheus and verify dashboard registration and both expected historical alerts via Grafana. This check assumes the original model results.
4. For live use, start `python -m scripts.payment_lab --serve --metrics` and then `python -m scripts.monitor_stack` in another terminal. Use the printed temporary credentials. Stop both with Ctrl+C. The dashboard and time series are disposable. Ports 8010, 9108, 9090 and 3000 must be available. Use only on a trusted local machine.

Payment counts and mean score cover the current lab session. A missing mean means no scored payments yet. The worker alert waits 30 seconds. Historical recall and average precision use existing test reports. Operation drift is half the sum of absolute changes in operation shares from train to test. Challenger recall below 60% and drift above 10% trigger illustrative alerts in Prometheus. No external notifications are sent. These thresholds need calibration before operational use. Live recall requires representative, delayed outcomes beyond the review queue.
