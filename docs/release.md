# FraudLens local release

## Start the workspace

From the repository root in PowerShell, run the following with the existing project environment.

```powershell
.venv/Scripts/python.exe -m scripts.release_lab --metrics --backup-on-exit
```

Open http://127.0.0.1:8010/workspace once the temporary passwords appear. Keep the terminal private and running. Use Ctrl+C once and allow time for the optional backup and verification. A forced shutdown can lose the session. Omit both flags for a disposable run without monitoring or backups.

The gateway and wallet use separate loopback listeners. The workspace provides customer and staff views in one sign-in. Specialist pages for banking, fraud investigations and compliance maintain their own sessions. Register or set a transaction PIN in /bank before applying for a loan.

## Credit exercise

1. Use customer C1 and a temporary PIN. Open Loans in /workspace and enter synthetic income, current monthly obligations, principal and a term of 1 to 24 months.
2. Sign in as admin in another browser profile. Review the application and record a reason. Approval posts the principal from a dedicated clearing account. Only one pending or active loan is allowed per customer.
3. Refresh the customer view to repay some or all of the outstanding principal. A full repayment closes the loan. A freeze, insufficient funds or the daily limit can prevent a debit. The ledger books disbursements and repayments separately from cash deposits and withdrawals.

This is an interest-free simulation. The monthly estimate rounds up to a whole paise. Burden is (estimated payment + declared obligations) divided by income. The lab assigns LOW up to 30%, MEDIUM through 50% and HIGH above 50%. HIGH cannot be approved. There is no validated credit model, income verification, interest accrual, collection schedule or real lending.

## Data pipeline

Run `python -m scripts.pipeline` to validate the four preprocessed datasets and refresh `artifacts/pipeline/latest.json`. Missing silver files trigger preprocessing. Missing or older gold files trigger feature generation. Use `--rebuild` after changing raw files or feature code. The default command does not inspect raw-file revisions. The runner checks chronological split bounds, row totals, target counts, basic feature constraints and operation drift. It publishes the latest summary only after all datasets pass. Dataset rebuilds publish individually. The summary is not a transaction across data files.

Use `--every-minutes 60` to repeat while the process runs. It stops on failure. No background task or OS scheduler is installed. The pipeline never promotes or retrains a model.

## Monitoring and recovery

The optional loopback metrics listener uses port 9108 and requires the local MLflow import summary. See [monitoring](../monitoring/README.md) for Prometheus and Grafana. Alerts include worker failure, ledger discrepancies, ageing pending payments and historical model checks. Metrics also include outstanding loan principal in paise. Alerts are local only.

Run `python -m scripts.recovery` for a synthetic drill. The release runner's backup option uses PostgreSQL pg_dump at an exported snapshot, restores only the ledger schema into a fresh isolated cluster, compares every ledger table by sorted row fingerprints, checks migration checksums and reconciles balances. Archives and the latest verified.json are in artifacts/recovery. The database dumps are unencrypted and may contain lab notes and synthetic income. Keep them private. The restore check is for independent inspection. It does not resume an application session, restore Redis, replay Kafka, restore credentials or provide failover.

## Reproduce the release checks

Use Python 3.11, the project root and the wallet, streaming, ledger-test, benchmark, optimization, monitoring and dev extras. The local runner needs the existing BankSim challenger bundle and report, Kafka under artifacts/kafka-runtime/kafka_2.13-4.3.2 and redis-server on PATH or the portable build referenced by scripts/local_redis.py. Chrome checks also require Playwright and Google Chrome. Run the data pipeline and model import in a prepared dataset environment.

```powershell
python -m pytest -q
ruff check src scripts tests
python -m scripts.release_lab --check
uv build --wheel --out-dir artifacts/release
```

The Chrome check uses temporary ports and exercises sign-in, application, approval, mobile repayment, metrics and an isolated database restore. The wheel packages the Python library, web pages and migrations. Run lab scripts from the checkout. Model files, datasets, runtimes, configuration and local scripts are not included in the wheel.

See [wallet Compose](wallet-compose.md), [model governance and login](operations.md), [compliance](compliance.md) and [network research](aml-network.md). The release target is a trusted local simulator. Docker and external infrastructure need separate validation.
