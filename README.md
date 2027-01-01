# FraudLens · Fraud Detection, AML and Payment Simulation

**Measure how payment decisions affect fraud losses, review workload and system performance.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Models](https://img.shields.io/badge/Models-XGBoost%20%7C%20LightGBM%20%7C%20Logistic%20Regression-557C55)
![Interface](https://img.shields.io/badge/Dashboard-FraudLens-91AD68)
[![CI](https://github.com/Sanjeev2004/fraudlens/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanjeev2004/fraudlens/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

FraudLens is a local simulator for payment processing, fraud detection and anti-money laundering (AML) investigations. It connects model scores to payment decisions and measures the consequences for customers and reviewers. All payment and loss scenarios are simulated.

[Quick start](#quick-start) · [Model results](#model-results) · [Policy trade-offs](#policy-trade-offs) · [Engineering benchmarks](#engineering-benchmarks) · [Reproduce Phase 31](#reproduce-phase-31) · [API](#api-and-batch-predictions)

## Problem this project solves

How much fraud can a payment team catch with a limited review budget? On **89,093 BankSim transactions**, the model flagged **970** and caught **843 of 960 frauds**. Adding business rules caught two more frauds and affected 37 more legitimate transactions. Whether that trade-off pays off depends on how often intervention prevents a loss and how much each alert costs.

| Explore | What you can do |
| --- | --- |
| [Scoring quick start](#quick-start) | Train the original credit card classifier, inspect predictions in FastAPI and score CSV files. |
| [Banking simulator](docs/banking.md) | Submit payments, inspect ledger entries and exercise retries and reversals. |
| [AML network analysis](docs/aml-network.md) | Compare transaction features with account network signals. |
| [Phase 31 evaluation](docs/phase31.md) | Replay decisions and compare detection, workload, cost and service performance. |

## Payment flow

![BankSim payment flow from FastAPI through PostgreSQL, Kafka, Redis and risk scoring to the settlement decision](docs/payment-flow.svg)

[Edit in Excalidraw](docs/payment-flow.excalidraw) · [Payment API and retry behavior](docs/payment-api.md)

## Model results

Phase 31 snapshot generated January 1, 2027. Each row uses a separate held-out time period, model and threshold. Average precision (AP) summarizes ranking across thresholds. The other columns describe the selected operating point.

| Dataset | Test rows | AP | Precision | Recall | F1 | Alert rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BankSim | 89,093 | 95.190% | 86.907% | 87.812% | 87.358% | 1.089% |
| IBM AML | 761,639 | 64.376% | 62.853% | 62.652% | 62.753% | 0.204% |
| IEEE-CIS | 88,581 | 51.286% | 56.565% | 44.437% | 49.773% | 2.734% |
| PaySim | 918,617 | 99.980% | 100.000% | 99.900% | 99.950% | 0.436% |

**IBM AML** flagged 1,556 transactions, including 978 labeled laundering transactions. It missed 583. In a separate network experiment, adding graph features raised AP from **9.747% to 21.453%** and reduced false alerts from **1,974 to 1,611**. That experiment used a different training setup from the IBM AML model above.

## Policy trade-offs

The BankSim replay counts every review, verification or decline as an intervention. The base scenario assumes intervention prevents 60% of flagged fraud value. Each intervention costs 2 synthetic units, with another 5 for each false alert.

| BankSim policy | Interventions | Frauds caught | False alerts | Frauds missed | Estimated net benefit vs. no alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model at saved threshold | 970 | 843 | 127 | 117 | 270,988.41 |
| Model plus rules | 1,009 | 845 | 164 | 115 | 272,008.94 |
| Half the saved threshold | 1,133 | 894 | 239 | 66 | 274,293.99 |
| Higher threshold | 809 | 762 | 47 | 198 | 263,165.09 |

Adding rules increased estimated net benefit by **1,020.53 units** in the base scenario. Under the [low-effectiveness assumptions](config/phase31.json), it reduced net benefit by **30.20 units**. These estimates use synthetic transaction amounts. The alternative thresholds are exploratory and leave the saved policy unchanged.

## Engineering benchmarks

| Local workload | Observed result |
| --- | --- |
| Wallet with 8 workers, 48 submissions and 24 unique payments | 31.90 attempts/s, 15.87 settlements/s and zero reconciliation errors |
| Payment submission latency | P50 **220.66 ms**, P95 **556.08 ms**, P99 **584.42 ms** |
| Payment status lookup | Median latency fell from 13.64 ms cold to 11.78 ms cached |
| Kafka replay including polling and retry | **1,584 inputs/s** across 12,004 inputs, with 12,000 decisions, one duplicate and three rejected events |
| Redis-backed online replay | 1.70 ms single-event P95 and 373.8 MiB peak Redis memory |
| PostgreSQL restore check | 17 tables verified in 12.5 seconds |

Compared with the saved pre-pooling run at the same workload, submission throughput rose **3.52×** and P95 fell **82.26%**. These small, single-run comparisons depend on host load. Maximum concurrency and sustained production capacity remain unmeasured.

## Reproduce Phase 31

With the [local prerequisites and saved artifacts](docs/phase31.md) in place, run the following from the repository root in the project environment.

```bash
python -m scripts.phase31
```

This re-scores BankSim, checks its confusion matrix and combines the replay with saved model and service measurements. It writes `artifacts/phase31/report.md` and `artifacts/phase31/report.json` locally. The repository excludes generated reports, trained models and datasets.

To refresh Kafka and wallet measurements first, run `python -m scripts.kafka_lab` and then `python -m scripts.load_wallet` before regenerating the report. The [benchmark guide](docs/phase31.md) explains timing boundaries and scenario settings.

## How it works

The following walkthrough and [original measured results](#measured-results) cover the ULB credit card classifier. Its stratified split and dataset differ from the four chronological evaluations above.

![ULB classifier training from CSV validation through model selection, evaluation and export to FastAPI and the batch CLI](docs/training-flow.svg)

[Edit in Excalidraw](docs/training-flow.excalidraw) · [Training commands](#train-your-own-model)

## Quick start

### Requirements

- Python **3.11 or newer**
- Git
- Bash (Linux/macOS) or PowerShell (Windows)
- Internet access for first-time dependency installation and dataset download

A GPU is optional. The local launcher uses CPU training by default.

### 1. Clone the repository

```bash
git clone https://github.com/Sanjeev2004/fraudlens.git
cd fraudlens
```

### 2. Start the project

**Linux / macOS**

```bash
chmod +x run.sh
./run.sh
```

**Windows (PowerShell)**

```powershell
.\run.ps1
```

Optional Make targets (Linux/macOS): `make install`, `make test`, `make run`.

On a fresh setup, the launcher creates a virtual environment, installs dependencies,
downloads the dataset if needed, trains the models, and starts the application.
If `artifacts/model.joblib` already exists, it loads that model directly.

Environment overrides for `run.sh`: `MODEL_PATH=...` and `PORT=8001`.
For PowerShell: `.\run.ps1 -ModelPath artifacts/my-run/model.joblib -Port 8001`.

### 3. Open the application

| Page | Local URL |
| --- | --- |
| Dashboard | http://127.0.0.1:8000 |
| Interactive API documentation | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/health |

Keep the terminal running while using the app. Press **Ctrl+C** to stop the server.

<details>
<summary><strong>Manual setup</strong></summary>

Run these commands from the repository root. Create the virtual environment only
if `.venv` does not already exist, and download the dataset only if the CSV is missing.

**Linux / macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m fraud_detection.cli download --output data/creditcard.csv
.venv/bin/python -m fraud_detection.cli train --output artifacts/manual-run --jobs 2
export FRAUD_MODEL_PATH=artifacts/manual-run/model.joblib
.venv/bin/python -m uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m fraud_detection.cli download --output data/creditcard.csv
.\.venv\Scripts\python.exe -m fraud_detection.cli train --output artifacts/manual-run --jobs 2
$env:FRAUD_MODEL_PATH = "artifacts/manual-run/model.joblib"
.\.venv\Scripts\python.exe -m uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000
```

For another training run, choose a new output directory or use `--resume` with
identical settings.

</details>

## Explore the dashboard

| Section | What you can do |
| --- | --- |
| **Overview** | Inspect precision, recall, AP, fraud detection counts, and validation/test comparisons. |
| **Transaction scanner** | Load a held-out example, paste transaction JSON, or upload a numeric CSV. |
| **Model evaluation** | Compare test metrics, fit times, the selected model, and the saved threshold. |
| **Exports** | Download the evaluation report as JSON and prediction results as CSV. |

**Try it:** open **Transaction scanner**, choose an example, click **Load example**,
then **Score transactions**. The dashboard displays a fraud score and a
**Pass / Flag for review** decision for each transaction.

Dashboard batches support up to **1,000 transactions**; CSV uploads are limited
to **3 MB**. Use the CLI for the full dataset.

## Measured results

The following results come from the recorded full-dataset local CPU run dated
**September 18, 2026**. XGBoost was selected by **validation average precision**;
test results were not used to choose the model or tune its threshold.

| Dataset detail | Value |
| --- | ---: |
| Original transactions | 284,807 |
| Exact duplicates removed | 1,081 |
| Unique transactions | 283,726 |
| Fraud cases after deduplication | 473 |
| Held-out test transactions | 42,559 |
| Fraud cases in the test set | 71 |

| XGBoost test metric | Result |
| --- | ---: |
| Average precision | **0.7735** |
| Fraud precision | **75.34%** |
| Fraud recall | **77.46%** |
| F1 score | **0.7639** |
| ROC-AUC | **0.9711** |
| Accuracy | **99.9201%** |
| Detected / missed fraud | **55 / 16** |
| False alerts / correct legitimate predictions | **18 / 42,470** |

> **Why accuracy is not enough:** predicting every transaction as legitimate would
> already achieve **99.8332% accuracy**, while detecting **zero fraud cases**.
> Precision, recall, and AP provide a more useful picture of model performance.

The run's evidence is stored in generated `artifacts/report.json`,
`artifacts/comparison.csv`, and `artifacts/resume_bullets.md`. Datasets and trained
artifacts are excluded from Git; train locally or import an exported model after cloning.

## Dataset and input schema

This project uses the [ULB Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
containing anonymized European credit-card transactions from September 2013.

| Columns | Description |
| --- | --- |
| `Time` | Seconds elapsed since the first transaction in the dataset |
| `V1`–`V28` | Anonymized PCA-transformed features |
| `Amount` | Transaction amount |
| `Class` | Training label: `0` = legitimate, `1` = fraud |

Training requires all **30 features plus `Class`**. Prediction requests require
exactly the 30 features, with finite numeric values and nonnegative `Time` and
`Amount`. CSV inference accepts an optional `Class` column and removes it before scoring.

Raw card numbers and CVVs are not model inputs. This project does not reconstruct
the anonymized PCA features from raw payment details.

## Train your own model

### Default three-model run

```bash
.venv/bin/python -m fraud_detection.cli train --data data/creditcard.csv --output artifacts/my-run --jobs 2
```

### Automatically choose GPU or CPU

```bash
.venv/bin/python -m fraud_detection.cli train --device auto --output artifacts/auto-run
```

### Train only XGBoost

```bash
.venv/bin/python -m fraud_detection.cli train --models xgboost --output artifacts/xgb-only
```

### Resume an interrupted run

```bash
.venv/bin/python -m fraud_detection.cli train --data data/creditcard.csv --output artifacts/my-run --jobs 2 --resume
```

Completed models load from checkpoints. An unfinished model restarts its fit.
Resuming requires the same dataset, code, dependencies, and configuration.

| Option | Default | Purpose |
| --- | --- | --- |
| `--device` | `cpu` | `cpu`, `cuda`, or `auto`; explicit `cuda` requires working GPU support |
| `--jobs` | `2` | CPU thread limit for model fitting |
| `--max-trees` | `300` | Maximum boosting trees |
| `--patience` | `30` | Early-stopping patience |
| `--min-precision` | `0.80` | Validation precision target for threshold selection |
| `--seed` | `42` | Random seed |
| `--quick` | Off | Cap boosting at 40 trees while retaining all data rows |

To serve your new model:

```bash
MODEL_PATH=artifacts/my-run/model.joblib ./run.sh
# or: .\run.ps1 -ModelPath artifacts/my-run/model.joblib
```

An optional CPU-only four-model grid search also includes Random Forest:

```bash
.venv/bin/python -m fraud_detection.cli train --mode grid --output artifacts/grid --jobs 2
```

This performs **52 fits**, compared with three in the default workflow.
See [grid-search methodology](docs/grid-benchmark.md) for details.

## Train in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sanjeev2004/fraudlens/blob/main/notebooks/train_fraud_detection.ipynb)

The [standalone notebook](notebooks/train_fraud_detection.ipynb) embeds the training
source and provides a separate cell for each model.

1. Install the dependencies and configure your run.
2. Keep `DEVICE = "auto"` to use CUDA when available and CPU otherwise.
3. Run **Load the project training code**, then prepare the dataset and splits.
4. Run each model cell, followed by evaluation and export.
5. Download the serving ZIP and extract it into a new local folder, such as `artifacts/colab-fast`.
6. Install the recorded model dependencies and start the dashboard:

```bash
.venv/bin/python -m pip install -r artifacts/colab-fast/requirements-model.txt
MODEL_PATH=artifacts/colab-fast/model.joblib ./run.sh
```

Set `SAVE_TO_DRIVE = True` to preserve checkpoints across Colab runtime deletion.
To resume, keep the same `RUN_NAME`, settings, and `RESUME = True`. Choose a new run
name when changing code, dependencies, data, or the resolved training device.
The serving ZIP excludes training checkpoints and the raw dataset.

## Evaluation methodology

1. **Validate and deduplicate:** reject invalid features and conflicting labels;
   remove exact-feature duplicates before splitting.
2. **Separate the data:** use a seeded stratified 70/15/15 train/validation/test split.
3. **Fit without test exposure:** Logistic Regression uses training-only scaling.
   Boosters reserve 15% of the training partition for early stopping, separate
   from both validation and test.
4. **Choose thresholds on validation:** maximize recall subject to the requested
   precision target. If the target is unattainable, use maximum F1 and record it.
5. **Select and evaluate:** choose the model with the highest validation AP,
   freeze thresholds, and evaluate configured models on the held-out test set.
6. **Verify the export:** reload the CPU-ready model and check prediction and
   decision parity.

The validation precision target is not a guarantee of test precision. These are
single-split historical results, not evidence of future payment performance;
only 71 fraud cases are present in the recorded test set. Scores are not calibrated
fraud probabilities. Actual CUDA/T4 execution has not been verified in this workspace.

## Multi-Dataset FinTech Platform (Notebooks `01`–`25`)

Beyond the original **ULB** baseline, **FraudLens** now includes a full multi-dataset FinTech risk & payment operations suite:

| Stage | Notebooks | Details |
| --- | --- | --- |
| **Data Audit & EDA** | `01`–`04` | PaySim, BankSim, IEEE-CIS, and IBM AML (`HI-Small_Trans.csv`) |
| **Preprocessing & Features** | `05`–`12` | Chronological splits, silver/gold feature layers, leak-free rolling histories |
| **Baselines & Challengers** | `13`–`20` | LightGBM / XGBoost / CatBoost / Logistic Regression with validation-only calibration |
| **Decision Replay** | `21` | Historical policy simulation and shadow-rule comparison (`docs/decision-replay.md`) |
| **PostgreSQL Wallet Ledger** | `22` | Atomic double-entry ledger, idempotency, reversals, reconciliation (`docs/postgres-ledger.md`) |
| **Redis Online Features** | `23` | Lua-backed rolling velocity/counter store (`docs/redis-features.md`) |
| **Kafka Streaming Lab** | `24` | Event streaming pipeline simulation (`docs/kafka-lab.md`) |
| **Payment & Analyst API** | `25` | Payment operations API + analyst review UI (`docs/payment-api.md`) |

## IEEE-CIS v2 Upgrade (Chronological Split · TreeSHAP · Calibration · Risk Tiers)

Alongside the lightweight **ULB** baseline (`mlg-ulb/creditcardfraud`), FraudLens now
supports the real-world **IEEE-CIS Fraud Detection** dataset (~590K transactions,
~3.5% fraud rate, rich card/device/email/amount features):

- **Strict chronological split (`--split time`):** 70/15/15 ordered by `TransactionDT`, with boosting early-stopping drawn from the latest 15% of training only (zero future leakage).
- **Leak-free feature engineering:** `log_amount`, `amt_cents`, cyclical `hour_sin`/`hour_cos`, `day_of_week`, `missing_count`, `email_domain_match`, and `card_missing_count`.
- **Native explainability (`POST /explain`, `GET /feature-importance`):** exact TreeSHAP contributions for XGBoost/LightGBM and exact linear contributions for Logistic Regression — zero extra dependencies.
- **Calibration & business impact:** optional Platt scaling (`--calibrate`), Brier score, cost-optimal threshold (`--fp-cost`), fraud prevented vs review cost summary, and `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` risk tiers.
- **Dynamic FraudLens dashboard:** reads `GET /schema` and automatically adapts validation, CSV parsing (RFC-4180 quoted-comma safe), top risk drivers chart, calibration/impact cards, and per-transaction **Explain risks** badges.

### Quick IEEE-CIS commands

```bash
# 1. Download (requires accepting competition rules on Kaggle once)
python -m fraud_detection.cli download --dataset ieee --output data/ieee-fraud-detection

# 2. Train with chronological split, Platt calibration & TreeSHAP export
python -m fraud_detection.cli train --dataset ieee --data data/ieee-fraud-detection \
  --output artifacts/ieee-v2 --split time --calibrate --fp-cost 10 --device auto

# 3. Serve the trained IEEE-CIS model & dashboard
FRAUD_MODEL_PATH=artifacts/ieee-v2/model.joblib uvicorn fraud_detection.api:app --port 8000
```

For GPU training in Google Colab, open [`notebooks/train_ieee_fraud.ipynb`](notebooks/train_ieee_fraud.ipynb)
(generated via `python scripts/build_ieee_notebook.py`).

| New Endpoint | Purpose |
| --- | --- |
| `GET /schema` | Loaded model dataset type (`ulb`/`ieee`), features, and thresholds |
| `GET /feature-importance` | Global mean \|TreeSHAP / linear contribution\| ranking |
| `POST /explain?top_k=5` | Per-transaction score, risk tier, and top risk drivers (up to 50 rows) |

## API and batch predictions

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | FraudLens dashboard |
| `GET` | `/health` | Service status and loaded model version |
| `GET` | `/metrics` | Evaluation report matching the loaded model |
| `GET` | `/examples` | Curated held-out examples |
| `POST` | `/predict` | Score 1–1,000 transactions |
| `GET` | `/docs` | Interactive OpenAPI documentation |

### Score a sample through the API

With the server running:

```bash
curl -s http://127.0.0.1:8000/examples | python3 -c "
import json,sys,urllib.request
ex=json.load(sys.stdin)['examples'][0]['transaction']
req=urllib.request.Request('http://127.0.0.1:8000/predict',
    data=json.dumps({'transactions':[ex]}).encode(),
    headers={'Content-Type':'application/json'})
print(urllib.request.urlopen(req).read().decode())
"
```

PowerShell alternative:

```powershell
$examples = Invoke-RestMethod "http://127.0.0.1:8000/examples"
$body = @{ transactions = @($examples.examples[0].transaction) } | ConvertTo-Json -Depth 6
Invoke-RestMethod "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

Requests use `{"transactions": [...]}`. Each transaction must contain the exact
feature schema above. Responses include model metadata, the decision threshold,
and each transaction's `fraud_score` and `is_fraud` decision.

### Score a full CSV

`predictions/scores.csv` is **generated locally** via the CLI and is **not** stored in Git
(see [`predictions/README.md`](predictions/README.md)).

```bash
.venv/bin/python -m fraud_detection.cli predict \
  --model artifacts/model.joblib \
  --data data/creditcard.csv \
  --output predictions/scores.csv \
  --chunk-size 10000
```

The CLI processes bounded-memory chunks, preserves row order, and publishes the
output only after all chunks succeed. Output columns are `row_number`,
`fraud_score`, and `is_fraud`.

## Project structure

```text
├── src/fraud_detection/
│   ├── api.py                    # FastAPI routes and request validation
│   ├── dashboard.html            # Interactive dashboard
│   ├── data.py                   # Schema validation and dataset splitting
│   ├── fast_training.py          # Staged training, checkpoints, and export
│   ├── training.py               # Metrics and optional grid-search benchmark
│   ├── prediction.py             # Artifact loading and batch scoring
│   └── cli.py                    # Download, train, and predict commands
├── notebooks/
│   └── train_fraud_detection.ipynb
├── scripts/                      # Notebook generation and load testing
├── tests/                        # Pipeline, notebook, and API tests
├── docs/                         # Benchmark methodology
├── predictions/                  # Local CLI scores (gitignored CSVs)
├── data/                         # Local dataset (generated/downloaded)
├── artifacts/                    # Local models and reports (generated)
├── run.sh / run.ps1              # Linux/macOS and Windows launchers
├── Makefile                      # install / lint / test / run helpers
├── .github/workflows/ci.yml      # Lint + pytest on push/PR
├── LICENSE                       # MIT
├── pyproject.toml                # Dependencies and project configuration
└── Dockerfile                    # Container build definition
```

### Training outputs

| Output | Contents |
| --- | --- |
| `model.joblib` | Selected pipeline, feature order, threshold, and version |
| `report.json` | Dataset hash, splits, configuration, metrics, and environment |
| `comparison.csv`, `*_metrics.csv` | Model comparison and validation/test results |
| `precision_recall.png`, `confusion_*.png` | Evaluation plots |
| `run_config.json`, `checkpoints/` | Resume configuration and completed model fits |
| `requirements-model.txt` | Recorded core model-library versions |
| `demo_samples.json` | Curated labeled examples for the dashboard |
| `resume_bullets.md` | Measured project-summary statements |

## Testing and development

```bash
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src scripts tests
```

Or: `make install && make test && make lint`.

CI runs the same lint and pytest steps on Python 3.11 without downloading the
dataset or requiring a GPU.

**Latest verified suite: 44 tests passed.** Coverage includes training and
resumption, split separation, device selection, standalone notebook execution,
export parity, API inference, and CSV prediction. Full-dataset CPU training has
also completed successfully.

After changing the embedded training modules, regenerate the notebook:

```bash
.venv/bin/python scripts/build_notebook.py
```

## Troubleshooting

| Problem | Solution |
| --- | --- |
| **“XGBoost fell back to CPU”** | In the updated notebook, set `DEVICE = "auto"`. In an older open notebook, use `DEVICE = "cpu"`, rerun configuration, then rerun preparation. |
| **The notebook still runs old code** | Reopen the updated notebook and rerun **Load the project training code**. Local Python edits do not update the source embedded in an existing notebook session. |
| **“Cannot resume … changed”** | Choose a new `RUN_NAME` or output directory; the existing checkpoint configuration differs. |
| **“Output directory must be empty”** | Use a new output directory, or `--resume` for an unchanged interrupted run. |
| **Dataset download requires authentication** | Run `kagglehub.login()` interactively or place `creditcard.csv` in `data/`. |
| **Model file is missing** | Train a model or pass an existing artifact (`MODEL_PATH=... ./run.sh` or `.\run.ps1 -ModelPath ...`). |
| **Port 8000 is in use** | `PORT=8001 ./run.sh` or `.\run.ps1 -Port 8001`, then open `http://127.0.0.1:8001`. |
| **Prediction input is rejected** | Include exactly `Time`, `V1`–`V28`, and `Amount` as finite numbers; omit `Class` from API requests. |

---

Built with **Python · scikit-learn · XGBoost · LightGBM · FastAPI · pandas · NumPy · Matplotlib**.

**Author:** [Sanjeev Kumar](https://github.com/Sanjeev2004) · License: [MIT](LICENSE)

## Local fraud operations lab

Use synthetic data only. Start with a trained artifact as described above.
In PowerShell, run the following from the repository root.

~~~powershell
$env:FRAUD_REVIEW_KEY = (.venv/Scripts/python.exe -c "import secrets; print(secrets.token_urlsafe(32))")
$env:FRAUD_REVIEW_KEY
.venv/Scripts/python.exe -m uvicorn fraud_detection.api:app --host 127.0.0.1
~~~

Open http://127.0.0.1:8000/docs and enter that temporary key in X-Review-Key
for each v1 operation. The key protects only these routes.

1. POST /v1/decisions with a new UUID in transaction_id and one feature
   object matching GET /schema in transaction. For ULB, use Time, Amount
   and V1 through V28. The threshold routes scores at or above it to
   review. A pass only means no alert. Neither action moves funds.
2. Retry with the same ID and features to retrieve the original model and
   policy decision. Changed features return 409. Keep numeric representations
   consistent because 1 and 1.0 produce different request fingerprints.
3. GET /v1/reviews lists open alerts by descending score, oldest first on ties.
4. POST /v1/reviews/{transaction_id} with {"outcome":"legitimate"},
   {"outcome":"fraud"} or {"outcome":"inconclusive"}. A conflicting
   resolution returns 409. Reviewer opinions require independent validation
   before use as training labels.

SQLite stores IDs, fingerprints, decisions and resolutions in fraud-review.sqlite3.
Set FRAUD_REVIEW_DB to a private local path outside synced folders to avoid
OneDrive replication. Writes serialize during inference. This lab assumes
one operator and has no individual reviewer attribution or retention policy.

### Engineering roadmap

| Stage | Build | Verify |
| --- | --- | --- |
| Transaction ingestion | Tokenized account and merchant IDs, currency and integer minor units, event and arrival timestamps | Replay duplicates and late events without double counting |
| Fraud rules | Rolling account velocity and device changes alongside model scores | Replay events in time order without future data and record rule versions |
| Analyst operations | Case dashboard, assignments, role permissions, audit history and delayed chargeback reconciliation | Test competing reviewers, access boundaries and label maturity |
| Model governance | Time-based validation, calibration, review capacity and loss estimates | Compare challenger and incumbent on the same mature cohort before promotion |
| Reliability | PostgreSQL transactions, outbox, bounded retries, monitoring and rollback | Exercise outages and track p95 latency, errors, backlog age and drift |

The anonymized ULB rows lack account identifiers. Use a separate synthetic
event stream for velocity tests. Do not infer identities from PCA features.
