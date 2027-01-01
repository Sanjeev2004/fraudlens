# FraudLens

**How much fraud can a payment team catch without overwhelming its reviewers?**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
[![CI](https://github.com/Sanjeev2004/fraudlens/actions/workflows/ci.yml/badge.svg)](https://github.com/Sanjeev2004/fraudlens/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

FraudLens is a local simulator for fraud detection, anti-money laundering (AML) investigations and payment processing. It lets you score transactions, replay policy changes and trace a payment from submission to settlement.

[Quick start](#quick-start) · [Architecture](#architecture) · [Model results](#model-results) · [Policy trade-offs](#policy-trade-offs) · [Engineering benchmarks](#engineering-benchmarks) · [Developer guide](docs/scoring-guide.md)

![FraudLens dashboard showing precision, recall and the breakdown of detected and missed frauds](docs/assets/overview.png)

*The screenshots show the IEEE-CIS LightGBM demo. It caught 998 of 3,083 frauds and raised 285 false alerts. The benchmark below evaluates a separate IEEE-CIS challenger.*

## What the experiments showed

- **Fraud detection** — On BankSim, the model caught **843 of 960 frauds** while flagging **1.09%** of payments. Adding rules caught two more frauds and affected 37 more legitimate payments.
- **AML investigations** — In a controlled comparison, account network features helped identify **500 laundering transactions**, up from 270, while reducing false alerts by **18.4%**.
- **Payment reliability** — Eight workers submitted **24 unique payments twice**. The local wallet test finished with **zero reconciliation errors**.

## Quick start

Use Python 3.11+, Git and an internet connection for the first run. The default launcher starts the **credit card scoring dashboard** on the ULB dataset. It creates a virtual environment, installs dependencies and downloads training data if needed. Training runs on CPU unless a saved model already exists.

```bash
git clone https://github.com/Sanjeev2004/fraudlens.git
cd fraudlens
```

| Platform | Start from the repository root |
| --- | --- |
| Windows PowerShell | `.\run.ps1` |
| Linux or macOS | `bash run.sh` |

1. Open the [dashboard](http://127.0.0.1:8000) and check that the model is connected.
2. Open **Transaction scanner** and score a sample. Compare the score with the decision threshold.
3. Open **Model evaluation** to inspect missed frauds and false alerts. Try the [interactive API](http://127.0.0.1:8000/docs) to submit a batch.

Stop the server with **Ctrl+C**. See [manual setup](docs/scoring-guide.md#quick-start) if the download fails or [IEEE-CIS training](notebooks/train_ieee_fraud.ipynb) to explore the dataset pictured here.

<details>
<summary>View the model evaluation screen</summary>

![FraudLens model evaluation page for the IEEE-CIS demo](docs/assets/models.png)

</details>

The **banking workspace** runs separately. Follow the [wallet setup](docs/wallet-compose.md) or [local workspace guide](docs/release.md) for the payment, loan and analyst interfaces. Use synthetic data and keep temporary credentials private.

## Architecture

### Payment processing

![BankSim payment flow from FastAPI through PostgreSQL, Kafka, Redis and risk scoring to the settlement decision](docs/payment-flow.svg)

[Edit in Excalidraw](docs/payment-flow.excalidraw) · [Payment API and retry behavior](docs/payment-api.md)

FastAPI accepts a payment ID. PostgreSQL saves the request and its outbox entry in one transaction. A Kafka consumer uses Redis history to build 21 features, scores the payment and applies the decision policy. Only an approved payment with sufficient funds can post to the ledger.

| Design choice | Benefit | Trade-off |
| --- | --- | --- |
| Unique payment IDs and row locks | Retries can return the existing result without a second debit | Reusing an ID with a different payload triggers a conflict |
| Kafka delivery with retries | The worker can recover after a simulated disconnect | Consumers must deduplicate decisions by payment ID |
| Redis transaction history | Fast access to recent payment behavior | State expires after an hour in the payment lab |
| Chronological evaluation | Measures performance on later transactions | Fraud rates can change between training and testing |

[Payment API](docs/payment-api.md) · [PostgreSQL ledger](docs/postgres-ledger.md) · [Kafka replay](docs/kafka-lab.md) · [Online features](docs/redis-features.md)

### Model training

The original ULB classifier uses a stratified split. The four benchmark datasets use chronological splits and separate models. The platform keeps the datasets independent because their labels and transaction histories represent different tasks.

![ULB classifier training from CSV validation through model selection, evaluation and export to FastAPI and the batch CLI](docs/training-flow.svg)

[Edit in Excalidraw](docs/training-flow.excalidraw) · [Training commands](docs/scoring-guide.md#train-your-own-model)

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

## Testing and development

Run the focused policy, streaming and benchmark tests in a Python 3.11 virtual environment from the repository root.

```bash
python -m pip install -e ".[dev,wallet,benchmark,optimization,ledger-test,streaming]"
python -m pytest -q tests/test_phase31.py tests/test_decision.py tests/test_streaming.py
```

Run `python -m pytest -q` for the full suite and `ruff check src scripts tests` for linting. The [CI workflow](.github/workflows/ci.yml) also checks container builds.

| Directory | Contents |
| --- | --- |
| [src/fraud_detection](src/fraud_detection/) | Scoring API, dashboards, decision engine and ledger |
| [scripts](scripts/) | Preprocessing, training, replay and benchmark commands |
| [notebooks](notebooks/) | Dataset audits, feature exploration and experiments |
| [config](config/) | Decision rules and simulated intervention costs |
| [tests](tests/) | Model, payment, security and recovery checks |
| [docs](docs/) | [Setup and API examples](docs/scoring-guide.md), [AML analysis](docs/aml-network.md) and [operations](docs/operations.md) |

## Limits and next steps

FraudLens uses historical and synthetic data. It moves no real money, verifies no customer identities and files no regulatory reports. The payment lab uses disposable services, and its local throughput measurements cannot establish production capacity.

The next useful experiments are a repeated concurrency sweep and a fresh chronological evaluation of candidate thresholds under a fixed review budget.

[MIT license](LICENSE) · [Sanjeev Kumar](https://github.com/Sanjeev2004)
