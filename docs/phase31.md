# Phase 31 | Performance and decision costs

From the repository root, use the project environment with benchmark, optimization,
streaming and wallet dependencies. Use only locally trained, trusted joblib bundles.

Run `python -m scripts.phase31` to regenerate artifacts/phase31/report.md and report.json.
The command scores BankSim test rows again, verifies the confusion matrix and reuses
saved challenger results for the other datasets. It reads the local AML network comparison,
online BankSim replay, recovery check, streaming summary and both payment load reports.
Generated artifacts are local and excluded from Git.

To refresh the local service measurements, run these separately before reporting.

```powershell
python -m scripts.kafka_lab
python -m scripts.load_wallet
python -m scripts.phase31
```

These labs require the project's local service runtimes. They replace the streaming
summary and current wallet load report. Older streaming summaries lack batch timing
and must be refreshed. Preserve payments/load-before-pool.json as a historical baseline.
The saved Redis replay and restore results retain their original measurement dates.

## Interpretation

- Kafka throughput starts at the consumer loop and ends after the final commit.
  Batch time excludes receiving records and includes processing, publishing and retry.
- Wallet latency measures submission acknowledgement. Settlement is measured separately.
  Eight workers describe a tested workload. Finding maximum capacity requires a load sweep.
  Compare multiple runs on the same host before attributing differences to pooling.
- Edit config/phase31.json to vary prevention, processing and false alert costs in
  synthetic BankSim units. A flagged transaction may still succeed. The prevention
  fraction combines loss exposure and the effectiveness of intervention.
- The model and rules use the saved threshold. Half and higher cutoffs are exploratory
  model-only comparisons. Select any replacement threshold on validation data and evaluate
  on a fresh time window before changing the policy. This script leaves the policy unchanged.
- JSON includes confusion counts, calibration scores where available, raw engineering
  reports and input JSON hashes. AP means average precision. FPR divides false positives
  by all legitimate transactions. Alert rate divides all interventions by all transactions.
