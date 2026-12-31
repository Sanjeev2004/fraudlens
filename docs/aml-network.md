# IBM AML network experiment

Use Python 3.11 with the graph extra and the existing silver IBM HI-Small Parquet file. Run these commands in order from the project root using the same DuckDB version throughout. Internal vertex keys use DuckDB hashes of bank and account pairs.

```powershell
python -m scripts.aml_network
python -m scripts.aml_gnn
python -m scripts.aml_explorer
python -m pytest tests/test_aml_network.py -q
```

Open `artifacts/aml_network/explorer.html` locally. It is a standalone report. Select a transfer and toggle neighbours to inspect the evidence. Links represent ordered account pairs. The displayed amount refers to the earliest payment on that link. No real account identifiers are displayed.

## Method

The historical graph uses only training events before 4 September 2022. Self transfers contribute to activity counts but are excluded from links. Louvain runs on an unweighted undirected projection. The directed graph retains separate incoming and outgoing neighbours. Singleton groups are omitted from the multi-account count.

The cycle screen looks for three distinct accounts where the first observed payment on each directed pair forms a strictly ordered loop within 24 hours. It misses loops that require a later payment on a repeated link, simultaneous events and longer chains. The explorer checks simulation labels after detection. These labels do not enter the graph. This screen is independent of the neural classifier.

The one-layer GraphSAGE encoder combines five log-scaled node features with their incoming and outgoing neighbour means. A shared learned projection produces 12 features per endpoint. An edge classifier combines the endpoint vectors with transaction details and common community membership. Unseen endpoints get a zero vector and a missing-node indicator. The local comparison zeros neighbour means and common community membership but retains each account's own historical statistics. The comparison measures the combined change.

Training uses all 1,735 positives after the graph cutoff within the train split and 80,000 sampled negatives. Scores are rankings, not calibrated probabilities. Each model uses the 99.8th percentile of its own validation scores as its alert threshold. Evaluation covers the full later test split. This split was also used in earlier project experiments and is not a fresh independent validation cohort.

## Interpretation

The graph model improved average precision from 0.0975 to 0.2145 over the local comparison. Of 2,111 alerts, 500 were true positives and 1,611 false positives. The earlier LightGBM challenger scored 0.6438 AP on this split using a different feature pipeline and training window. Keep the neural model offline. The single snapshot cycle does not have a positive laundering label on any of its three transfers.

The report takes the LightGBM metrics from the packaged historical benchmark. Regenerate all stages after a source or feature change. Model weights, feature snapshot and test metrics are stored under `artifacts/aml_network`. No wallet service is required.
