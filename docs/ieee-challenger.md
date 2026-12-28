# IEEE-CIS challenger

Run notebook 18 from the project root or notebooks directory using the local
environment with the benchmark and optimization extras. It reads only the
labelled silver transactions. The existing 10-feature XGBoost benchmark stays
in artifacts/ieee_cis_benchmark. This experiment writes to artifacts/ieee_cis_challenger.

## Evaluation protocol

- Train on the original chronological train split. The category dictionaries
  contain observed training values only. Unknown categories and missing values
  use native LightGBM missing handling.
- Use earlier validation timestamps for six Optuna trials ranked by average
  precision. Use later validation timestamps for sigmoid calibration and F1
  threshold selection. Validation metrics include these fitting rows.
- Report test metrics on the same historical holdout as notebook 15. Since its
  baseline results were already inspected, reserve a new future period before
  making deployment decisions.
- Removing identity fields and the overall missing count together measures
  their joint contribution at fixed hyperparameters. It does not isolate the
  causal effect of collecting identity data.
- SHAP values decompose the raw LightGBM margin before calibration. They do
  not represent percentage changes in fraud probability.

## Limits

TransactionDT represents relative time. The hour feature is a cycle position.
Anonymized fields require an availability review before online use. The model
bundle depends on the feature order and transformations in scripts/ieee_challenger.py.
It is an offline experiment with no automatic deployment.
