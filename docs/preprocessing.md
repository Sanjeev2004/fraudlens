# Preprocessing and validation

The extracted folders under data are the raw layer. Keep each source separate.
Run from the repository root using the project environment.

~~~powershell
uv pip install --python .venv/Scripts/python.exe -e ".[preprocessing]"
.venv/Scripts/python.exe scripts/execute_notebooks.py notebooks/05_paysim_preprocessing.ipynb notebooks/06_banksim_preprocessing.ipynb notebooks/07_ieee_cis_preprocessing.ipynb notebooks/08_ibm_aml_preprocessing.ipynb
.venv/Scripts/python.exe scripts/verify_preprocessing.py
~~~

Each notebook replaces its own generated files under data/silver after checks pass.
DuckDB uses one thread, disk-backed staging and an 850 MB engine memory target.
Total process memory can be higher. For interactive runs, use the project kernel
from the repository root or notebooks directory.

Each transactions.parquet retains the target for evaluation. Select rows using
split (train, validation, test). The first two cutoffs use the discrete 70th and
85th time percentiles. Equal times stay together. Files have no guaranteed row
order. Fit preprocessing only on train and build histories from strictly earlier
timestamps within the same dataset. Never use split or labels as predictors.
The audit.json snapshot records time ranges, counts and diagnostics. Repeated
row hashes are a screening measure. Identical observations may be distinct
payments and are retained.

| Folder | Interpretation |
| --- | --- |
| paysim | Use authorization.parquet for a baseline with step, type and amount. Balance differences above 0.01 are diagnostics assuming CASH_IN credits the origin and other types debit it. Destination comparisons exclude merchant and dual-zero balances. |
| banksim | The network is verified as a projection with multiplicity. Build edges from transactions within each time window. Omit constant ZIP fields from models. |
| ieee_cis | Left join on TransactionID. Nulls remain explicit. The separate unlabelled.parquet has no isFraud target. Test here means the chronological holdout from labelled data. |
| ibm_aml | Each endpoint is a bank and account pair. Preserve identifiers as text. Keep currencies separate and use laundering as the target. |
