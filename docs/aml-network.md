# IBM AML network experiment

Use the local project environment with the benchmark and optimization extras.
Run notebook 19, then run the following from the repository root to check the
saved model and get threshold and review metrics.

~~~powershell
.venv/Scripts/python.exe -m scripts.verify_aml
~~~

The notebook reuses artifacts/ibm_aml_challenger/graph.parquet. After changing
silver inputs or window logic, call scripts.aml_graph.build() before rerunning.
The model is separate from the earlier CatBoost benchmark.

## What the features mean

- An endpoint is a bank-account pair, internally hashed for joins. Hashes and
  raw identifiers are excluded from the model. Hash collisions are possible.
- Incoming fan-in counts distinct prior senders to the recipient. Outgoing
  fan-out counts distinct prior recipients of the sender. Both exclude self
  edges and use the preceding 24 hours. One-hour and 24-hour transaction
  counts include self transfers. All histories exclude equal timestamps.
- Reverse gap measures time since the last payment in the opposite direction.
  A reciprocal flag covers two-node cycles within 24 hours only. It does not
  establish that the same funds returned. No multi-hop inference is made.
- Counts span currencies. Spending histories are restricted to each sender's
  payment currency. Raw amounts have no common converted monetary unit.

## Model checks

The initial LightGBM configuration failed the positive calibration slope
check. The revised fit limits leaf updates, starts from zero margin, and
regularizes leaves. The early validation comparison uses identical settings
for the network model and a control retaining amount, currency, self-transfer
and sender spending features. The later validation period fits calibration
and an F1 cutoff. Whole-validation metrics are in-sample for these choices.
The test period was previously reviewed in notebook 16.

Review budgets apply to the whole historical test period with ties included.
Segment counts overlap. Model scores rank simulated transactions and do not
justify real-world action against accounts.
