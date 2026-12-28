# Historical decision replay

Run notebook 21 or use the following from the project root with the benchmark
and optimization extras installed. Use only trusted local model artifacts.
The replay needs all four challengers and their original input snapshots.

~~~powershell
.venv/Scripts/python.exe -m scripts.replay_decisions
~~~

Edit config/decision_policy.json to change illustrative minimums. All fields
within a rule must meet inclusive lower bounds. Values use the model inputs
in dataset units, including floating-point amounts. These are simulation
thresholds, unsuitable for enforcing monetary limits. Missing relative spend
does not trigger a rule. Other missing rule inputs fail the run.

A model score meeting its own threshold starts at REVIEW. Stronger actions win
in the order DECLINE, REVIEW, VERIFY, APPROVE. Declines require a model alert
plus a score condition and a feature condition. AML only monitors or reviews.
Shadow matches are logged without affecting the action. Version 2 moved the
PaySim amount limit and both AML fan rules to shadow after seeing version 1
workloads. Both use the same historical test data. No prospective performance
claim is supported. The activity codes do not trigger any external action.

Each timestamped folder under artifacts/decision_replays contains the policy,
a Parquet file per dataset, and summary.json on successful completion.
The audit key is run, dataset and row_in_run. It is not a stable business
transaction ID across replays. The summary records model hashes and cutoffs.
The feature inputs in the log let you reproduce routing from stored scores.
These are local, mutable files with no access controls or tamper protection.
Actual labels are used in aggregate evaluation only. Positive means the source
fraud label or, for IBM, the laundering label. Extra interventions are actions
beyond the model's own alerts. A verification request is not a confirmed catch.
The live API and its local review database are separate.
