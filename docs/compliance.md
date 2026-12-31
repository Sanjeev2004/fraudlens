# AML case review exercise

Start the disposable wallet lab from the project root with `python -m scripts.payment_lab --serve`. Use synthetic accounts and temporary passwords only.

1. Sign in as admin at http://127.0.0.1:8010/bank. Choose C1 and make three simulated deposits of INR 400 each.
2. Sign out. Open http://127.0.0.1:8010/compliance as analyst. Select the split cash case and inspect the amount in paise, direction and ledger transfer IDs.
3. Enter a rationale and choose Clear case or Escalate. Decisions are final. Admin and analyst can review. Auditor has read-only access including report download. Customers have no compliance access.
4. For an escalated case, download the simulated Suspicious Transaction Report as JSON. It includes a false filed flag, the evidence snapshot, reviewer, rationale and timestamps. No report is submitted to any authority. The download remains on your device after the lab stops.

## How the lab generates cases

A PostgreSQL trigger checks posted cash activity for each customer separately by direction. Three or more individual cash movements below INR 1,000 with a combined value of at least INR 1,000 in 24 hours trigger a split cash case. These illustrative values are specific to the simulation. Reversed movements are excluded from subsequent calculations. Each new qualifying event has its own case and evidence snapshot. A retry of the same event does not create another case.

The network trigger copies the wallet risk decision for rapid pass-through or three-account cycle signals. A blocked attempt is evidence of an attempt only. Opening or clearing a case never posts, reverses or releases money.

Review priority is HIGH for an escalation or at least two open cases. One open case, incomplete KYC or a freeze otherwise gives REVIEW. Other accounts show STANDARD. These are triage labels. They are not a finding of wrongdoing.

## Benchmark provenance

The packaged `src/fraud_detection/aml_benchmark.json` is a snapshot of the test section of `artifacts/ibm_aml_challenger/results.json`. Refresh the snapshot when the model changes. The IBM AML benchmark uses its own transaction schema. Wallet monitoring is rule-based and its precision and recall have not been measured. The dashboard displays historical model results separately.

Run `python -m scripts.check_bank_ui` for the end-to-end Chrome exercise. The dashboard loads all customers and cases for this short-lived lab and refreshes on demand. The database resets with the lab.
