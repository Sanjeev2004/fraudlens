# FraudLens operations lab

Run `python -m scripts.payment_lab --serve` from the project root in the existing payment lab environment. The wallet and security extras include PyOTP. Use the temporary credentials in the terminal and synthetic lab data only. Closing the lab discards sessions, authenticator keys, approvals and receipts.

## Phase 22 - Model governance

Open http://127.0.0.1:8010/ and expand Model governance. The default full model is the saved BankSim LightGBM booster. Compact uses its first 50 trees with a separate logistic calibrator and decision threshold fitted on validation steps after 143. Rebuild its manifest with `python -m scripts.prepare_releases` after retraining. The manifest must match the local booster bundle digest.

An analyst proposes compact with a reason. An admin signs in separately and approves or rejects that revision. After approval the admin can restore full. The database records the role, action, reason and timestamp. Each new payment pins the active version at submission, including when the worker processes it later. Previously settled decisions stay unchanged. Both versions are scored when the manifest matches.

| BankSim test | Full | Compact |
| --- | ---: | ---: |
| Precision | 86.91% | 90.07% |
| Recall | 87.81% | 85.00% |
| True positives | 843 | 816 |
| False positives | 127 | 90 |

The rolling model-alert fraction uses up to 100 decisions for the active version. A warning appears after at least 30 decisions when the absolute gap from the historical test alert fraction exceeds ten percentage points. Synthetic activity may differ from the benchmark. This signal cannot measure live accuracy.

## Phase 23 - Investigations

Open a payment ID. The dashboard refreshes every four seconds. It shows policy reasons, related transactions sharing the customer or merchant, the shadow score, and the five largest absolute TreeSHAP contributions. Contributions sum with the base value to the raw margin before calibration. They do not explain separate ledger restrictions. The full vector is in the decision JSON. Analysts and admins can append notes and record review outcomes. Auditors have read-only access. Notes and model events are append-only within this session.

## Phase 24 - Authenticator enrollment

At http://127.0.0.1:8010/bank sign in as C1. Set a transaction PIN, then enter it under Authenticator app. Add the displayed secret manually in an authenticator using six digits and a 30-second period. Confirm within three minutes. This invalidates outstanding demo challenges and other sessions. Wait for a new code before the next login. Each time step is accepted only once. Enrollment is optional and limited to customers. Unenrolled accounts still use the simulated inbox. Staff use existing temporary passwords. Never reuse a real PIN or keep the disposable lab key after shutdown.

## Phase 25 - Simulated UPI

Save C2 as a beneficiary with the PIN. Select UPI simulation, enter c2@lab and an amount in INR. Check the recipient and amount in the confirmation dialog before entering the PIN. Both parties can see successful receipts. Blocked attempts are visible to the payer. The simulated address maps directly to a lab customer. No external bank, NPCI connection, collect request or real money is involved.

The API accepts POST /customers/C1/upi with a customer bearer token, Idempotency-Key UUID, X-Transaction-Pin and JSON such as `{"vpa":"c2@lab","amount_minor":125}`. Check the response status field for POSTED or BLOCKED. Retry an uncertain payment with the same key and unchanged details. Customer ownership, beneficiary, KYC, freeze, daily limit and transfer risk checks still apply.

Run `python -m scripts.check_bank_ui` for the local Chrome exercise. Run `python -m pytest tests/test_operations.py` for authenticator and payment checks.
