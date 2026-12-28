# BankSim payment API lab

Use synthetic data only. The CLI starts a fresh isolated PostgreSQL database,
a single-node Kafka broker, disposable Redis, one worker and a separate FastAPI
app. The existing prediction API and SQLite review queue remain independent.
The BankSim challenger, simulation policy, Kafka distribution and Redis executable
must exist locally. See kafka-lab.md and redis-features.md for the runtime paths.

~~~powershell
uv pip install --python .venv/Scripts/python.exe -e ".[ledger-test,streaming,benchmark,optimization]"
.venv/Scripts/python.exe -m scripts.payment_lab
.venv/Scripts/python.exe -m scripts.payment_lab --serve
~~~

The first run verifies five payments through FastAPI TestClient and writes
artifacts/payments/summary.json. The second command opens the interactive API
at http://127.0.0.1:8010/ and prints a fresh X-Demo-Key in that terminal.
Paste the key into the dashboard or use http://127.0.0.1:8010/docs for API access.
Use the key for each request. Stop with Ctrl+C. Wallets and events reset on exit.

| Request | Use |
| --- | --- |
| POST /payments | Send the demo key and a UUID Idempotency-Key. HTTP 202 returns the current state. |
| GET /payments/{payment_id} | Poll using the same UUID for the result and transfer ID. |
| GET /wallets/{reference} | Inspect currency and balance_minor. |
| GET /analyst | Read the current session, balances, worker status, reconciliation and historical model metrics. |
| POST /analyst/reviews/{payment_id} | Record a single FRAUD, LEGITIMATE or INCONCLUSIVE outcome for a REVIEW payment. |

The dashboard starts empty. Use Simulate payment to send a request.
Try C1 to M2, travel, INR 1500 to explore the review queue. Click a payment
ID to inspect the score and policy reasons. Closing a review never posts a
transfer. The original status stays REVIEW and the case moves to Resolved.
The dashboard polls every four seconds and loads the complete session.
Health indicators cover the worker thread, data access and ledger drift.
They do not probe individual broker connections. Lock reloads the page.

C1 starts with 200000 paise. C2 and M1 through M4 start at zero.
The lab maps each BankSim unit to one simulated INR without exchange-rate conversion.
The step is a caller-supplied, nondecreasing simulation clock. Use a category
from the training vocabulary. For example, send this JSON with a new UUID.

~~~json
{"customer":"C1","merchant":"M1","category":"es_transportation","amount_minor":455,"step":1}
~~~

## Processing and delivery

The database reserves the UUID and stores an outbox row in one transaction.
An identical retry retrieves its status. A changed payload or earlier step
returns 409. The publisher relays the UUID to wallet.requests. The ordered
consumer retrieves the stored payload, advances the history of payment attempts,
and scores the 21 online inputs. Only APPROVE can post. Insufficient funds
roll back the attempted transfer in a savepoint. The final status and any
transfer commit together. VERIFY, REVIEW and DECLINE move no funds.
The worker publishes wallet.decisions before acknowledging the input offset.

The PostgreSQL row lock and unique transfer UUID guard against double posting.
Kafka delivery is at least once. Deduplicate output by payment ID. No distributed
transaction covers Redis, PostgreSQL and Kafka. A worker error stops processing
and subsequent submissions return 503. Redis state expires after one hour.
Restart the lab for a fresh session. No durable recovery, separate user roles
or external settlement is provided.
