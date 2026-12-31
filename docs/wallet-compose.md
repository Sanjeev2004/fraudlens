# Local wallet deployment

Use Docker Compose v2 with Linux containers and Python 3.11. Run from the repository root. The original scoring image still defaults to port 8000. This separate wallet lab uses host port 8010.

Supply the trusted BankSim challenger files `challenger.joblib` and `results.json` under `artifacts/banksim_challenger`. Loading an untrusted joblib file can execute code. Both files mount read-only.

```powershell
python scripts/wallet_secrets.py
docker compose -f compose.wallet.yml config --quiet
docker compose -f compose.wallet.yml up --build --wait --wait-timeout 300
Invoke-RestMethod http://127.0.0.1:8010/ready
```

Open http://127.0.0.1:8010/ and sign in with the role name and its corresponding local password in `artifacts/wallet-secrets`. Keep these files private. Generation preserves existing values. The readiness endpoint checks the worker thread, Redis and PostgreSQL. Kafka is checked during startup.

Inspect startup failures with `docker compose -f compose.wallet.yml logs --tail 60`. On Linux the container user 10001 needs read access to the mounted credentials and model files.

## Session lifecycle

Run `docker compose -f compose.wallet.yml down` to discard the simulated session. Start the full stack again for a fresh ledger. Avoid restarting individual services. PostgreSQL uses temporary memory storage, Kafka runs a single broker, and one API process owns the ordered consumer and authentication sessions. Partial restarts can leave the services out of sync.

Use only on a trusted local machine. Internal broker and cache traffic is plaintext. Only the gateway port is published on loopback. The database role has migration privileges. This setup has no production persistence, failover or external deployment step.

## Request path and failure handling

The gateway forwards HTTP requests to the wallet service over a bounded HTTPX connection pool. It limits request bodies to 64 KiB, generates a response request ID and does not retry writes. The wallet authenticates requests and owns the ledger transaction. A timeout may occur after acceptance. Retry with the same idempotency key and unchanged payload. The gateway does not forward client IPs, so the lab login quota is shared.

Payment submissions, status lookups and wallet balances share a PostgreSQL pool of 2 to 6 connections. Up to 24 callers can wait for a connection. Pool saturation returns 503. Other routes still use dedicated connections. Redis stores terminal payment responses for 60 seconds after an authenticated lookup. Balances and pending states bypass the response cache. Redis also holds the separate feature history, so losing Redis state requires starting a fresh lab.

The ordered worker can reopen its Kafka and database clients three times per session, waiting 0.5, 1 and 2 seconds. A settled request replay reads the original decision. Kafka delivery remains at least once. Downstream consumers must deduplicate by payment ID. The process does not recover a lost database, restore expired feature state or coordinate multiple wallet replicas.

## Local benchmark

Run `python -m scripts.load_wallet` with the wallet and local lab dependencies installed. The harness starts gateway and wallet HTTP servers on different loopback ports in one process with real temporary PostgreSQL, Kafka and Redis services. It injects an exception after settlement and waits for the replayed Kafka output. The reported replay time includes initial submission and observer startup.

Eight concurrent clients submit 24 unique payments twice. Submission latency covers the HTTP acknowledgment. Settlement throughput covers the time from the first load submission to all final decisions. Sequential cold and warm reads use the same IDs. The lab checks ledger reconciliation and writes `artifacts/payments/load.json`. Compare repeated runs on the same machine before drawing capacity conclusions. The separate `scripts.payment_lab --serve` command continues to serve the wallet directly.

CI validates Compose, builds both images and checks the wallet import. The full five-payment exercise runs locally with `python -m scripts.payment_lab --metrics` using the existing lab dependencies and artifacts.
