"""Run the isolated wallet lab. Use --serve to open a local API."""

import json
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import joblib
import psycopg
import uvicorn
from confluent_kafka import Consumer, TopicPartition
from fastapi.testclient import TestClient

from fraud_detection.decision import Config
from fraud_detection.ledger import account, migrate, post, reconcile
from fraud_detection.payments import OUTPUT, Worker, create_app
from scripts.banksim_challenger import OUT, ROOT
from scripts.local_kafka import broker
from scripts.local_pg import cluster
from scripts.local_redis import server
from scripts.preprocess import require


def verify(app, worker, token, db):
    with TestClient(app) as client:
        require(client.get("/wallets/C1").status_code == 401, "Missing authentication")
        client.headers["X-Demo-Key"] = token

        def submit(key, body):
            return client.post("/payments", headers={"Idempotency-Key": key}, json=body)

        def wait(key):
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if worker.error:
                    raise worker.error
                result = client.get("/payments/" + key).json()
                if result["status"] != "PENDING":
                    return result
                time.sleep(0.15)
            raise TimeoutError("Payment timeout")

        body = {
            "customer": "C1",
            "merchant": "M1",
            "amount_minor": 455,
            "category": "es_transportation",
            "step": 1,
        }
        require(submit(str(uuid4()), body | {"amount_minor": 0}).status_code == 422, "Bad amount")
        key = str(uuid4())
        with ThreadPoolExecutor(max_workers=4) as pool:
            attempts = list(pool.map(lambda _: submit(key, body), range(4)))
        require(all(r.status_code == 202 for r in attempts), "Concurrent retries")
        first = wait(key)
        require(first["status"] == "POSTED", "Expected approved funding test")
        require(submit(key, body).json() == first, "Changed retry response")
        require(submit(key, body | {"amount_minor": 500}).status_code == 409, "Conflicting retry")
        require(submit(str(uuid4()), body | {"step": 0}).status_code == 409, "Late payment")
        results = [first]
        for i, (customer, merchant, amount, category) in enumerate(
            [
                ("C2", "M1", 455, "es_transportation"),
                ("C1", "M2", 150000, "es_travel"),
                ("C1", "M3", 35000, "es_health"),
                ("C1", "M4", 55000, "es_sportsandtoys"),
            ],
            2,
        ):
            key = str(uuid4())
            req = {
                "customer": customer,
                "merchant": merchant,
                "amount_minor": amount,
                "category": category,
                "step": i,
            }
            require(submit(key, req).status_code == 202, "Submission failed")
            results.append(wait(key))
        print([row["status"] for row in results], flush=True)
        require(results[1]["status"] == "INSUFFICIENT_FUNDS", "Missing balance guard")
        require(
            any(r["status"] == "REVIEW" or r["status"] == "DECLINE" for r in results),
            "Missing risk hold",
        )
        require(
            all((r["status"] == "POSTED") == (r["transfer_id"] is not None) for r in results),
            "Unexpected posting",
        )
        require(not reconcile(db), "Ledger drift")
        count = db.execute("SELECT count(*) FROM ledger.transfers").fetchone()[0]
        require(count == 1 + sum(r["status"] == "POSTED" for r in results), "Duplicate transfer")
        reader = Consumer(
            {**worker.options, "group.id": "wallet-check", "enable.auto.commit": False}
        )
        try:
            reader.assign([TopicPartition(OUTPUT, 0, 0)])
            messages = reader.consume(len(results), timeout=10)
            require([json.loads(m.value()) for m in messages] == results, "Decision event mismatch")
            require(reader.poll(1) is None, "Unexpected duplicate decision")
        finally:
            reader.close()
        balances = {
            ref: client.get("/wallets/" + ref).json()["balance_minor"]
            for ref in ["C1", "C2", "M1", "M2", "M3", "M4"]
        }
        require(sum(balances.values()) == 200000, "Wallet total changed")
        require(client.get("/", headers={"X-Demo-Key": ""}).status_code == 200, "Missing UI")
        require(
            client.get("/analyst", headers={"X-Demo-Key": ""}).status_code == 401,
            "Exposed payments",
        )
        snapshot = client.get("/analyst").json()
        require(len(snapshot["payments"]) == 5 and snapshot["worker"], "Missing payment history")
        review = next(row for row in results if row["status"] == "REVIEW")
        endpoint = "/analyst/reviews/" + review["id"]
        for _ in range(2):
            require(
                client.post(endpoint, json={"outcome": "INCONCLUSIVE"}).status_code == 200,
                "Review failed",
            )
        require(
            client.post(endpoint, json={"outcome": "FRAUD"}).status_code == 409,
            "Review overwritten",
        )
        require(
            client.post("/analyst/reviews/" + first["id"], json={"outcome": "FRAUD"}).status_code
            == 404,
            "Posted payment accepted for review",
        )
        final = client.get("/analyst").json()
        require(
            final["wallets"] == snapshot["wallets"] and final["discrepancies"] == 0,
            "Review moved funds",
        )
        require(sum(bool(r["outcome"]) for r in final["payments"]) == 1, "Outcome missing")
        return {
            "payment_results": results,
            "balances_minor": balances,
            "reconciliation_errors": 0,
            "concurrent_submissions": len(attempts),
            "output_events": len(messages),
        }


def run(serve=False):
    bundle = joblib.load(OUT / "challenger.joblib")
    cfg = Config.model_validate_json((ROOT / "config/decision_policy.json").read_bytes())
    token = secrets.token_urlsafe(24)
    with cluster() as dsn, psycopg.connect(dsn, autocommit=True) as db:
        migrate(db)
        source = account(db, "clearing", kind="clearing")
        customer = account(db, "C1")
        for ref in ["C2", "M1", "M2", "M3", "M4"]:
            account(db, ref)
        post(db, uuid4(), source, customer, 200000)
        print("Synthetic wallets ready", flush=True)
        with broker() as host, server() as redis:
            worker = Worker(dsn, host, redis, bundle, cfg)
            metrics = json.loads((OUT / "results.json").read_text())["test"]
            app = create_app(worker, token, metrics)
            if serve:
                print("Temporary X-Demo-Key", token, flush=True)
                uvicorn.run(app, host="127.0.0.1", port=8010)
                return
            report = verify(app, worker, token, db)
    folder = ROOT / "artifacts/payments"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run("--serve" in sys.argv)
