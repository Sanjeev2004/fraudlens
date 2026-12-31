"""Disposable two-service payment load and replay exercise."""

import json
import secrets
import socket
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from math import ceil
from unittest.mock import patch
from uuid import uuid4

import httpx
import psycopg
import uvicorn

from fraud_detection import payments
from fraud_detection.gateway import create_gateway
from fraud_detection.ledger import reconcile
from fraud_detection.security import ROLES
from fraud_detection.wallet import session
from scripts.payment_lab import OUT, ROOT, broker, cluster, server
from scripts.preprocess import require


@contextmanager
def serve(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        service = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=service.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(900):
                if service.started:
                    break
                if not thread.is_alive():
                    raise RuntimeError("Service exited")
                time.sleep(0.1)
            else:
                raise TimeoutError("Startup")
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            service.should_exit = True
            thread.join(65)
            require(not thread.is_alive(), "Shutdown timeout")


def stats(values):
    return {
        f"p{p}_ms": round(sorted(values)[ceil(len(values) * p / 100) - 1] * 1000, 2)
        for p in (50, 95, 99)
    }


def exercise(client, worker, db):
    payload = {
        "customer": "C1",
        "merchant": "M1",
        "amount_minor": 455,
        "category": "es_transportation",
        "step": 1,
    }

    def submit(key):
        start = time.perf_counter()
        response = client.post("/payments", json=payload, headers={"Idempotency-Key": key})
        require(
            response.status_code == 202 and "x-request-id" in response.headers, "Submission failed"
        )
        return time.perf_counter() - start

    def wait_for(condition):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if worker.error:
                raise worker.error
            if condition():
                return
            time.sleep(0.1)
        raise TimeoutError("Payment processing")

    original = payments.settle
    key = str(uuid4())

    def interrupt(*args):
        result = original(*args)
        require(result["status"] == "POSTED", "Expected first payment to post")
        raise psycopg.OperationalError("Simulated disconnect after settlement")

    start = time.perf_counter()
    with patch.object(payments, "settle", interrupt):
        submit(key)
        wait_for(lambda: worker.restarts == 1)
    # Output is published only after settlement returns, so a Kafka output proves replay.
    consumer = payments.Consumer(
        {
            **worker.options,
            "group.id": "verify-" + uuid4().hex,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    try:
        consumer.subscribe([payments.OUTPUT])

        def observed():
            msg = consumer.poll(0.25)
            if msg is None:
                return False
            require(not msg.error(), "Kafka output failure")
            return json.loads(msg.value())["id"] == key

        wait_for(observed)
    finally:
        consumer.close()
    recovery = time.perf_counter() - start
    submit(key)
    require(
        db.execute("SELECT count(*) FROM ledger.transfers WHERE request_id=%s", (key,)).fetchone()[
            0
        ]
        == 1,
        "Duplicate debit",
    )
    keys = [str(uuid4()) for _ in range(24)]
    start = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        latency = list(pool.map(submit, keys + keys))
    accepted = time.perf_counter() - start
    wait_for(
        lambda: (
            db.execute(
                "SELECT count(*) FROM ledger.payment_requests WHERE status!='PENDING'"
            ).fetchone()[0]
            == 25
        )
    )
    elapsed = time.perf_counter() - start

    def read(key):
        t = time.perf_counter()
        r = client.get("/payments/" + key)
        r.raise_for_status()
        require(r.json()["id"] == key, "Wrong status")
        return time.perf_counter() - t, r.headers["x-wallet-cache"]

    cold = [read(k) for k in keys]
    warm = [read(k) for k in keys]
    require(all(v == "hit" for _, v in warm), "Missing cache hit")
    statuses = Counter(r[0] for r in db.execute("SELECT status FROM ledger.payment_requests"))
    require(sum(statuses.values()) == 25 and not reconcile(db), "Ledger mismatch")
    require(
        db.execute(
            "SELECT count(*) FROM ledger.transfers t JOIN ledger.payment_requests p ON p.id=t.request_id"
        ).fetchone()[0]
        == statuses["POSTED"],
        "Posting mismatch",
    )
    return {
        "unique_load_payments": 24,
        "post_attempts": 48,
        "concurrency": 8,
        "submission": stats(latency),
        "attempts_per_second": round(48 / accepted, 2),
        "settled_per_second": round(24 / elapsed, 2),
        "cold_status": stats([v for v, _ in cold]),
        "cached_status": stats([v for v, _ in warm]),
        "replay_observed_seconds": round(recovery, 2),
        "restarts": worker.restarts,
        "statuses_including_replay": dict(statuses),
        "reconciliation_errors": 0,
    }


def main():
    passwords = {role: secrets.token_urlsafe(20) for role in ROLES}
    with cluster() as dsn, broker() as host, server() as redis:
        app, worker = session(
            dsn, host, redis, OUT, ROOT / "config/decision_policy.json", passwords
        )
        with (
            serve(app) as upstream,
            serve(create_gateway(upstream)) as gateway,
            httpx.Client(base_url=gateway, trust_env=False, timeout=25) as client,
            psycopg.connect(dsn, autocommit=True) as db,
        ):
            require(client.get("/ready").is_success, "Not ready")
            require(client.post("/payments", content=b"x" * 65537).status_code == 413, "Body limit")
            auth = client.post(
                "/auth/login", json={"username": "admin", "password": passwords["admin"]}
            )
            client.headers["Authorization"] = "Bearer " + auth.json()["access_token"]
            report = exercise(client, worker, db)
    path = ROOT / "artifacts/payments/load.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
