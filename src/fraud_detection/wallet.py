"""Single-use wallet session with externally managed lab services."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import joblib
import psycopg
from fastapi import HTTPException
from psycopg.conninfo import make_conninfo
from redis import Redis

from fraud_detection.decision import Config
from fraud_detection.ledger import account, migrate, post
from fraud_detection.payments import Worker, create_app
from fraud_detection.security import ROLES


def session(dsn, host, redis, folder, policy, passwords):
    bundle = joblib.load(folder / "challenger.joblib")
    bundle["digest"] = hashlib.sha256((folder / "challenger.joblib").read_bytes()).hexdigest()
    candidate = json.loads(Path(__file__).with_name("candidate.json").read_bytes())
    if candidate["sha256"] == bundle["digest"]:
        bundle["compact"] = candidate
    metrics = json.loads((folder / "results.json").read_bytes())["test"]
    cfg = Config.model_validate_json(policy.read_bytes())
    redis.ping()
    with psycopg.connect(dsn) as db:
        migrate(db)
        if db.execute("SELECT EXISTS (SELECT 1 FROM ledger.accounts)").fetchone()[0]:
            raise RuntimeError("Wallet session already initialized. Start a fresh lab.")
        source = account(db, "clearing", kind="clearing")
        customer = account(db, "C1")
        for ref in ["C2", "M1", "M2", "M3", "M4"]:
            account(db, ref)
        db.execute("""INSERT INTO ledger.customers(account_id,kyc)
            SELECT id,'VERIFIED' FROM ledger.accounts WHERE reference IN ('C1','C2')""")
        post(db, uuid4(), source, customer, 200000)
    worker = Worker(dsn, host, redis, bundle, cfg)
    app = create_app(worker, passwords, metrics)

    @app.get("/ready", include_in_schema=False)
    def ready():
        if worker.error or worker.recovering or not worker.thread.is_alive():
            raise HTTPException(503, "Worker unavailable")
        try:
            redis.ping()
            with psycopg.connect(dsn, connect_timeout=2) as db:
                db.execute("SELECT 1")
        except Exception as exc:
            raise HTTPException(503, "Dependency unavailable") from exc
        return {"ready": True}

    return app, worker


def factory():
    def secret(name):
        return (Path("/run/secrets") / name).read_text().strip()

    return session(
        make_conninfo(
            host="postgres", dbname="wallet", user="postgres", password=secret("postgres")
        ),
        "kafka:9092",
        Redis(host="redis", socket_timeout=3, socket_connect_timeout=2),
        Path("/models"),
        Path("/app/config/decision_policy.json"),
        {role: secret(role) for role in ROLES},
    )[0]
