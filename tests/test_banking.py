from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("pgserver")
pytest.importorskip("jwt")
pytest.importorskip("argon2")
pytest.importorskip("confluent_kafka")
from fraud_detection.banking import install_banking
from fraud_detection.ledger import account, migrate, reconcile
from fraud_detection.payments import Request, reserve, settle
from fraud_detection.security import ROLES, install
from scripts.local_pg import cluster


def test_controls():
    with cluster() as dsn, psycopg.connect(dsn, autocommit=True) as db:
        migrate(db)
        account(db, "clearing", kind="clearing")
        account(db, "M1")
        app = FastAPI()
        passwords = {role: str(uuid4()) for role in ROLES}
        router = APIRouter(dependencies=[Depends(install(app, passwords))])
        install_banking(router, dsn)
        app.include_router(router)
        c = TestClient(app)
        path = "/customers/C3"
        assert c.post(path).status_code == 401
        for role in ("auditor", "admin"):
            token = c.post(
                "/auth/login", json={"username": role, "password": passwords[role]}
            ).json()["access_token"]
            c.headers["Authorization"] = "Bearer " + token
            assert c.post(path).status_code == (403 if role == "auditor" else 201)

        def move(kind, amount, key=None, **extras):
            return c.post(
                path + "/movements",
                headers={"Idempotency-Key": str(key or uuid4())},
                json={"kind": kind, "amount_minor": amount, **extras},
            )

        assert move("deposit", 1000).status_code == 409
        assert c.patch(path, json={"kyc": "VERIFIED", "daily_limit": 100}).is_success
        key = uuid4()
        first = move("deposit", 1000, key)
        assert first.is_success and first.json() == move("deposit", 1000, key).json()
        assert move("deposit", 999, key).status_code == 409
        assert c.post("/customers/C4").is_success
        assert c.patch("/customers/C4", json={"kyc": "VERIFIED"}).is_success
        assert move("transfer", 40, recipient="C4").is_success
        with ThreadPoolExecutor(2) as pool:
            assert sorted(pool.map(lambda _: move("withdrawal", 50).status_code, range(2))) == [
                200,
                409,
            ]
        payment = Request(customer="C3", merchant="M1", amount_minor=11, step=1, category="demo")
        pid = uuid4()
        reserve(db, pid, payment)
        assert settle(db, pid, {"action": "APPROVE"})["status"] == "DECLINE"
        assert c.patch(path, json={"frozen": True}).is_success
        assert move("withdrawal", 1).status_code == 409
        assert c.patch(path, json={"frozen": False}).is_success
        assert move("withdrawal", 10).is_success
        data = c.get(path + "/statement").json()
        assert data["spent_today"] == 100 and data["balance_minor"] == 900
        assert len(data["entries"]) == 4
        blocked_key = uuid4()
        blocked = move("transfer", 1, blocked_key, recipient="C4").json()
        assert blocked["status"] == "BLOCKED" and blocked["transfer_id"] is None
        assert blocked["assessment"]["points"]["rapid_debits"] == 70
        assert move("transfer", 1, blocked_key, recipient="C4").json() == blocked
        assert move("transfer", 2, blocked_key, recipient="C4").status_code == 409
        after = c.get(path + "/statement").json()
        assert after["entries"] == data["entries"]
        assert len(after["transfer_checks"]) == 2
        assert after["balance_minor"] == data["balance_minor"]
        assert c.get("/customers/C4/statement").json()["balance_minor"] == 40
        assert reconcile(db) == []
        step = c.post("/auth/login", json={"username": "C1", "password": passwords["C1"]}).json()
        token = c.post(
            "/auth/verify", json={"challenge": step["challenge"], "code": step["demo_code"]}
        ).json()["access_token"]
        c.headers["Authorization"] = "Bearer " + token
        assert c.get(path + "/statement").status_code == 403
        assert c.patch(path, json={"frozen": True}).status_code == 403
        assert move("transfer", 1, recipient="C4").status_code == 403
        path = "/customers/C1"
        assert move("deposit", 1000).status_code == 403
        assert move("withdrawal", 1).status_code == 403
        assert c.get("/auth/audit").status_code == 403
