import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient

pyotp = pytest.importorskip("pyotp")
psycopg = pytest.importorskip("psycopg")
pytest.importorskip("pgserver")
pytest.importorskip("jwt")
pytest.importorskip("argon2")
from fraud_detection import security
from fraud_detection.banking import install_banking
from fraud_detection.ledger import account, migrate, post, reconcile
from scripts.local_pg import cluster


def test_totp_and_upi(monkeypatch):
    with cluster() as dsn, psycopg.connect(dsn, autocommit=True) as db:
        migrate(db)
        clearing = account(db, "clearing", kind="clearing")
        c1 = account(db, "C1")
        c2 = account(db, "C2")
        for aid in (c1, c2):
            db.execute(
                "INSERT INTO ledger.customers(account_id,kyc) VALUES (%s,'VERIFIED')", (aid,)
            )
        post(db, uuid4(), clearing, c1, 10000)
        app = FastAPI()
        passwords = {user: str(uuid4()) for user in security.ROLES}
        auth = security.install(app, passwords, dsn)
        router = APIRouter(dependencies=[Depends(auth)])
        install_banking(router, dsn)
        app.include_router(router)
        c = TestClient(app)

        def login():
            return c.post(
                "/auth/login", json={"username": "C1", "password": passwords["C1"]}
            ).json()

        def verify(challenge, code):
            return c.post("/auth/verify", json={"challenge": challenge["challenge"], "code": code})

        demo = login()
        c.headers["Authorization"] = (
            "Bearer " + verify(demo, demo["demo_code"]).json()["access_token"]
        )
        pending = login()
        pin = {"pin": "320148"}
        assert c.post("/auth/pin", json=pin).is_success
        secret = c.post("/auth/totp/start", json=pin).json()["secret"]
        clock = SimpleNamespace(time=lambda: time.time() - 30, monotonic=time.monotonic)
        monkeypatch.setattr(security, "time", clock)
        generator = pyotp.TOTP(secret)
        assert c.post("/auth/totp/confirm", json={"code": generator.at(clock.time())}).is_success
        assert verify(pending, pending["demo_code"]).status_code == 403
        c.post("/auth/logout")
        clock.time = time.time
        challenge = login()
        assert challenge["demo_code"] is None
        code = generator.now()
        result = verify(challenge, code)
        assert result.is_success
        assert verify(login(), code).status_code == 403
        c.headers["Authorization"] = "Bearer " + result.json()["access_token"]
        key = str(uuid4())
        headers = {"Idempotency-Key": key, "X-Transaction-Pin": pin["pin"]}
        body = {"vpa": "c2@lab", "amount_minor": 999}
        endpoint = "/customers/C1/upi"

        def pay():
            return c.post(endpoint, json=body, headers=headers)

        assert pay().status_code == 403
        assert c.put("/customers/C1/beneficiaries/C2", headers=headers).is_success
        assert (
            c.post(
                endpoint, json=body, headers=headers | {"X-Transaction-Pin": "111111"}
            ).status_code
            == 403
        )
        receipt = pay().json()
        assert receipt["status"] == "POSTED" and receipt == pay().json()
        assert (
            c.post(
                "/customers/C1/movements",
                headers=headers,
                json={"kind": "transfer", "recipient": "C2", "amount_minor": 999},
            ).status_code
            == 409
        )
        assert c.get("/customers/C1/statement").json()["balance_minor"] == 9001
        assert (
            c.post(endpoint, json=body | {"vpa": "c2@external"}, headers=headers).status_code == 422
        )
        assert db.execute("SELECT count(*) FROM ledger.upi_receipts").fetchone()[0] == 1
        assert not reconcile(db)
