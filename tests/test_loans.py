from uuid import uuid4

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("jwt")
pytest.importorskip("argon2")
pytest.importorskip("pyotp")
pytest.importorskip("pgserver")
psycopg = pytest.importorskip("psycopg")
from fraud_detection.ledger import account, migrate, reconcile
from fraud_detection.loans import install_loans
from fraud_detection.security import ROLES, install
from scripts.local_pg import cluster


def test_loans():
    with cluster() as dsn, psycopg.connect(dsn, autocommit=True) as db:
        migrate(db)
        customer = account(db, "C1")
        db.execute(
            "INSERT INTO ledger.customers(account_id,kyc) VALUES(%s,'VERIFIED')", (customer,)
        )
        app = FastAPI()
        passwords = {k: str(uuid4()) for k in ROLES}
        router = APIRouter(dependencies=[Depends(install(app, passwords))])
        install_loans(router, dsn)
        app.include_router(router)
        c = TestClient(app)

        def login(role):
            res = c.post("/auth/login", json={"username": role, "password": passwords[role]}).json()
            if "challenge" in res:
                res = c.post(
                    "/auth/verify", json={"challenge": res["challenge"], "code": res["demo_code"]}
                ).json()
            return {"Authorization": "Bearer " + res["access_token"]}

        user = login("C1")
        admin = login("admin")
        assert c.post("/auth/pin", headers=user, json={"pin": "657203"}).is_success
        path = "/customers/C1/loans"
        user.update({"Idempotency-Key": str(uuid4()), "X-Transaction-Pin": "657203"})
        body = {"principal": 100000, "income": 50000, "months": 10, "obligations": 0}
        first = c.post(path, json=body, headers=user).json()
        assert first == c.post(path, json=body, headers=user).json()
        assert first["grade"] == "LOW"
        assert c.get("/loans", headers=user).status_code == 403
        assert c.get("/customers/C2/loans", headers=user).status_code == 403
        url = "/loans/" + first["id"] + "/review"
        review = {"action": "APPROVE", "reason": "Income checked"}
        assert c.post(url, json=review, headers=user).status_code == 403
        for _ in range(2):
            assert c.post(url, json=review, headers=admin).is_success
        repay = path + "/" + first["id"] + "/repay"
        for _ in range(2):
            assert c.post(repay, json={"amount_minor": 10000}, headers=user).is_success
        assert c.get(path, headers=user).json()[0]["remaining"] == 90000
        user["Idempotency-Key"] = str(uuid4())
        assert c.post(repay, json={"amount_minor": 90001}, headers=user).status_code == 409
        assert c.post(repay, json={"amount_minor": 90000}, headers=user).is_success
        assert c.get(path, headers=user).json()[0]["status"] == "CLOSED"
        assert db.execute("SELECT count(*) FROM ledger.transfers").fetchone()[0] == 3
        assert reconcile(db) == []
        user["Idempotency-Key"] = str(uuid4())
        high = c.post(path, json=body | {"income": 1}, headers=user).json()
        assert (
            c.post("/loans/" + high["id"] + "/review", headers=admin, json=review).status_code
            == 409
        )
