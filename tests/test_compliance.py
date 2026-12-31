from uuid import uuid4

import pytest
from fastapi import APIRouter, Depends, FastAPI
from fastapi.testclient import TestClient

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("pgserver")
pytest.importorskip("jwt")
pytest.importorskip("argon2")
from fraud_detection.compliance import install_compliance
from fraud_detection.ledger import account, migrate, post, reconcile
from fraud_detection.security import ROLES, install
from fraud_detection.transfer_risk import assess, record
from scripts.local_pg import cluster


def test_compliance():
    with cluster() as dsn, psycopg.connect(dsn, autocommit=True) as db:
        migrate(db)
        src = account(db, "cash", kind="clearing")
        a, b, c, d = [account(db, f"C{i}") for i in range(1, 5)]
        for aid in [a, b, c, d]:
            db.execute(
                "INSERT INTO ledger.customers(account_id,kyc) VALUES (%s,'VERIFIED')", (aid,)
            )
        app = FastAPI()
        passwords = {r: str(uuid4()) for r in ROLES}
        router = APIRouter(dependencies=[Depends(install(app, passwords))])
        install_compliance(router, dsn)
        app.include_router(router)
        client = TestClient(app)

        def login(role):
            auth = client.post(
                "/auth/login", json={"username": role, "password": passwords[role]}
            ).json()
            if "challenge" in auth:
                auth = client.post(
                    "/auth/verify", json={"challenge": auth["challenge"], "code": auth["demo_code"]}
                ).json()
            client.headers["Authorization"] = "Bearer " + auth["access_token"]

        assert client.get("/aml").status_code == 401
        login("C1")
        assert client.get("/aml").status_code == 403
        login("auditor")
        for _ in range(2):
            post(db, uuid4(), src, a, 40000)
        assert client.get("/aml").json()["cases"] == []
        key = uuid4()
        for _ in range(2):
            post(db, key, src, a, 40000)
        data = client.get("/aml").json()
        assert len(data["cases"]) == 1
        case = data["cases"][0]
        assert case["evidence"]["count"] == 3 and case["evidence"]["amount_minor"] == 120000
        url = f"/aml/{case['id']}"
        body = {"outcome": "ESCALATED", "rationale": "Three deposits warrant investigation"}
        assert client.post(url + "/review", json=body).status_code == 403
        assert client.get(url + "/report").status_code == 404
        login("analyst")
        for _ in range(2):
            assert client.post(url + "/review", json=body).is_success
        assert client.post(url + "/review", json=body | {"outcome": "CLEARED"}).status_code == 409
        report = client.get(url + "/report").json()
        assert not report["filed"] and report["case"]["reference"] == "C1"
        assert client.get("/aml").json()["customers"][0]["priority"] == "HIGH"
        for source in (a, b, c):
            post(db, uuid4(), src, source, 200000)
            post(db, uuid4(), source, d, 1000)
        decision = assess(db, d, b, 2800, False, False)
        record(db, uuid4(), d, b, 2800, None, decision)
        assert client.get("/aml").json()["cases"][0]["rule"] == "NETWORK_FLOW"
        assert reconcile(db) == []
