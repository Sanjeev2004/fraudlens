import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("jwt")
pytest.importorskip("argon2")
from fraud_detection.security import ROLES, install


def test_sessions():
    app = FastAPI()
    passwords = {role: role + "-fixture" for role in ROLES}
    install(app, passwords)
    with TestClient(app) as client:

        def login(role):
            return client.post("/auth/login", json={"username": role, "password": passwords[role]})

        def headers(role):
            return {"Authorization": "Bearer " + login(role).json()["access_token"]}

        analyst = headers("analyst")
        assert client.get("/auth/audit", headers=analyst).status_code == 403
        auditor = headers("auditor")
        audit = client.get("/auth/audit", headers=auditor)
        assert (
            audit.status_code == 200 and "fixture" not in audit.text and "Bearer" not in audit.text
        )
        assert client.post("/auth/logout", headers=auditor).status_code == 204
        assert client.get("/auth/audit", headers=auditor).status_code == 401
        for _ in range(6):
            assert login("admin").status_code == 200
        assert login("admin").status_code == 429


def test_customer_challenge_and_revocation():
    app = FastAPI()
    passwords = {role: role + "-fixture" for role in ROLES}
    install(app, passwords)
    with TestClient(app) as client:

        def challenge():
            data = client.post(
                "/auth/login", json={"username": "C1", "password": passwords["C1"]}
            ).json()
            assert "access_token" not in data
            return {"challenge": data["challenge"], "code": data["demo_code"]}

        def login():
            body = challenge()
            token = client.post("/auth/verify", json=body).json()["access_token"]
            assert client.post("/auth/verify", json=body).status_code == 403
            return {"Authorization": "Bearer " + token}

        body = challenge()
        bad = body | {"code": str((int(body["code"]) + 1) % 1000000).zfill(6)}
        for _ in range(3):
            assert client.post("/auth/verify", json=bad).status_code == 403
        assert client.post("/auth/verify", json=body).status_code == 403
        first, second = login(), login()
        data = client.get("/auth/sessions", headers=second).json()
        assert data["last_alert"] and data["active"] == 2
        assert client.post("/auth/revoke-others", headers=second).status_code == 204
        assert client.get("/auth/sessions", headers=first).status_code == 401
        assert client.get("/auth/sessions", headers=second).json()["active"] == 1
