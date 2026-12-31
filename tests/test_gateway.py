import httpx
from fastapi.testclient import TestClient

from fraud_detection.gateway import create_gateway


def test_gateway_boundary():
    app = create_gateway("http://wallet:8000")
    requests = []

    async def upstream(request):
        requests.append(request)
        if request.url.path == "/timeout":
            raise httpx.ReadTimeout("timeout")
        if request.url.path == "/offline":
            raise httpx.ConnectError("offline")
        return httpx.Response(202, json={"accepted": True}, headers={"X-Internal": "secret"})

    with TestClient(app) as client:
        app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        result = client.post(
            "/payments?limit=3",
            content=b"{}",
            headers={
                "Authorization": "Bearer example",
                "Idempotency-Key": "demo",
                "X-Forwarded-For": "example",
                "X-Transaction-Pin": "example",
                "Host": "untrusted",
            },
        )
        assert result.status_code == 202 and "x-request-id" in result.headers
        assert "x-internal" not in result.headers
        req = requests[0]
        assert str(req.url) == "http://wallet:8000/payments?limit=3"
        assert req.headers["idempotency-key"] == "demo"
        assert req.headers["authorization"] == "Bearer example"
        assert "x-forwarded-for" not in req.headers
        assert client.post("/payments", content=b"x" * 65537).status_code == 413
        assert client.post("/timeout").status_code == 504
        assert client.get("/offline").status_code == 502
        assert len(requests) == 3
