"""Headless layout and interaction test using isolated synthetic API responses."""

from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")


def test_analyst_browser():
    html = (Path(__file__).resolve().parents[1] / "src/fraud_detection/analyst.html").read_text(
        encoding="utf-8-sig"
    )
    with pw.sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1360, "height": 900})
        failures = []
        page.on("pageerror", lambda exc: failures.append(str(exc)))
        item = {
            "id": "55cf87a0-02ab-479a-b9f0-69aac0b1e343",
            "status": "REVIEW",
            "created_at": "2026-01-01T00:00:00Z",
            "payload": {
                "customer": "C1",
                "merchant": "M2",
                "category": "es_travel",
                "amount_minor": 150000,
                "step": 1,
            },
            "decision": {
                "action": "REVIEW",
                "score": 0.88,
                "threshold": 0.35,
                "reasons": "MODEL_THRESHOLD",
                "policy": "simulation-v2",
            },
        }
        snapshot = {
            "payments": [item],
            "categories": ["es_transportation", "es_travel"],
            "worker": True,
            "policy": "simulation-v2",
            "discrepancies": 0,
            "wallets": [{"reference": "C1", "balance_minor": 200000}],
            "metrics": {"precision": 0.87, "recall": 0.88, "ap": 0.95, "rows": 89093},
        }
        submissions = []

        def respond(route):
            request = route.request
            if request.url.endswith("/"):
                return route.fulfill(body=html, content_type="text/html")
            if request.url.endswith("/auth/login"):
                return route.fulfill(
                    json={"role": request.post_data_json["username"], "access_token": "test"}
                )
            if request.headers.get("authorization") != "Bearer test":
                return route.fulfill(status=401, json={})
            if "/reviews/" in request.url:
                item.update(request.post_data_json, resolved_at=item["created_at"])
            if request.url.endswith("/payments"):
                submissions.append(request.post_data_json)
            return route.fulfill(json=snapshot)

        page.route("**/*", respond)
        page.goto("http://localhost:8010/")
        page.set_default_timeout(8000)
        page.fill("#key", "test")
        page.click("#access button")
        page.click('[data-mode="open"]')
        page.click("#rows button")
        page.select_option("#finding", "FRAUD")
        page.click("#resolve button")
        page.click('[data-mode="closed"]')
        page.wait_for_selector("#rows button")
        assert "FRAUD" in page.inner_text("#rows")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("#add")
        page.click("#submit button")
        page.wait_for_selector("#new", state="hidden")
        assert submissions[0]["amount_minor"] == 455
        for role in ("analyst", "auditor"):
            page.reload()
            page.select_option("#user", role)
            page.fill("#key", "test")
            page.click("#access button")
            page.wait_for_selector("#board")
            assert not page.is_visible("#add")
            assert page.is_visible("#audit") == (role == "auditor")
        assert not failures
        browser.close()
