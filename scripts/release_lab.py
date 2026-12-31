"""Serve the local gateway or verify the integrated credit workflow in Chrome."""

import argparse
import secrets

import httpx
import uvicorn

from fraud_detection.gateway import create_gateway
from fraud_detection.security import ROLES
from fraud_detection.wallet import session
from scripts.load_wallet import serve
from scripts.payment_lab import OUT, ROOT, broker, cluster, server
from scripts.recovery import drill


def check(url, passwords):
    from playwright.sync_api import expect, sync_playwright

    require_pages = ["/workspace", "/bank", "/", "/compliance", "/ready"]
    with httpx.Client(base_url=url, trust_env=False) as client:
        for path in require_pages:
            client.get(path).raise_for_status()
        response = client.post(
            "/auth/login", json={"username": "C1", "password": passwords["C1"]}
        ).json()
        token = client.post(
            "/auth/verify", json={"challenge": response["challenge"], "code": response["demo_code"]}
        ).json()["access_token"]
        client.post(
            "/auth/pin", headers={"Authorization": "Bearer " + token}, json={"pin": "620341"}
        ).raise_for_status()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        expect.set_options(timeout=20000)
        page.goto(url + "/workspace")

        def login(user):
            page.fill("#user", user)
            page.fill("#password", passwords[user])
            page.click("#login button")
            if user == "C1":
                expect(page.locator("#hint")).to_be_visible()
                page.fill("#code", page.inner_text("#hint").split()[-1])
                page.click("#verify button")
            expect(page.locator("#home")).to_be_visible()

        login("C1")
        page.fill("#principal", "600")
        page.fill("#income", "1000")
        page.fill("#pin", "620341")
        page.click("#application button")
        expect(page.locator("#list")).to_contain_text("PENDING")
        page.click("#logout")
        login("admin")
        page.fill("#list input", "Checked synthetic application")
        page.click("#list button[value=APPROVE]")
        expect(page.locator("#list")).to_contain_text("ACTIVE")
        for tab in ("Payments", "Compliance", "Customers"):
            page.get_by_role("button", name=tab, exact=True).click()
            expect(page.locator("#heading")).to_have_text(tab)
        page.click("#logout")
        page.set_viewport_size({"width": 375, "height": 812})
        login("C1")
        page.fill("#list input[type=number]", "600")
        page.fill("#list input[type=password]", "620341")
        page.click("#list button")
        expect(page.locator("#list")).to_contain_text("CLOSED")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        browser.close()
        print("Gateway, workspace and loan lifecycle passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--backup-on-exit", action="store_true")
    parser.add_argument("--metrics", action="store_true")
    args = parser.parse_args()
    passwords = {name: secrets.token_urlsafe(20) for name in ROLES}
    with cluster() as dsn, broker() as host, server() as redis:
        app, worker = session(
            dsn, host, redis, OUT, ROOT / "config/decision_policy.json", passwords
        )
        with serve(app) as upstream:
            gateway = create_gateway(upstream)
            if args.check:
                with serve(gateway) as url:
                    check(url, passwords)
                from prometheus_client import generate_latest

                from scripts.payment_metrics import registry

                snapshot = generate_latest(registry(worker))
                assert b"fraud_ledger_discrepancies 0.0" in snapshot
                assert b"fraud_loan_outstanding_minor 0.0" in snapshot
                folder = ROOT / "artifacts/recovery"
                folder.mkdir(exist_ok=True, parents=True)
                (folder / "release.prom").write_bytes(snapshot)
            else:
                if args.metrics:
                    from prometheus_client import start_http_server

                    from scripts.payment_metrics import registry

                    http, _ = start_http_server(9108, addr="127.0.0.1", registry=registry(worker))
                print("Open http://127.0.0.1:8010/workspace", passwords, flush=True)
                try:
                    uvicorn.run(gateway, host="127.0.0.1", port=8010, limit_concurrency=80)
                except KeyboardInterrupt:
                    pass
                finally:
                    if args.metrics:
                        http.shutdown()
                        http.server_close()
        if args.check or args.backup_on_exit:
            drill(dsn)


if __name__ == "__main__":
    main()
