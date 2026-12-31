"""Opt-in real Chrome check with disposable payment lab services."""

import json
import secrets
import socket
import threading
import time

import uvicorn
from playwright.sync_api import expect, sync_playwright

from fraud_detection.security import ROLES
from fraud_detection.wallet import session
from scripts.payment_lab import OUT, ROOT, broker, cluster, server


def main():
    passwords = {name: secrets.token_urlsafe(24) for name in ROLES}
    with cluster() as dsn, broker() as host, server() as redis, socket.socket() as sock:
        app, _ = session(dsn, host, redis, OUT, ROOT / "config/decision_policy.json", passwords)
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/bank"
        service = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=service.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            for _ in range(600):
                if service.started:
                    break
                time.sleep(0.1)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.set_default_timeout(20000)
                expect.set_options(timeout=20000)
                page.goto(url)

                def login(name):
                    page.fill("#user", name)
                    page.fill("#password", passwords[name])
                    page.click("#signin button")
                    if name.startswith("C"):
                        expect(page.locator("#demo")).to_be_visible()
                        page.fill("#code", page.inner_text("#demo"))
                        page.click("#otp button.primary")
                    expect(page.locator("#home")).to_be_visible()

                login("C1")
                expect(page.locator("#admin")).to_be_hidden()
                page.fill("#firstPin", "178352")
                page.click("#enroll button")
                page.fill("#other", "C2")
                page.fill("#benefitPin", "178352")
                page.click("#beneficiary button[value=PUT]")
                expect(page.locator("#saved")).to_have_text("C2")
                page.fill("#recipient", "C2")
                page.fill("#amount", "12.34")
                page.click("#send")
                page.fill("#transferPin", "178352")
                page.click("#confirm")
                expect(page.locator("#notice")).to_contain_text("posted")
                expect(page.locator("#balance")).to_contain_text("1,987.66")
                page.select_option("#channel", "upi")
                page.fill("#address", "c2@lab")
                page.fill("#amount", "1.25")
                page.click("#send")
                page.fill("#transferPin", "178352")
                page.click("#confirm")
                expect(page.locator("#receipts")).to_contain_text("c2@lab")
                page.click("#logout")
                page.set_viewport_size({"width": 375, "height": 812})
                login("C2")
                expect(page.locator("#balance")).to_contain_text("13.59")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.click("#logout")
                page.click("#signup summary")
                page.fill("#newUser", "C3")
                passwords["C3"] = secrets.token_urlsafe(20)
                page.fill("#newPassword", passwords["C3"])
                page.fill("#newPin", "187465")
                page.click("#register button")
                expect(page.locator("#notice")).to_contain_text("Registered")
                login("C3")
                expect(page.locator("#badge")).to_contain_text("PENDING")
                page.click("#logout")
                login("admin")
                expect(page.locator("#checks")).to_contain_text("new beneficiary")
                page.click("#freeze")
                expect(page.locator("#freeze")).to_have_text("Unfreeze account")
                page.click("#freeze")
                expect(page.locator("#freeze")).to_have_text("Freeze account")
                for _ in range(3):
                    page.select_option("#kind", "deposit")
                    page.fill("#amount", "400")
                    page.click("#send")
                    page.click("#confirm")
                    expect(page.locator("#notice")).to_contain_text("posted")
                page.click("#logout")
                page.goto(url.replace("/bank", "/compliance"))
                page.fill("#password", passwords["analyst"])
                page.click("#signin button")
                expect(page.locator("#cases")).to_contain_text("SPLIT CASH")
                page.fill("#note", "Three related synthetic deposits for review")
                page.click("#review button[value=ESCALATED]")
                with page.expect_download() as download:
                    page.click("#download")
                report = json.loads(download.value.path().read_bytes())
                assert report["case"]["evidence"]["count"] == 3 and not report["filed"]
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.click("#signout")
                page.goto(url.replace("/bank", "/"))
                page.set_viewport_size({"width": 1280, "height": 900})

                def staff(name):
                    page.select_option("#user", name)
                    page.fill("#key", passwords[name])
                    page.click("#access button")
                    page.click("#govern summary")

                def change(action):
                    page.fill("#reason", "Temporary model exercise")
                    page.click(f"#change button[value={action}]")
                    expect(page.locator("#history")).to_contain_text(action)

                staff("analyst")
                change("PROPOSE")
                page.click("#logout")
                staff("admin")
                change("APPROVE")
                page.click("#add")
                page.click("#submit button")
                expect(page.locator("#rows")).to_contain_text("POSTED")
                page.locator("#rows [data-id]").first.click()
                expect(page.locator("#info")).to_contain_text("compact")
                expect(page.locator("#info")).to_contain_text("TreeSHAP")
                page.fill("#note", "Checked model evidence")
                page.click("#noteForm button")
                expect(page.locator("#timeline")).to_contain_text("Checked model evidence")
                page.keyboard.press("Escape")
                change("ROLLBACK")
                expect(page.locator("#activeModel")).to_contain_text("full")
                assert not errors, errors
                browser.close()
                print("Bank UI passed")
        finally:
            service.should_exit = True
            thread.join(60)


if __name__ == "__main__":
    main()
