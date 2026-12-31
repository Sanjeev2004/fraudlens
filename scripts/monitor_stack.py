"""Ephemeral Windows monitoring stack for the local payment lab."""

import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "artifacts/monitor-runtime"
CFG = ROOT / "monitoring"


def stop(process):
    process.terminate()
    process.wait(timeout=20)


def main(check):
    prom = next(BIN.glob("prometheus-*/prometheus.exe"))
    graf = next(BIN.glob("grafana-*/bin/grafana.exe"))
    password = secrets.token_hex(16)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=BIN)))
        (tmp / "data").mkdir()
        (tmp / "logs").mkdir()
        if check:
            from http.server import BaseHTTPRequestHandler, HTTPServer
            from threading import Thread

            snapshot = (ROOT / "artifacts/payments/metrics.prom").read_bytes()

            class Snapshot(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                    self.end_headers()
                    self.wfile.write(snapshot)

            server = stack.enter_context(HTTPServer(("127.0.0.1", 9108), Snapshot))
            Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
        log = stack.enter_context((BIN / "stack.log").open("wb"))
        opts = {
            "stdout": log,
            "stderr": subprocess.STDOUT,
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        }
        p = subprocess.Popen(
            [
                prom,
                "--web.listen-address=127.0.0.1:9090",
                f"--config.file={CFG / 'prometheus.yml'}",
                f"--storage.tsdb.path={tmp / 'prom'}",
            ],
            **opts,
        )
        stack.callback(stop, p)
        env = dict(
            os.environ,
            GF_SERVER_HTTP_ADDR="127.0.0.1",
            GF_SECURITY_ADMIN_PASSWORD=password,
            GF_ANALYTICS_REPORTING_ENABLED="false",
            GF_ANALYTICS_CHECK_FOR_UPDATES="false",
            GF_PLUGINS_PREINSTALL_DISABLED="true",
            GF_PATHS_DATA=str(tmp / "data"),
            GF_PATHS_LOGS=str(tmp / "logs"),
        )
        g = subprocess.Popen(
            [graf, "server", "--homepath", str(graf.parents[1])],
            cwd=graf.parents[1],
            env=env,
            **opts,
        )
        stack.callback(stop, g)
        api = stack.enter_context(
            httpx.Client(
                base_url="http://127.0.0.1:3000/api/",
                auth=("admin", password),
                trust_env=False,
                timeout=15,
            )
        )
        for _ in range(120):
            if p.poll() is not None or g.poll() is not None:
                raise RuntimeError("See artifacts/monitor-runtime/stack.log")
            try:
                if api.get("health").is_success:
                    break
            except httpx.TransportError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("Grafana")
        api.post(
            "datasources",
            json={
                "name": "Lab",
                "uid": "fraudprom",
                "type": "prometheus",
                "access": "proxy",
                "url": "http://127.0.0.1:9090",
            },
        ).raise_for_status()
        api.post(
            "dashboards/db", json={"dashboard": json.loads((CFG / "dashboard.json").read_bytes())}
        ).raise_for_status()
        api.get("dashboards/uid/fraudlens").raise_for_status()
        if check:
            for _ in range(30):
                response = api.get(
                    "datasources/proxy/uid/fraudprom/api/v1/query",
                    params={"query": 'ALERTS{alertstate="firing"}'},
                )
                if response.is_success:
                    names = {r["metric"]["alertname"] for r in response.json()["data"]["result"]}
                    if {"HistoricalRecallLow", "HistoricalOperationShift"} <= names:
                        print("Verified Grafana dashboard and Prometheus alerts", names)
                        return
                time.sleep(1)
            raise RuntimeError("Missing expected historical alerts")
        print("http://127.0.0.1:3000/d/fraudlens  admin", password, flush=True)
        while p.poll() is None and g.poll() is None:
            time.sleep(1)


if __name__ == "__main__":
    main("--check" in sys.argv)
