"""Aggregate-only local wallet telemetry."""

import json

import psycopg
from prometheus_client import CollectorRegistry
from prometheus_client.core import GaugeMetricFamily

from scripts.model_monitor import OUT


class Collector:
    def __init__(self, worker):
        self.worker = worker

    def collect(self):
        rows = json.loads((OUT / "summary.json").read_bytes())
        for key in ("ap", "precision", "recall", "operation_tv"):
            metric = GaugeMetricFamily(
                "fraud_" + key, "Historical train/test monitoring", labels=["dataset", "variant"]
            )
            for row in rows.values():
                metric.add_metric([row["dataset"], row["variant"]], row[key])
            yield metric
        worker = self.worker
        yield GaugeMetricFamily(
            "fraud_worker_up",
            "Payment consumer health",
            value=int(worker.thread.is_alive() and not worker.error and not worker.recovering),
        )
        yield GaugeMetricFamily(
            "fraud_worker_restarts", "Worker retries in the current session", value=worker.restarts
        )
        with psycopg.connect(
            worker.dsn, connect_timeout=3, options="-c statement_timeout=3000"
        ) as db:
            for name, query in (
                (
                    "ledger_discrepancies",
                    "SELECT count(*) FROM ledger.reconciliation WHERE difference_minor<>0",
                ),
                (
                    "oldest_pending_seconds",
                    "SELECT coalesce(extract(epoch FROM now()-min(created_at)),0) FROM ledger.payment_requests WHERE status='PENDING'",
                ),
                (
                    "loan_outstanding_minor",
                    "SELECT coalesce(sum(principal),0)-(SELECT coalesce(sum(t.amount_minor),0) FROM ledger.repayments r JOIN ledger.transfers t ON r.transfer_id=t.id) FROM ledger.loans WHERE status IN ('ACTIVE','CLOSED')",
                ),
            ):
                yield GaugeMetricFamily(
                    "fraud_" + name, name, value=float(db.execute(query).fetchone()[0])
                )
            counts = GaugeMetricFamily(
                "fraud_payments", "Current payment counts", labels=["status"]
            )
            for status, count in db.execute(
                "SELECT status,count(*) FROM ledger.payment_requests GROUP BY status"
            ):
                counts.add_metric([status], count)
            yield counts
            avg, n = (
                db.execute("""SELECT avg((decision->>'score')::float8),count(decision->>'score')
                FROM ledger.payment_requests""").fetchone()
            )
            yield GaugeMetricFamily("fraud_scored", "Scored payments", value=n)
            if n:
                yield GaugeMetricFamily(
                    "fraud_mean_score", "Mean model score across scored payments", value=avg
                )


def registry(worker):
    result = CollectorRegistry()
    result.register(Collector(worker))
    return result
