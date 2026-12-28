"""Read-only wallet insights and separate analyst dispositions."""

from pathlib import Path
from typing import Literal
from uuid import UUID

import psycopg
from fastapi import HTTPException
from fastapi.responses import HTMLResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict


def dashboard():
    return HTMLResponse(
        Path(__file__).with_name("analyst.html").read_text(encoding="utf8"),
        headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"},
    )


class Resolution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Literal["FRAUD", "LEGITIMATE", "INCONCLUSIVE"]


def analytics(router, worker, metrics):
    @router.get("/analyst")
    def snapshot():
        with psycopg.connect(worker.dsn, row_factory=dict_row) as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            payments = db.execute("""SELECT p.id,p.seq,p.payload,p.created_at,p.status,
                p.decision,p.transfer_id,r.outcome,r.resolved_at FROM ledger.payment_requests p
                LEFT JOIN ledger.case_outcomes r ON r.payment_id=p.id ORDER BY p.seq DESC""").fetchall()
            wallets = db.execute("""SELECT reference,balance_minor FROM ledger.accounts
                 WHERE kind='wallet' ORDER BY reference""").fetchall()
            drift = db.execute(
                "SELECT count(*) AS n FROM ledger.reconciliation WHERE difference_minor<>0"
            ).fetchone()
        return {
            "payments": payments,
            "wallets": wallets,
            "discrepancies": drift["n"],
            "worker": worker.thread.is_alive() and worker.error is None,
            "policy": worker.policy.version,
            "categories": worker.bundle["categories"],
            "metrics": metrics,
        }

    @router.post("/analyst/reviews/{payment_id}")
    def resolve(payment_id: UUID, body: Resolution):
        with psycopg.connect(worker.dsn, row_factory=dict_row) as db:
            db.execute(
                """INSERT INTO ledger.case_outcomes(payment_id,outcome)
                SELECT id,%s FROM ledger.payment_requests WHERE id=%s AND status='REVIEW'
                ON CONFLICT (payment_id) DO NOTHING""",
                (body.outcome, payment_id),
            )
            row = db.execute(
                "SELECT * FROM ledger.case_outcomes WHERE payment_id=%s", (payment_id,)
            ).fetchone()
            if not row:
                raise HTTPException(404, "No review for this payment")
            if row["outcome"] != body.outcome:
                raise HTTPException(409, "Already resolved with a different outcome")
            return row
