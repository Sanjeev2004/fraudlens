"""Read-only wallet insights and separate analyst dispositions."""

from pathlib import Path
from typing import Literal
from uuid import UUID

import psycopg
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field


def dashboard():
    return HTMLResponse(
        Path(__file__).with_name("analyst.html").read_text(encoding="utf8"),
        headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"},
    )


class Note(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    note: str = Field(min_length=5, max_length=500)


class Change(Note):
    action: Literal["PROPOSE", "APPROVE", "REJECT", "ROLLBACK"]
    revision: int = Field(ge=0)


class Resolution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Literal["FRAUD", "LEGITIMATE", "INCONCLUSIVE"]


def analytics(router, worker, metrics):
    @router.post("/analyst/models")
    def change(request: Request, body: Change):
        actor = request.state.user
        if actor != ("analyst" if body.action == "PROPOSE" else "admin"):
            raise HTTPException(403, "Separate proposal and approval roles required")
        if not worker.bundle.get("compact"):
            raise HTTPException(409, "No compatible candidate")
        with psycopg.connect(worker.dsn) as db:
            db.execute("SELECT pg_advisory_xact_lock(81723002)")
            revision, action = db.execute(
                "SELECT id,action FROM ledger.model_events ORDER BY id DESC LIMIT 1"
            ).fetchone() or (0, None)
            allowed = {"PROPOSE": {"APPROVE", "REJECT"}, "APPROVE": {"ROLLBACK"}}.get(
                action, {"PROPOSE"}
            )
            if revision != body.revision or body.action not in allowed:
                raise HTTPException(409, "Refresh model history")
            active = "compact" if body.action == "APPROVE" else "full"
            db.execute(
                "INSERT INTO ledger.model_events(action,actor,reason,active) VALUES(%s,%s,%s,%s)",
                (body.action, actor, body.note, active),
            )
        return {"active": active}

    @router.post("/analyst/notes/{payment_id}")
    def note(request: Request, payment_id: UUID, body: Note):
        with psycopg.connect(worker.dsn) as db:
            row = db.execute(
                """INSERT INTO ledger.investigation_notes(payment_id,actor,note)
            SELECT id,%s,%s FROM ledger.payment_requests WHERE id=%s AND decision IS NOT NULL RETURNING id""",
                (request.state.user, body.note, payment_id),
            ).fetchone()
            if not row:
                raise HTTPException(404, "No completed decision")
        return {"id": row[0]}

    @router.get("/analyst")
    def snapshot():
        with psycopg.connect(worker.dsn, row_factory=dict_row) as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            events = db.execute(
                "SELECT * FROM ledger.model_events ORDER BY id DESC LIMIT 20"
            ).fetchall()
            notes = db.execute(
                "SELECT * FROM ledger.investigation_notes ORDER BY id DESC"
            ).fetchall()
            payments = db.execute("""SELECT p.id,p.seq,p.payload,p.created_at,p.status,
                p.decision,p.transfer_id,r.outcome,r.resolved_at FROM ledger.payment_requests p
                LEFT JOIN ledger.case_outcomes r ON r.payment_id=p.id ORDER BY p.seq DESC""").fetchall()
            wallets = db.execute("""SELECT reference,balance_minor FROM ledger.accounts
                 WHERE kind='wallet' ORDER BY reference""").fetchall()
            drift = db.execute(
                "SELECT count(*) AS n FROM ledger.reconciliation WHERE difference_minor<>0"
            ).fetchone()
        active = events[0]["active"] if events else "full"
        candidate = worker.bundle.get("compact", {}).get("test")
        baseline = metrics if active == "full" else candidate
        window = [
            p["decision"] for p in payments if (p["decision"] or {}).get("version") == active
        ][:100]
        rate = sum(d["model_alert"] for d in window) / len(window) if window else None
        expected = baseline["alerts"] / baseline["rows"] if baseline else None
        return {
            "models": {
                "active": active,
                "events": events,
                "candidate": candidate,
                "window": len(window),
                "rate": rate,
                "expected": expected,
                "drift": len(window) >= 30 and expected is not None and abs(rate - expected) > 0.1,
            },
            "notes": notes,
            "payments": payments,
            "wallets": wallets,
            "discrepancies": drift["n"],
            "worker": worker.thread.is_alive() and worker.error is None and not worker.recovering,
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
