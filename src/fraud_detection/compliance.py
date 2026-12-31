"""Local AML review queue. Reports never leave the simulation."""

import json
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    outcome: Literal["CLEARED", "ESCALATED"]
    rationale: str = Field(min_length=10, max_length=1000)


def compliance_page():
    return HTMLResponse(
        Path(__file__).with_name("compliance.html").read_text(encoding="utf8"),
        headers={"X-Frame-Options": "DENY"},
    )


CASES = """SELECT c.id,a.reference,c.rule,c.opened_at,c.evidence,c.event_id,
        coalesce(r.outcome,'OPEN') AS status,r.reviewer,r.reviewed_at,r.rationale
        FROM ledger.aml_cases c JOIN ledger.accounts a ON a.id=c.customer
        LEFT JOIN ledger.aml_reviews r ON r.case_id=c.id"""


def install_compliance(router, dsn):
    @router.get("/aml")
    def queue():
        with psycopg.connect(dsn, row_factory=dict_row) as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            cases = db.execute(CASES + " ORDER BY (r.outcome IS NULL) DESC,c.id DESC").fetchall()
            customers = db.execute("""SELECT a.reference,k.kyc,k.frozen,
                count(c.id) FILTER (WHERE r.case_id IS NULL) AS pending,
                count(*) FILTER (WHERE r.outcome='ESCALATED') AS escalated
                FROM ledger.customers k JOIN ledger.accounts a ON k.account_id=a.id
                LEFT JOIN ledger.aml_cases c ON c.customer=a.id
                LEFT JOIN ledger.aml_reviews r ON r.case_id=c.id
                GROUP BY a.reference,k.kyc,k.frozen ORDER BY escalated DESC,pending DESC,a.reference""").fetchall()
        for row in customers:
            row["priority"] = (
                "HIGH"
                if row["escalated"] or row["pending"] >= 2
                else (
                    "REVIEW"
                    if row["pending"] or row["kyc"] != "VERIFIED" or row["frozen"]
                    else "STANDARD"
                )
            )
        benchmark = json.loads(Path(__file__).with_name("aml_benchmark.json").read_bytes())
        return {"cases": cases, "customers": customers, "benchmark": benchmark}

    @router.post("/aml/{case_id}/review")
    def resolve(case_id: int, body: Review, request: Request):
        with psycopg.connect(dsn) as db:
            if not db.execute("SELECT 1 FROM ledger.aml_cases WHERE id=%s", (case_id,)).fetchone():
                raise HTTPException(404, "Unknown case")
            db.execute(
                """INSERT INTO ledger.aml_reviews(case_id,reviewer,outcome,rationale)
                VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                (case_id, request.state.user, body.outcome, body.rationale),
            )
            existing = db.execute(
                "SELECT reviewer,outcome,rationale FROM ledger.aml_reviews WHERE case_id=%s",
                (case_id,),
            ).fetchone()
            if existing != (request.state.user, body.outcome, body.rationale):
                raise HTTPException(409, "Case already reviewed")
        return {"status": body.outcome}

    @router.get("/aml/{case_id}/report")
    def report(case_id: int):
        with psycopg.connect(dsn, row_factory=dict_row) as db:
            row = db.execute(
                CASES + " WHERE c.id=%s AND r.outcome='ESCALATED'", (case_id,)
            ).fetchone()
        if not row:
            raise HTTPException(404, "An escalated case is required")
        return Response(
            json.dumps(
                {"type": "SIMULATED STR", "currency": "INR", "filed": False, "case": row},
                default=str,
                indent=2,
            ),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="simulation-{case_id}.json"'},
        )
