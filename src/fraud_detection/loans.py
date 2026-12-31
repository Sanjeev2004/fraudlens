"""Interest-free synthetic credit exercise. All amounts are in INR minor units."""

from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import psycopg
from fastapi import Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.banking import Amount, Reference
from fraud_detection.ledger import post

Key = Annotated[UUID, Header()]


def workspace():
    return HTMLResponse(Path(__file__).with_name("workspace.html").read_text(encoding="utf-8"))


Pin = Annotated[str, Header(pattern=r"^[0-9]{6}$")]


class Application(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    principal: Amount
    months: int = Field(ge=1, le=24)
    income: Amount
    obligations: int = Field(ge=0, lt=2**46)


class Review(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    action: Literal["APPROVE", "REJECT"]
    reason: str = Field(min_length=5, max_length=300)


class Payment(BaseModel):
    amount_minor: Amount


def grade(body):
    due = (body.principal + body.months - 1) // body.months
    burden = 100 * (body.obligations + due)
    return (
        "LOW" if burden <= 30 * body.income else "MEDIUM" if burden <= 50 * body.income else "HIGH"
    )


QUERY = """SELECT l.*,a.reference,l.principal-coalesce((
    SELECT sum(t.amount_minor) FROM ledger.repayments r JOIN ledger.transfers t ON r.transfer_id=t.id
    WHERE r.loan_id=l.id),0)::bigint AS remaining FROM ledger.loans l
    JOIN ledger.accounts a ON a.id=l.borrower"""


def funding(db):
    db.execute("""INSERT INTO ledger.accounts(reference,kind,currency)
        VALUES('loan_funding','clearing','INR') ON CONFLICT DO NOTHING""")
    return db.execute(
        "SELECT id FROM ledger.accounts WHERE reference='loan_funding' AND kind='clearing'"
    ).fetchone()[0]


def authorize(request, ref, pin):
    if request.state.user != ref:
        raise HTTPException(403, "Customer sign-in required")
    request.app.state.check_pin(ref, pin)


def book(db, sender, receiver, amount):
    try:
        return post(db, uuid4(), sender, receiver, amount)
    except psycopg.errors.CheckViolation as exc:
        raise HTTPException(409, exc.diag.message_primary) from None


def install_loans(router, dsn):
    @router.get("/loans")
    def portfolio():
        with psycopg.connect(dsn, row_factory=dict_row) as db:
            return db.execute(QUERY + " ORDER BY l.created_at DESC").fetchall()

    @router.get("/customers/{ref}/loans")
    def loans(ref: Reference):
        with psycopg.connect(dsn, row_factory=dict_row) as db:
            return db.execute(
                QUERY + " WHERE a.reference=%s ORDER BY l.created_at DESC", (ref,)
            ).fetchall()

    @router.post("/customers/{ref}/loans")
    def apply(
        request: Request,
        ref: Reference,
        body: Application,
        idempotency_key: Key,
        x_transaction_pin: Pin,
    ):
        authorize(request, ref, x_transaction_pin)
        with psycopg.connect(dsn) as db:
            db.execute("SELECT pg_advisory_xact_lock(81723002)")
            row = db.execute(
                """SELECT id,kyc,frozen FROM ledger.accounts JOIN ledger.customers
                ON account_id=id WHERE reference=%s FOR UPDATE""",
                (ref,),
            ).fetchone()
            if not row or row[1] != "VERIFIED" or row[2]:
                raise HTTPException(409, "Verified active wallet required")
            values = (row[0], body.principal, body.months, body.income, body.obligations)
            db.execute(
                """INSERT INTO ledger.loans(id,borrower,principal,months,income,obligations,grade,status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,'PENDING') ON CONFLICT DO NOTHING""",
                (idempotency_key, *values, grade(body)),
            )
            if (
                db.execute(
                    "SELECT borrower,principal,months,income,obligations FROM ledger.loans WHERE id=%s",
                    (idempotency_key,),
                ).fetchone()
                != values
            ):
                raise HTTPException(409, "Existing application or conflicting reference")
            return {"id": idempotency_key, "grade": grade(body)}

    @router.post("/loans/{loan_id}/review")
    def review(loan_id: UUID, body: Review):
        with psycopg.connect(dsn) as db:
            db.execute("SELECT pg_advisory_xact_lock(81723002)")
            row = db.execute(
                "SELECT borrower,principal,status,reason,grade FROM ledger.loans WHERE id=%s FOR UPDATE",
                (loan_id,),
            ).fetchone()
            if not row:
                raise HTTPException(404, "Unknown loan")
            borrower, amount, status, reason, risk = row
            approve = body.action == "APPROVE"
            if status != "PENDING":
                if reason == body.reason and (status != "REJECTED") == approve:
                    return {"status": status}
                raise HTTPException(409, "Decision already recorded")
            if risk == "HIGH" and approve:
                raise HTTPException(409, "High burden exceeds lab limit")
            tid = book(db, funding(db), borrower, amount) if approve else None
            status = "ACTIVE" if approve else "REJECTED"
            db.execute(
                """UPDATE ledger.loans SET status=%s,reviewed_at=now(),reason=%s,disbursement=%s WHERE id=%s""",
                (status, body.reason, tid, loan_id),
            )
            return {"status": status}

    @router.post("/customers/{ref}/loans/{loan_id}/repay")
    def repay(
        request: Request,
        ref: Reference,
        loan_id: UUID,
        body: Payment,
        idempotency_key: Key,
        x_transaction_pin: Pin,
    ):
        authorize(request, ref, x_transaction_pin)
        with psycopg.connect(dsn) as db:
            db.execute("SELECT pg_advisory_xact_lock(81723002)")
            prior = db.execute(
                """SELECT r.loan_id,a.reference,t.amount_minor,t.id FROM ledger.repayments r
                JOIN ledger.transfers t ON t.id=r.transfer_id JOIN ledger.accounts a ON a.id=t.sender
                WHERE r.request_id=%s""",
                (idempotency_key,),
            ).fetchone()
            if prior:
                if prior[:3] != (loan_id, ref, body.amount_minor):
                    raise HTTPException(409, "Conflicting repayment")
                return {"transfer_id": prior[3]}
            loan = (
                db.cursor(row_factory=dict_row)
                .execute(
                    QUERY + " WHERE l.id=%s AND a.reference=%s AND l.status='ACTIVE'",
                    (loan_id, ref),
                )
                .fetchone()
            )
            if not loan or body.amount_minor > loan["remaining"]:
                raise HTTPException(409, "No active loan or amount exceeds outstanding principal")
            tid = book(db, loan["borrower"], funding(db), body.amount_minor)
            db.execute(
                "INSERT INTO ledger.repayments VALUES (%s,%s,%s)", (idempotency_key, loan_id, tid)
            )
            if body.amount_minor == loan["remaining"]:
                db.execute("UPDATE ledger.loans SET status='CLOSED' WHERE id=%s", (loan_id,))
            return {"transfer_id": tid}
