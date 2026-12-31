"""Staff-operated synthetic INR accounts. No identity documents are collected."""

from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import psycopg
from fastapi import Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection import transfer_risk
from fraud_detection.ledger import account, post

Reference = Annotated[str, Field(pattern=r"^C[0-9]{1,16}$")]
Amount = Annotated[int, Field(strict=True, gt=0, lt=2**46)]


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kyc: Literal["VERIFIED", "REJECTED"] | None = None
    frozen: bool | None = None
    daily_limit: Amount | None = None


class UpiPayment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vpa: str = Field(pattern=r"^c[0-9]{1,16}@lab$")
    amount_minor: Amount


class Movement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["deposit", "withdrawal", "transfer"]
    amount_minor: Amount
    recipient: Reference | None = None


def bank_page():
    return HTMLResponse(
        Path(__file__).with_name("bank.html").read_text(encoding="utf8"),
        headers={"X-Frame-Options": "DENY"},
    )


def install_banking(router, dsn):
    @router.put("/customers/{ref}/beneficiaries/{other}")
    @router.delete("/customers/{ref}/beneficiaries/{other}")
    def beneficiary(
        request: Request,
        ref: Reference,
        other: Reference,
        x_transaction_pin: Annotated[str, Header(max_length=6)] = "",
    ):
        if request.state.user != ref or ref == other:
            raise HTTPException(403, "Choose another account as beneficiary")
        request.app.state.check_pin(ref, x_transaction_pin)
        with psycopg.connect(dsn) as db:
            db.execute("SELECT pg_advisory_xact_lock(81723002)")
            ids = dict(
                db.execute(
                    """SELECT reference,id FROM ledger.accounts
                JOIN ledger.customers ON account_id=id WHERE reference IN (%s,%s)""",
                    (ref, other),
                ).fetchall()
            )
            if len(ids) != 2:
                raise HTTPException(404, "Unknown customer")
            query = (
                "INSERT INTO ledger.beneficiaries VALUES (%s,%s) ON CONFLICT DO NOTHING"
                if request.method == "PUT"
                else "DELETE FROM ledger.beneficiaries WHERE owner_id=%s AND recipient_id=%s"
            )
            db.execute(query, (ids[ref], ids[other]))
        return {"reference": other}

    @router.post("/customers/{ref}", status_code=201)
    def onboard(ref: Reference):
        try:
            with psycopg.connect(dsn) as db:
                aid = account(db, ref)
                db.execute("INSERT INTO ledger.customers(account_id) VALUES (%s)", (aid,))
        except psycopg.errors.UniqueViolation:
            raise HTTPException(409, "Reference already registered") from None
        return {"reference": ref, "kyc": "PENDING"}

    @router.patch("/customers/{ref}")
    def configure(ref: Reference, body: Controls):
        if not body.model_dump(exclude_none=True):
            raise HTTPException(422, "Provide a control")
        with psycopg.connect(dsn, row_factory=dict_row) as db:
            row = db.execute(
                """UPDATE ledger.customers c SET kyc=coalesce(%s,c.kyc),
                frozen=coalesce(%s,c.frozen), daily_limit=coalesce(%s,c.daily_limit)
                FROM ledger.accounts a WHERE a.id=c.account_id AND a.reference=%s
                RETURNING c.kyc,c.frozen,c.daily_limit""",
                (body.kyc, body.frozen, body.daily_limit, ref),
            ).fetchone()
            if not row:
                raise HTTPException(404, "Unknown customer")
            return row

    @router.post("/customers/{ref}/upi")
    def upi(
        request: Request,
        ref: Reference,
        body: UpiPayment,
        idempotency_key: Annotated[UUID, Header()],
        x_transaction_pin: Annotated[str, Header(max_length=6)] = "",
    ):
        if request.state.user != ref:
            raise HTTPException(403, "Customer login required")
        movement = Movement(
            kind="transfer",
            recipient=body.vpa.split("@")[0].upper(),
            amount_minor=body.amount_minor,
        )
        return execute(request, ref, movement, idempotency_key, x_transaction_pin, body.vpa)

    @router.post("/customers/{ref}/movements")
    def move(
        request: Request,
        ref: Reference,
        body: Movement,
        idempotency_key: Annotated[UUID, Header()],
        x_transaction_pin: Annotated[str, Header(max_length=6)] = "",
    ):
        return execute(request, ref, body, idempotency_key, x_transaction_pin, None)

    def execute(request, ref, body, idempotency_key, x_transaction_pin, vpa):
        if request.state.user != "admin" and body.kind != "transfer":
            raise HTTPException(403, "Cash operations require an administrator")
        if (body.kind == "transfer") != bool(body.recipient) or body.recipient == ref:
            raise HTTPException(422, "Invalid recipient")
        if request.state.user != "admin":
            request.app.state.check_pin(ref, x_transaction_pin)
        with psycopg.connect(dsn) as db:
            db.execute("SELECT pg_advisory_xact_lock(81723002)")
            if db.execute(
                "SELECT 1 FROM ledger.payment_requests WHERE id=%s", (idempotency_key,)
            ).fetchone():
                raise HTTPException(409, "Payment key already used")
            other = body.recipient or "clearing"
            ids = dict(
                db.execute(
                    """SELECT reference,id FROM ledger.accounts a
                WHERE reference IN (%s,%s) AND currency='INR' AND
                (kind='clearing' OR EXISTS(SELECT FROM ledger.customers WHERE account_id=a.id))""",
                    (ref, other),
                ).fetchall()
            )
            if len(ids) != 2:
                raise HTTPException(404, "Unknown customer")
            if (
                request.state.user != "admin"
                and not db.execute(
                    "SELECT 1 FROM ledger.beneficiaries WHERE owner_id=%s AND recipient_id=%s",
                    (ids[ref], ids[other]),
                ).fetchone()
            ):
                raise HTTPException(403, "Add the recipient as a beneficiary first")
            sender, receiver = (other, ref) if body.kind == "deposit" else (ref, other)
            args = (ids[sender], ids[receiver], body.amount_minor)
            staff = request.state.user == "admin"
            previous = transfer_risk.prior(db, idempotency_key, *args)

            def receipt(tid, decision):
                result = transfer_risk.result(tid, decision, staff)
                if vpa:
                    if not previous:
                        db.execute(
                            "INSERT INTO ledger.upi_receipts(request_id,payer,payee) VALUES(%s,%s,%s)",
                            (idempotency_key, ref.lower() + "@lab", vpa),
                        )
                    result.update(reference=str(idempotency_key), payee=vpa, channel="UPI_SIM")
                return result

            if previous:
                prior_upi = db.execute(
                    "SELECT payee FROM ledger.upi_receipts WHERE request_id=%s", (idempotency_key,)
                ).fetchone()
                if (prior_upi[0] if prior_upi else None) != vpa:
                    raise HTTPException(409, "Payment channel changed")
                return receipt(*previous)
            if body.kind == "transfer":
                if db.execute(
                    "SELECT 1 FROM ledger.transfers WHERE request_id=%s", (idempotency_key,)
                ).fetchone():
                    raise HTTPException(409, "Transfer key already used")
                decision = transfer_risk.assess(
                    db, *args, request.state.browser_changed, request.state.recent_failures
                )
                if decision["action"] == "BLOCKED":
                    transfer_risk.record(db, idempotency_key, *args, None, decision)
                    return receipt(None, decision)
            try:
                tid = post(db, idempotency_key, ids[sender], ids[receiver], body.amount_minor)
            except ValueError:
                raise HTTPException(409, "Conflicting request") from None
            except psycopg.errors.CheckViolation as exc:
                raise HTTPException(409, exc.diag.message_primary) from None
            if body.kind == "transfer":
                transfer_risk.record(db, idempotency_key, *args, tid, decision)
                return receipt(tid, decision)
            return {"transfer_id": tid}

    @router.get("/customers/{ref}/statement")
    def statement(
        request: Request,
        ref: Reference,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        before: Annotated[int, Query(gt=0, le=2**63 - 1)] = 2**63 - 1,
    ):
        with psycopg.connect(dsn, row_factory=dict_row) as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            row = db.execute(
                """SELECT a.id,reference,currency,balance_minor,kyc,frozen,daily_limit,
                 coalesce(spent,0) AS spent_today FROM ledger.accounts a
                 JOIN ledger.customers c ON c.account_id=a.id LEFT JOIN ledger.daily_debits d
                 ON d.account_id=a.id AND day=(now() AT TIME ZONE INTERVAL '+05:30')::date
                 WHERE reference=%s""",
                (ref,),
            ).fetchone()
            if not row:
                raise HTTPException(404, "Unknown customer")
            row["beneficiaries"] = [
                r["reference"]
                for r in db.execute(
                    """SELECT reference FROM ledger.beneficiaries JOIN ledger.accounts ON id=recipient_id
                WHERE owner_id=%s ORDER BY reference""",
                    (row["id"],),
                )
            ]
            staff = request.state.user != ref
            checks = db.execute(
                """SELECT r.created_at,a.reference as recipient,r.amount_minor,r.decision
                FROM ledger.transfer_risk r JOIN ledger.accounts a ON a.id=r.recipient
                WHERE r.sender=%s AND (%s OR r.decision->>'action'='BLOCKED')
                ORDER BY r.created_at DESC LIMIT 10""",
                (row["id"], staff),
            ).fetchall()
            for check in checks:
                check["status"] = check["decision"]["action"]
                if not staff:
                    del check["decision"]
            row["transfer_checks"] = checks
            row["upi"] = db.execute(
                """SELECT u.request_id,u.payer,u.payee,u.created_at,r.amount_minor,
                r.decision->>'action' AS status FROM ledger.upi_receipts u
                JOIN ledger.transfer_risk r USING(request_id)
                WHERE u.payer=%s OR (u.payee=%s AND r.transfer_id IS NOT NULL)
                ORDER BY u.created_at DESC LIMIT 10""",
                (ref.lower() + "@lab", ref.lower() + "@lab"),
            ).fetchall()
            row["alerts"] = db.execute(
                """SELECT p.status,p.created_at,
                p.payload->>'merchant' AS merchant,p.payload->>'amount_minor' AS amount_minor
                FROM ledger.payment_requests p
                WHERE p.payload->>'customer'=%s AND p.status IN ('REVIEW','VERIFY','DECLINE')
                AND NOT EXISTS (SELECT FROM ledger.case_outcomes r WHERE r.payment_id=p.id)
                ORDER BY p.seq DESC LIMIT 10""",
                (ref,),
            ).fetchall()
            row["entries"] = db.execute(
                """SELECT transfer_id,created_at,delta_minor,reference AS counterparty
                FROM ledger.entries e JOIN ledger.transfers t ON t.id=e.transfer_id
                JOIN ledger.accounts a ON a.id=CASE WHEN t.sender=e.account_id THEN t.recipient ELSE t.sender END
                WHERE e.account_id=%s AND transfer_id<%s ORDER BY transfer_id DESC LIMIT %s""",
                (row.pop("id"), before, limit),
            ).fetchall()
            return row
