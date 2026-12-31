"""Explainable, illustrative controls for customer-to-customer INR transfers."""

from fastapi import HTTPException
from psycopg.types.json import Jsonb


def assess(db, sender, recipient, amount, device_changed, recent_failures):
    # Caller holds the wallet request advisory lock. Only committed prior flows count.
    recent, sources, incoming, circular, fresh, model_alert = db.execute(
        """
       WITH incoming AS (
          SELECT t.sender,t.amount_minor FROM ledger.transfers t
          JOIN ledger.customers c ON c.account_id=t.sender
          WHERE t.recipient=%s AND t.created_at>=statement_timestamp()-interval '30 minutes'
       )
       SELECT (SELECT count(*) FROM ledger.transfers WHERE sender=%s
                   AND created_at>=statement_timestamp()-interval '60 seconds'),
              count(DISTINCT sender),coalesce(sum(amount_minor),0),
              EXISTS(SELECT FROM ledger.transfers a JOIN ledger.transfers b
                ON a.recipient=b.sender JOIN ledger.customers c ON c.account_id=b.sender
                WHERE a.sender=%s AND b.recipient=%s AND a.id<b.id
                AND a.created_at>=statement_timestamp()-interval '24 hours'),
              EXISTS(SELECT FROM ledger.beneficiaries WHERE owner_id=%s AND recipient_id=%s
                AND added_at>=statement_timestamp()-interval '1 hour'),
              EXISTS(SELECT FROM ledger.payment_requests p JOIN ledger.accounts a
                ON a.reference=p.payload->>'customer'
                LEFT JOIN ledger.case_outcomes r ON r.payment_id=p.id
                WHERE a.id=%s AND p.created_at>=statement_timestamp()-interval '1 hour'
                AND p.decision->>'model_alert'='true' AND r.outcome IS DISTINCT FROM 'LEGITIMATE')
       FROM incoming
    """,
        (sender, sender, recipient, sender, sender, recipient, sender),
    ).fetchone()
    points = {}
    if fresh:
        points["new_beneficiary"] = 15
    if recent >= 3:
        points["rapid_debits"] = 70
    if sources >= 3 and amount * 100 >= incoming * 80:
        points["rapid_pass_through"] = 70
    if circular:
        points["three_account_cycle"] = 60
    if device_changed:
        points["browser_changed"] = 30
    if recent_failures:
        points["repeated_auth_failures"] = 40
    if model_alert:
        points["recent_merchant_model_alert"] = 30
    score = min(100, sum(points.values()))
    return {
        "policy": "wallet-v1",
        "action": "BLOCKED" if score >= 70 else "POSTED",
        "score": score,
        "points": points,
        "debits_60s": recent,
        "sources_30m": sources,
    }


def prior(db, key, sender, recipient, amount):
    row = db.execute(
        """SELECT sender,recipient,amount_minor,transfer_id,decision
        FROM ledger.transfer_risk WHERE request_id=%s""",
        (key,),
    ).fetchone()
    if not row:
        return None
    if row[:3] != (sender, recipient, amount):
        raise HTTPException(409, "Conflicting request")
    return row[3], row[4]


def record(db, key, sender, recipient, amount, tid, decision):
    db.execute(
        """INSERT INTO ledger.transfer_risk
        (request_id,sender,recipient,amount_minor,transfer_id,decision)
        VALUES (%s,%s,%s,%s,%s,%s)""",
        (key, sender, recipient, amount, tid, Jsonb(decision)),
    )


def result(tid, decision, staff):
    response = {"transfer_id": tid, "status": decision["action"]}
    if staff:
        response["assessment"] = decision
    return response
