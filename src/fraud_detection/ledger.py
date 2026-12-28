"""Single-currency-per-transfer wallet simulation. Caller owns the connection."""

import hashlib
from pathlib import Path
from uuid import UUID

import psycopg


def migrate(conn):
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(81723001)")
        conn.execute("CREATE SCHEMA IF NOT EXISTS ledger")
        conn.execute("""CREATE TABLE IF NOT EXISTS ledger.migrations(
            version text PRIMARY KEY, checksum text NOT NULL,
            applied_at timestamptz NOT NULL DEFAULT now())""")
        for path in sorted(Path(__file__).with_name("migrations").glob("*.sql")):
            sql = path.read_text(encoding="utf-8")
            digest = hashlib.sha256(sql.encode()).hexdigest()
            previous = conn.execute(
                "SELECT checksum FROM ledger.migrations WHERE version=%s", (path.name,)
            ).fetchone()
            if previous:
                if previous[0] != digest:
                    raise ValueError("Applied migration changed: " + path.name)
                continue
            conn.execute(sql)
            conn.execute(
                "INSERT INTO ledger.migrations(version,checksum) VALUES(%s,%s)", (path.name, digest)
            )


def account(conn, reference, currency="INR", kind="wallet"):
    return conn.execute(
        """INSERT INTO ledger.accounts(reference,currency,kind)
        VALUES(%s,%s,%s) RETURNING id""",
        (reference, currency, kind),
    ).fetchone()[0]


def post(
    conn: psycopg.Connection,
    request_id: UUID,
    sender: int,
    recipient: int,
    amount_minor: int,
    currency: str = "INR",
    *,
    reversal_of: int | None = None,
) -> int:
    if type(amount_minor) is not int or not 0 < amount_minor < 2**63:
        raise ValueError("Expected positive integer minor units")
    payload = (sender, recipient, amount_minor, currency, reversal_of)
    with conn.transaction():
        inserted = conn.execute(
            """INSERT INTO ledger.transfers
            (request_id,sender,recipient,amount_minor,currency,reversal_of)
            VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT(request_id) DO NOTHING RETURNING id""",
            (request_id, *payload),
        ).fetchone()
        if inserted:
            return inserted[0]
        old = conn.execute(
            """SELECT id,sender,recipient,amount_minor,currency,reversal_of
            FROM ledger.transfers WHERE request_id=%s""",
            (request_id,),
        ).fetchone()
        if not old or old[1:] != payload:
            raise ValueError("Request ID reused with different transfer details")
        return old[0]


def reverse(conn, request_id, transfer_id):
    with conn.transaction():
        row = conn.execute(
            """SELECT recipient,sender,amount_minor,currency FROM ledger.transfers
            WHERE id=%s AND reversal_of IS NULL""",
            (transfer_id,),
        ).fetchone()
        if not row:
            raise ValueError("Original transfer required")
        return post(conn, request_id, *row, reversal_of=transfer_id)


def reconcile(conn):
    return conn.execute("""SELECT id,currency,balance_minor,computed_minor,difference_minor
        FROM ledger.reconciliation WHERE difference_minor<>0 ORDER BY id""").fetchall()
