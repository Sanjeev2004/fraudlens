from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("pgserver")
from fraud_detection.ledger import account, migrate, post, reconcile, reverse
from fraud_detection.transfer_risk import assess
from scripts.local_pg import cluster


@pytest.fixture(scope="module")
def database():
    with cluster() as dsn, psycopg.connect(dsn, autocommit=True) as conn:
        migrate(conn)
        migrate(conn)
        assert conn.execute(
            "SELECT version FROM ledger.migrations ORDER BY version"
        ).fetchall() == [
            ("001_ledger.sql",),
            ("002_payments.sql",),
            ("003_reviews.sql",),
            ("004_banking.sql",),
            ("005_beneficiaries.sql",),
            ("006_transfer_risk.sql",),
            ("007_compliance.sql",),
            ("008_payment_indexes.sql",),
            ("009_operations.sql",),
            ("010_loans.sql",),
        ]
        yield dsn, conn


@pytest.fixture
def wallets(database):
    _, conn = database
    source = account(conn, str(uuid4()), kind="clearing")
    a, b = [account(conn, str(uuid4())) for _ in range(2)]
    post(conn, uuid4(), source, a, 10000)
    yield a, b
    assert reconcile(conn) == []
    assert (
        conn.execute("""SELECT transfer_id FROM ledger.entries GROUP BY transfer_id
        HAVING count(*)<>2 OR sum(delta_minor)<>0""").fetchall()
        == []
    )


def balance(conn, key):
    return conn.execute("SELECT balance_minor FROM ledger.accounts WHERE id=%s", (key,)).fetchone()[
        0
    ]


def test_network_risk(database):
    _, db = database
    with db.transaction(force_rollback=True):
        clearing = account(db, "seed", kind="clearing")
        a, b, c, d, e = [account(db, f"C{i}") for i in range(5)]
        for aid in (a, b, c, d, e):
            db.execute(
                "INSERT INTO ledger.customers(account_id,kyc) VALUES (%s,'VERIFIED')", (aid,)
            )
            post(db, uuid4(), clearing, aid, 500)
        assert assess(db, a, b, 100, False, False)["score"] == 0
        assert assess(db, a, b, 100, True, True)["action"] == "BLOCKED"
        for aid in (a, b, c):
            post(db, uuid4(), aid, d, 100)
        assert "rapid_pass_through" in assess(db, d, e, 240, False, False)["points"]
        assert "rapid_pass_through" not in assess(db, d, e, 239, False, False)["points"]
        post(db, uuid4(), d, e, 100)
        db.execute("INSERT INTO ledger.beneficiaries(owner_id,recipient_id) VALUES (%s,%s)", (e, a))
        cycle = assess(db, e, a, 10, False, False)
        assert cycle["score"] == 75 and cycle["action"] == "BLOCKED"
        db.execute(
            """INSERT INTO ledger.payment_requests(id,payload,status,decision)
          VALUES (%s,'{"customer":"C0"}','REVIEW','{"model_alert":true}')""",
            (uuid4(),),
        )
        assert assess(db, a, e, 10, False, False)["points"] == {"recent_merchant_model_alert": 30}


def test_retry_and_reversal(database, wallets):
    _, c = database
    a, b = wallets
    key = uuid4()
    transfer = post(c, key, a, b, 3000)
    assert post(c, key, a, b, 3000) == transfer
    with pytest.raises(ValueError):
        post(c, key, a, b, 3001)
    assert balance(c, a) == 7000
    rev = uuid4()
    assert reverse(c, rev, transfer) == reverse(c, rev, transfer)
    assert balance(c, a) == 10000
    with pytest.raises(psycopg.errors.UniqueViolation):
        reverse(c, uuid4(), transfer)
    with pytest.raises(psycopg.errors.CheckViolation):
        c.execute("UPDATE ledger.transfers SET amount_minor=10 WHERE id=%s", (transfer,))


def test_atomicity(database, wallets):
    _, c = database
    a, b = wallets
    with pytest.raises(psycopg.errors.CheckViolation):
        post(c, uuid4(), a, b, 10001)
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        post(c, uuid4(), a, account(c, str(uuid4()), "USD"), 100)
    with pytest.raises(psycopg.errors.CheckViolation):
        post(c, uuid4(), a, a, 1)
    for invalid in (0, -1, 1.2, True, 2**63):
        with pytest.raises(ValueError):
            post(c, uuid4(), a, b, invalid)
    with pytest.raises(RuntimeError), c.transaction():
        post(c, uuid4(), a, b, 2000)
        raise RuntimeError("rollback")
    assert (balance(c, a), balance(c, b)) == (10000, 0)


def test_reconcile_drift(database, wallets):
    _, c = database
    a, _ = wallets
    with c.transaction(force_rollback=True):
        c.execute("UPDATE ledger.accounts SET balance_minor=9999 WHERE id=%s", (a,))
        assert reconcile(c) == [(a, "INR", 9999, 10000, -1)]


@pytest.mark.parametrize("mode", ["retry", "overspend", "opposite"])
def test_concurrent(database, wallets, mode):
    dsn, c = database
    a, b = wallets
    if mode == "opposite":
        post(c, uuid4(), a, b, 5000)
    key = uuid4()
    barrier = Barrier(6, timeout=30)

    def worker(i):
        with psycopg.connect(dsn, autocommit=True) as session:
            session.execute("SET statement_timeout='15s'")
            barrier.wait()
            try:
                if mode == "opposite":
                    return post(session, uuid4(), *(wallets if i % 2 else (b, a)), 100)
                return post(session, key if mode == "retry" else uuid4(), a, b, 6000)
            except psycopg.errors.CheckViolation:
                return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(6)))
    if mode == "opposite":
        assert None not in results and len(set(results)) == 6
        assert balance(c, a) == 5000
    else:
        assert results.count(None) == (0 if mode == "retry" else 5)
        assert len(set(results) - {None}) == 1
        assert (balance(c, a), balance(c, b)) == (4000, 6000)


@pytest.mark.parametrize("action", ["APPROVE", "VERIFY", "REVIEW", "DECLINE"])
def test_payment_settlement(database, action):
    pytest.importorskip("confluent_kafka")
    pytest.importorskip("redis")
    from fraud_detection.payments import Request, reserve, settle

    _, db = database
    with db.transaction(force_rollback=True):
        clearing = account(db, "fund", kind="clearing")
        a = account(db, "C1")
        b = account(db, "M1")
        post(db, uuid4(), clearing, a, 1000)
        key = uuid4()
        body = Request(customer="C1", merchant="M1", amount_minor=100, step=1, category="test")
        assert reserve(db, key, body)["status"] == "PENDING"
        response = settle(db, key, {"action": action})
        assert response == settle(db, key, {"action": "APPROVE"})
        expected = 100 if action == "APPROVE" else 0
        assert balance(db, a) == 1000 - expected and balance(db, b) == expected
        assert response["status"] == ("POSTED" if expected else action)
        assert not reconcile(db)
