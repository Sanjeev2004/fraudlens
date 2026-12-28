"""Point-in-time checks for optional DuckDB preprocessing."""

import pytest

pytest.importorskip("duckdb")
from scripts.features import duckdb, query


def test_history_boundaries():
    source = """(SELECT * FROM (VALUES
    (1,'a','x',10),(1,'a','y',20),(2,'b','x',500),(25,'a','x',0),
    (26,'a','z',30),(27,'a','w',950)) t(step,nameOrig,nameDest,amount)
    CROSS JOIN (SELECT 'train' AS split, 'TRANSFER' AS type, 1 AS isFraud))"""
    sql, fields = query("paysim", source)
    assert not {"target", "split", "isFraud", "tick", "newbalanceOrig"} & set(fields)
    with duckdb.connect() as db:
        rows = db.execute(f"""SELECT tick,recent_count,recent_mean,prior_unique_peers,
            time_since_last,amount_vs_mean FROM ({sql}) ORDER BY tick""").fetchall()
        assert rows[:2] == [(1, 0, None, 0, None, None)] * 2
        assert rows[2] == (2, 0, None, 0, None, None)
        assert rows[3] == (25, 2, 15, 2, 24, 0)
        assert rows[4] == (26, 1, 0, 2, 1, None)


def test_currency_and_bank_isolation():
    source = """(SELECT 'train' AS split,0 AS laundering, 'x' AS from_account,
        'm' AS to_account,'a' AS to_bank,'wire' AS payment_format,10 AS paid,
        payment_currency AS receiving_currency, TIMESTAMP '2022-01-01' + n * INTERVAL 1 SECOND AS event_time,
        from_bank,payment_currency FROM (VALUES (1,'a','USD'),(2,'b','USD'),
        (3,'a','EUR'),(4,'a','USD')) t(n,from_bank,payment_currency))"""
    sql, _ = query("ibm_aml", source)
    with duckdb.connect() as db:
        assert db.execute(f"SELECT prior_count FROM ({sql}) ORDER BY tick").fetchall() == [
            (0,),
            (0,),
            (0,),
            (1,),
        ]
