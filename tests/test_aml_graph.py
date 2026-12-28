import pytest

duckdb = pytest.importorskip("duckdb")
from scripts.aml_graph import graph


def test_graph_ties_currency_self_and_reverse():
    source = """(SELECT TIMESTAMP '2022-01-01'+h*INTERVAL 1 HOUR event_time,
        'bank' from_bank,'bank' to_bank,a from_account,b to_account,amt paid,
        c payment_currency,c receiving_currency,'wire' payment_format,
        'train' split,0 laundering FROM (VALUES
        (0,'A','B',10,'USD'),(0,'B','A',20,'USD'),(0,'C','B',40,'USD'),
        (1,'A','B',30,'EUR'),(1,'A','A',60,'USD'),
        (24,'B','A',50,'USD'),(49,'A','B',70,'USD')) t(h,a,b,amt,c))"""
    with duckdb.connect() as db:
        query = graph(db, source)
        rows = db.execute(f"""SELECT amount,fan_in,fan_out,reciprocal_24h,typical,pair_count
            FROM ({query}) ORDER BY amount""").fetchall()
    assert rows == [
        (10, 0, 0, 0, None, 0),
        (20, 0, 0, 0, None, 0),
        (30, 2, 1, 1, None, 1),
        (40, 0, 0, 0, None, 0),
        (50, 1, 1, 1, 20, 1),
        (60, 1, 1, 0, 10, 0),
        (70, 0, 0, 0, None, 2),
    ]
