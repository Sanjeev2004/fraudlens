import pytest

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("catboost")
pytest.importorskip("optuna")
from scripts.banksim_challenger import FIELDS, history


def test_banksim_history():
    source = """(SELECT 'train' AS split, 'shopping' AS category,0 AS fraud,* FROM
    (VALUES (1,'a','m',10),(1,'a','m',20),(1,'b','m',30),
            (8,'a','n',40),(9,'a','m',50)) t(step,customer,merchant,amount))"""
    with duckdb.connect() as db:
        rows = db.execute(f"""SELECT customer_count,recent_orders,merchant_customers,
        pair_count,first_visit,customer_mean FROM ({history(source)}) ORDER BY amount""").fetchall()
    assert rows[:3] == [(0, 0, 0, 0, 1, None)] * 3
    assert rows[3] == (2, 2, 0, 0, 1, 15)
    assert rows[4][:5] == (3, 1, 2, 2, 0)
    assert rows[4][5] == pytest.approx(70 / 3)
    assert not set(FIELDS) & {"merchant", "customer", "age", "gender", "step", "split", "fraud"}
