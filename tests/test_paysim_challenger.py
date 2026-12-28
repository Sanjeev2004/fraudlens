import pytest

pytest.importorskip("duckdb")
pytest.importorskip("catboost")
pytest.importorskip("optuna")
from scripts.paysim_challenger import COLS, duckdb, feature_sql


def test_prior_only_destination_history():
    source = """(SELECT 'train' AS split, 'TRANSFER' AS type, 0 AS isFraud,
    10 AS oldbalanceOrg, * FROM (VALUES
    (1,'A','D',10),(1,'B','D',20),(2,'A','D',40),(26,'C','D',30)
    ) t(step,nameOrig,nameDest,amount))"""
    with duckdb.connect() as db:
        result = db.execute(f"""SELECT dest_count, dest_unique_senders, dest_count_24,
            dest_mean_24, sender_count, exact_debit FROM ({feature_sql(source)})
            ORDER BY step,amount""").fetchall()
    assert result == [
        (0, 0, 0, None, 0, 1),
        (0, 0, 0, None, 0, 0),
        (2, 2, 2, 15, 1, 0),
        (3, 2, 1, 40, 0, 0),
    ]
    assert not set(COLS).intersection({"target", "step", "split", "isFraud", "newbalanceOrig"})
