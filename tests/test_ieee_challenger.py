import numpy as np
import pytest

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("catboost")
pytest.importorskip("optuna")
from scripts.ieee_challenger import load


def test_categories_and_missing_email(tmp_path):
    path = tmp_path / "events.parquet"
    with duckdb.connect() as db:
        db.execute(
            """COPY (SELECT 42 AS TransactionID, 1 AS isFraud, 86400 AS TransactionDT,
            2.25 AS TransactionAmt, 'a' AS P_emaildomain, domain AS R_emaildomain, split
            FROM (VALUES ('train','a'),('test','new'),('test',NULL)) t(split,domain))
            TO ? (FORMAT PARQUET)""",
            [str(path)],
        )
    vocab = {}
    a, _, _, fields = load("train", vocab, path)
    b, _, _, _ = load("test", vocab, path)
    assert not set(fields) & {"isFraud", "TransactionID", "TransactionDT", "split"}
    assert vocab["R_emaildomain"] == {"a": 0}
    assert np.isnan(b[:, fields.index("R_emaildomain")]).all()
    assert a[0, fields.index("email_match")] == 1
    assert np.isnan(b[:, fields.index("email_match")]).sum() == 1
    assert a[0, fields.index("amount_fraction")] == 250
