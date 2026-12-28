import numpy as np
import pytest

pytest.importorskip("catboost")
pytest.importorskip("duckdb")
from scripts.paysim_benchmark import metrics, threshold


def test_threshold_and_cost():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.8, 0.8, 0.7])
    assert threshold(y, scores) == 0.7
    row = metrics(y, scores, 0.8, np.array([1, 10, 3, 25]))
    assert row["tp"] == row["fp"] == row["fn"] == 1
    assert row["scenario_cost"] == 45
    assert row["precision"] == row["recall"] == 0.5
