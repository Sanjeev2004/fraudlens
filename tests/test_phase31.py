import numpy as np
import pytest

from scripts.phase31 import engineering, evaluate, metrics, validate


def test_confusion():
    m = metrics(100, 10, 8, 12)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (8, 4, 86, 2)
    assert m["f1"] == pytest.approx(16 / 22)
    assert metrics(10, 1, 0, 0)["precision"] is None
    with pytest.raises(ValueError):
        metrics(10, 9, 1, 4)


def test_prevented_amount_excludes_false_positives_and_misses():
    scenario = {"prevented_fraction": 0.5, "per_alert": 2, "per_false_alert": 5}
    m = evaluate(
        np.array([True, False, True]),
        np.array([100, 500, 200]),
        np.array([True, True, False]),
        scenario,
    )
    assert m["operating_cost"] == 9
    assert m["net_vs_no_alerts"] == 41


@pytest.mark.parametrize("value", [-1, 1.1, float("nan")])
def test_invalid_rate(value):
    with pytest.raises(ValueError):
        validate({"prevented_fraction": value})


def test_benchmark_guards():
    p = {
        "unique_load_payments": 2,
        "post_attempts": 4,
        "concurrency": 2,
        "submission": {"p95_ms": 30},
        "attempts_per_second": 10,
        "cached_status": {"p50_ms": 5},
        "cold_status": {"p50_ms": 10},
    }
    k = {
        "inputs": 4,
        "committed_offset": 4,
        "unique_decisions": 2,
        "ignored_duplicates": 1,
        "dead_letters": {"invalid": 1},
        "batches": [{"rows": 4}],
    }
    assert engineering(p, p, k, {}, {})["cache_p50_reduction"] == 0.5
    with pytest.raises(ValueError, match="workloads"):
        engineering(p, dict(p, concurrency=3), k, {}, {})
    with pytest.raises(ValueError, match="Unaccounted"):
        engineering(p, p, dict(k, unique_decisions=1), {}, {})
