import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("redis")
from redis.exceptions import ResponseError

from fraud_detection.online import BankHistory
from scripts.local_redis import server


@pytest.fixture(scope="module")
def client():
    with server() as connection:
        yield connection


def test_retry_and_late(client):
    store = BankHistory(client)
    event = ("a", 1, "c", "m", "food", 200)
    initial = store.observe(event)
    store.observe(("b", 3, "c", "m", "food", 300))
    assert store.observe(event) == initial
    with pytest.raises(ResponseError, match="EVENT_CONFLICT"):
        store.observe((*event[:-1], 500))
    with pytest.raises(ResponseError, match="LATE_EVENT"):
        store.observe(("late", 2, "new", "m", "food", 100))
    next_row = store.observe(("d", 4, "new", "m", "food", 400))
    assert next_row["customer_count"] == 0
    assert next_row["merchant_count"] == 2


def test_concurrency(client):
    store = BankHistory(client)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(
            pool.map(store.observe, [(str(i % 10), 3, "c", "m", "k", 100) for i in range(40)])
        )
    assert all(r["first_visit"] == 1 and r["customer_count"] == 0 for r in rows)
    latest = store.observe(("x", 10, "c", "m", "k", 100))
    assert latest["merchant_customers"] == 1
    assert latest["pair_count"] == latest["recent_orders"] == 10
    assert latest["recent_spend"] == 10
    after = store.observe(("y", 11, "c", "m", "k", 200))
    assert after["recent_orders"] == 1
    assert after["pair_count"] == 11


def test_expiry(client):
    history = BankHistory(client, ttl=2)
    event = ("e", 1, "c", "m", "k", 100)
    history.observe(event)
    keys = list(client.scan_iter(history.prefix + "*"))
    assert len(keys) == 5
    time.sleep(2.1)
    assert not client.exists(*keys)
    with pytest.raises(ResponseError, match="SESSION_EXPIRED"):
        history.observe(event)
