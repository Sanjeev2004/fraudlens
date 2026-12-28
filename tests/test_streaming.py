import pytest

pytest.importorskip("redis")
from fraud_detection.streaming import Payment, State


def test_committed_and_pending_retries():
    event = Payment(event_id="id", step=9, customer="a", merchant="b", category="shop", cents=55)
    raw = event.model_dump_json()
    state = State()
    valid, rejected, duplicates, pending, step = state.prepare([(0, raw), (1, raw)])
    assert not state.receipts and state.step == -1
    assert not rejected and len(valid) == duplicates == 1
    state.receipts.update(pending)
    state.step = step
    changed = event.model_copy(update={"cents": 56}).model_dump_json()
    late = event.model_copy(update={"event_id": "b", "step": 8}).model_dump_json()
    valid, rejected, duplicates, _, _ = state.prepare([(2, raw), (3, changed), (4, late)])
    assert not valid and duplicates == 1
    assert rejected == [(3, "EVENT_CONFLICT"), (4, "LATE_EVENT")]


@pytest.mark.parametrize(
    "raw",
    [
        None,
        b"bad",
        b'{"event_id":"private"}',
        b'{"event_id":"p","step":1,"customer":"a","merchant":"b","category":"x","cents":20,"fraud":1}',
    ],
)
def test_no_payload_in_dead_letter(raw):
    assert State().prepare([(9, raw)]) == ([], [(9, "INVALID_SCHEMA")], 0, {}, -1)


def test_cold_start():
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    from fraud_detection.decision import Config
    from fraud_detection.streaming import route

    def predict(frame, **kwargs):
        assert frame["relative_amount"].dtype.kind == "f"
        assert frame["relative_amount"].isna().all()
        return np.array([0.0])

    policy = Config.model_validate_json(
        (Path(__file__).resolve().parents[1] / "config/decision_policy.json").read_bytes()
    )
    history = SimpleNamespace(
        batch=lambda events: [
            {
                "category": "food",
                "amount": 10,
                "first_visit": 1,
                "customer_count": 0,
                "relative_amount": None,
            }
        ]
    )
    bundle = {
        "features": ["category", "relative_amount"],
        "categories": ["food"],
        "model": SimpleNamespace(predict=predict),
        "threshold": 0.5,
        "calibrator": SimpleNamespace(predict_proba=lambda x: np.array([[0.9, 0.1]])),
    }
    assert route([(0, ("id", 1, "c", "m", "food", 1000))], history, bundle, policy)[0][0] == "id"
