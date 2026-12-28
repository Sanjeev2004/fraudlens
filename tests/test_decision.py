from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.decision import Config, decide


@pytest.fixture
def cfg():
    path = Path(__file__).resolve().parents[1] / "config/decision_policy_v1.json"
    return Config.model_validate_json(path.read_bytes())


def test_overlap_and_precedence(cfg):
    frame = pd.DataFrame(
        {
            "amount": [1000000] * 4,
            "dest_count_24": [19, 20, 20, 20],
            "op_TRANSFER": [1] * 4,
            "exact_debit": [1, 1, 0, 1],
        }
    )
    out = decide(cfg, "paysim", frame, [0.1, 0.2, 0.98, 0.995], 0.98)
    assert out.action.tolist() == ["VERIFY", "REVIEW", "REVIEW", "DECLINE"]
    assert (
        out.reasons.iloc[-1]
        == "MODEL_THRESHOLD|AMOUNT_LIMIT|DESTINATION_BURST|HIGH_SCORE_DRAIN_TRANSFER"
    )
    assert decide(cfg, "paysim", frame, [0.995] * 4, 0.999).action.iloc[-1] == "REVIEW"


def test_missing_history_does_not_trigger(cfg):
    frame = pd.DataFrame(
        {
            "amount": [250],
            "first_visit": [0],
            "customer_count": [10],
            "relative_amount": [float("nan")],
        }
    )
    out = decide(cfg, "banksim", frame, [0.1], 0.4)
    assert out.action.iloc[0] == "APPROVE"
    assert out.reasons.iloc[0] == "NO_TRIGGER"


def test_aml_monitor_or_review(cfg):
    frame = pd.DataFrame(
        {
            "fan_in": [0, 0, 10],
            "fan_out": [0] * 3,
            "in_1h": [0, 0, 5],
            "out_1h": [0] * 3,
            "reciprocal_24h": [0, 1, 0],
        }
    )
    assert decide(cfg, "ibm_aml", frame, [0.01] * 3, 0.5).action.tolist() == [
        "MONITOR",
        "REVIEW",
        "REVIEW",
    ]
    raw = cfg.model_dump()
    raw["policies"]["ibm_aml"]["rules"][0]["action"] = "VERIFY"
    with pytest.raises(ValueError):
        Config.model_validate(raw)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -1, 1.01])
def test_bad_scores(cfg, score):
    with pytest.raises(ValueError):
        decide(cfg, "ieee_cis", pd.DataFrame({"TransactionAmt": [10]}), [score], 0.4)


def test_input_restrictions(cfg):
    for key in ["target", "newbalanceOrig", "split"]:
        with pytest.raises(ValueError):
            decide(cfg, "ieee_cis", pd.DataFrame({key: [1]}), [0.1], 0.5)
    with pytest.raises(ValueError):
        decide(cfg, "ieee_cis", pd.DataFrame(index=[0]), [0.1], 0.5)


def test_shadow_only_and_active_overlap():
    path = Path(__file__).resolve().parents[1] / "config/decision_policy.json"
    cfg = Config.model_validate_json(path.read_bytes())
    frame = pd.DataFrame(
        {
            "fan_in": [10, 10],
            "fan_out": [0, 0],
            "in_1h": [5, 5],
            "out_1h": [0, 0],
            "reciprocal_24h": [0, 1],
        }
    )
    out = decide(cfg, "ibm_aml", frame, [0.01, 0.01], 0.5)
    assert out.action.tolist() == ["MONITOR", "REVIEW"]
    assert out.shadow_matches.tolist() == ["RAPID_FAN_IN"] * 2
    assert out.reasons.tolist() == ["NO_TRIGGER", "RECIPROCAL_TRANSFER"]
