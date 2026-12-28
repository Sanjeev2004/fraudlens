"""Tests for IEEE-CIS adapter, explainability, calibration, risk tiers, and API endpoints."""

import json

import nbformat
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection.api import app
from fraud_detection.explain import explain_rows, global_feature_importance
from fraud_detection.ieee import (
    IEEE_TARGET,
    engineer_ieee_features,
    finish_ieee_run,
    fit_ieee_model,
    load_ieee_dataset,
    prepare_ieee_run,
    split_ieee_dataset,
    validate_ieee_features,
)
from fraud_detection.prediction import load_artifact, predict_csv, score_frame
from fraud_detection.risk import (
    assign_risk_tier,
    choose_cost_threshold,
    compute_calibration_summary,
    estimate_business_impact,
)


@pytest.fixture
def ieee_dir(tmp_path):
    rng = np.random.default_rng(7)
    n = 400
    tx = pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "TransactionDT": np.sort(rng.integers(0, 86400 * 14, size=n)),
        "TransactionAmt": np.round(rng.lognormal(mean=4.0, sigma=1.1, size=n), 2),
        "ProductCD": rng.choice(["W", "C", "H", "R"], size=n),
        "card1": rng.integers(1000, 9999, size=n).astype(float),
        "card4": rng.choice(["visa", "mastercard"], size=n),
        "card6": rng.choice(["debit", "credit"], size=n),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n),
        "R_emaildomain": rng.choice(["gmail.com", "outlook.com", None], size=n),
        "C1": rng.integers(0, 10, size=n).astype(float),
        "D1": rng.uniform(0, 120, size=n),
        "V1": rng.normal(size=n),
    })
    tx.loc[tx.index[::17], "C1"] = np.nan
    tx.loc[tx.index[::19], "D1"] = np.nan
    # Create an informative fraud signal so models and explanations are meaningful.
    logit = (
        0.9 * (tx["TransactionAmt"] > 200).astype(float)
        + 1.0 * (tx["ProductCD"] == "C").astype(float)
        + 0.8 * tx["V1"]
        - 1.8
    )
    prob = 1 / (1 + np.exp(-logit))
    tx[IEEE_TARGET] = (rng.uniform(size=n) < prob).astype(int)
    # Guarantee enough positives in every chronological slice.
    for slice_start in (0, 200, 280, 340):
        tx.loc[slice_start:slice_start + 7, IEEE_TARGET] = 1
        tx.loc[slice_start + 8:slice_start + 15, IEEE_TARGET] = 0

    ident = pd.DataFrame({
        "TransactionID": tx["TransactionID"].iloc[::2].values,
        "DeviceType": rng.choice(["desktop", "mobile"], size=n // 2),
        "id_01": rng.normal(size=n // 2),
    })
    tx.to_csv(tmp_path / "train_transaction.csv", index=False)
    ident.to_csv(tmp_path / "train_identity.csv", index=False)
    return tmp_path


def test_ieee_load_engineer_and_chronological_split(ieee_dir):
    frame, summary = load_ieee_dataset(ieee_dir)
    assert summary["dataset_type"] == "ieee"
    assert summary["identity_joined"] is True
    assert summary["identity_match_rows"] == 200
    assert "TransactionID" not in frame.columns

    eng = engineer_ieee_features(frame.drop(columns=IEEE_TARGET))
    for col in ("log_amount", "amt_cents", "hour", "hour_sin", "hour_cos",
                "day_of_week", "missing_count", "email_domain_match", "card_missing_count"):
        assert col in eng.columns
    assert (eng["hour"] >= 0).all() and (eng["hour"] < 24).all()

    train, val, test, fit, stopping = split_ieee_dataset(frame, strategy="time")
    assert fit["TransactionDT"].max() <= stopping["TransactionDT"].min()
    assert train["TransactionDT"].max() <= val["TransactionDT"].min()
    assert val["TransactionDT"].max() <= test["TransactionDT"].min()
    assert len(train) + len(val) + len(test) == len(frame)


def test_risk_tiers_calibration_and_cost_threshold():
    assert assign_risk_tier(0.05, 0.5) == "LOW"
    assert assign_risk_tier(0.30, 0.5) == "MEDIUM"
    assert assign_risk_tier(0.55, 0.5) == "HIGH"
    assert assign_risk_tier(0.96, 0.5) == "CRITICAL"

    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    amounts = np.array([20.0, 30.0, 500.0, 1000.0])
    cal = compute_calibration_summary(labels, scores, n_bins=5)
    assert 0 <= cal["brier_score"] < 0.05
    assert len(cal["bins"]) == 5

    threshold, cost = choose_cost_threshold(labels, scores, amounts, fp_cost=10.0)
    assert 0.2 < threshold <= 0.8
    assert cost == pytest.approx(0.0)
    impact = estimate_business_impact(labels, scores, threshold, amounts, fp_cost=10.0)
    assert impact["net_savings_vs_no_model"] == pytest.approx(1500.0)


def test_ieee_full_pipeline_explain_resume_and_api(ieee_dir, tmp_path, monkeypatch):
    output = tmp_path / "ieee_run"
    settings = {
        "jobs": 1, "max_trees": 20, "patience": 5,
        "split_strategy": "time", "calibrate": True, "fp_cost": 10.0,
    }
    state = prepare_ieee_run(ieee_dir, output, **settings)
    fit_ieee_model(state, "logistic_regression")
    resumed = prepare_ieee_run(ieee_dir, output, resume=True, **settings)
    for name in ("logistic_regression", "xgboost", "lightgbm"):
        fit_ieee_model(resumed, name)
    report = finish_ieee_run(resumed)

    assert report["dataset_type"] == "ieee"
    assert report["calibrated"] is True
    assert len(report["test"]) == 3
    assert len(report["feature_importance"]) > 0
    assert (output / "feature_importance.png").is_file()
    assert report["calibration"]["brier_score"] >= 0

    model_path = output / "model.joblib"
    artifact = load_artifact(model_path)
    assert artifact["dataset_type"] == "ieee"

    frame, _ = load_ieee_dataset(ieee_dir)
    sample_df = frame[artifact["features"]].iloc[:3]
    direct = score_frame(artifact, sample_df)
    reasons = explain_rows(artifact["pipeline"], sample_df, top_k=4)
    assert len(reasons) == 3 and len(reasons[0]) == 4
    imp = global_feature_importance(artifact["pipeline"], sample_df, top_k=5)
    assert len(imp) == 5

    # Verify batch CSV prediction handles IEEE-CIS columns and drops isFraud/TransactionID.
    out_csv = tmp_path / "ieee_preds.csv"
    assert predict_csv(model_path, ieee_dir / "train_transaction.csv", out_csv, chunk_size=100) == 400
    assert len(pd.read_csv(out_csv)) == 400

    # Verify FastAPI endpoints for IEEE-CIS artifacts.
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(model_path))
    samples = json.loads((output / "demo_samples.json").read_text(encoding="utf-8"))["examples"]
    payload_rows = [item["transaction"] for item in samples[:2]]
    with TestClient(app) as client:
        schema = client.get("/schema").json()
        assert schema["dataset_type"] == "ieee"
        assert "TransactionDT" in schema["required_features"]

        feat_imp = client.get("/feature-importance")
        assert feat_imp.status_code == 200
        assert len(feat_imp.json()["features"]) > 0

        pred = client.post("/predict", json={"transactions": payload_rows})
        assert pred.status_code == 200
        assert len(pred.json()["predictions"]) == 2

        exp = client.post("/explain?top_k=4", json={"transactions": payload_rows})
        assert exp.status_code == 200
        body = exp.json()
        assert body["predictions"][0]["risk_tier"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert len(body["predictions"][0]["top_reasons"]) == 4

        bad = dict(payload_rows[0])
        bad["unexpected_col"] = 123
        assert client.post("/predict", json={"transactions": [bad]}).status_code == 422

    # Ensure validation rejects negative TransactionAmt.
    bad_df = sample_df.copy()
    bad_df["TransactionAmt"] = -5.0
    with pytest.raises(ValueError, match="nonnegative"):
        validate_ieee_features(bad_df, artifact["features"])
    assert len(direct) == 3


def test_ieee_notebook_is_valid():
    path = "notebooks/train_ieee_fraud.ipynb"
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
