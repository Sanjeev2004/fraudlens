"""HTTP inference service. Load the trusted model artifact once at startup."""

import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.data import FEATURES
from fraud_detection.explain import explain_rows
from fraud_detection.ieee import IEEE_REQUIRED, validate_ieee_features
from fraud_detection.prediction import load_artifact, score_frame
from fraud_detection.review import DecisionInput, record_decision, router
from fraud_detection.risk import assign_risk_tiers


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.environ.get("FRAUD_MODEL_PATH", "artifacts/model.joblib")
    try:
        app.state.artifact = load_artifact(path)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Fraud model artifact is missing. Set FRAUD_MODEL_PATH to an existing "
            "trusted artifact (default: artifacts/model.joblib)."
        ) from exc
    app.state.report = None
    app.state.examples = {"examples": []}
    for filename, attribute in [("report.json", "report"), ("demo_samples.json", "examples")]:
        candidate = Path(path).with_name(filename)
        if candidate.exists():
            content = json.loads(candidate.read_text(encoding="utf-8"))
            if content.get("version") == app.state.artifact["version"]:
                setattr(app.state, attribute, content)
    yield
    del app.state.artifact


app = FastAPI(
    title="FraudLens",
    description="Credit-card fraud detection API and interactive dashboard (ULB & IEEE-CIS).",
    lifespan=lifespan,
)


@router.post("/decisions")
def decide(body: DecisionInput, request: Request):
    artifact = request.app.state.artifact

    def evaluate():
        frame = _rows_to_frame([body.transaction], artifact)
        return float(score_frame(artifact, frame)["fraud_score"].iloc[0])

    try:
        return record_decision(body, artifact, evaluate)
    except (ValueError, OverflowError):
        return _invalid_payload_response()


app.include_router(router)


def _validate_ulb_rows(rows: list[dict[str, Any]]) -> None:
    expected = set(FEATURES)
    for row in rows:
        if not isinstance(row, dict) or set(row) != expected:
            raise ValueError("Each transaction must contain exactly the model features")
        for name, value in row.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Features must be finite numbers")  # noqa: TRY004
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError("Features must be finite numbers")
            if name in ("Time", "Amount") and value < 0:
                raise ValueError("Time and Amount must be nonnegative")


def _validate_ieee_rows(rows: list[dict[str, Any]], expected_features: list[str]) -> None:
    expected = set(expected_features)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each transaction must be a JSON object")  # noqa: TRY004
        if set(row) - expected:
            raise ValueError("Unexpected columns in IEEE-CIS transaction")
        for req in IEEE_REQUIRED:
            if req not in row:
                raise ValueError(f"Missing required feature: {req}")
            val = row[req]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{req} must be a finite number")  # noqa: TRY004
            try:
                finite = math.isfinite(val)
            except OverflowError:
                finite = False
            if not finite or val < 0:
                raise ValueError(f"{req} must be finite and nonnegative")
        for val in row.values():
            if val is None or isinstance(val, str):
                continue
            if isinstance(val, bool):
                raise ValueError("Boolean feature values are not allowed")  # noqa: TRY004
            if isinstance(val, (int, float)):
                try:
                    finite = math.isfinite(val)
                except OverflowError:
                    finite = False
                if not finite:
                    raise ValueError("Numeric features must be finite")


def _rows_to_frame(rows: list[dict[str, Any]], artifact: dict) -> pd.DataFrame:
    dataset_type = artifact.get("dataset_type", "ulb")
    if dataset_type == "ieee":
        _validate_ieee_rows(rows, artifact["features"])
        return validate_ieee_features(pd.DataFrame(rows), artifact["features"])
    _validate_ulb_rows(rows)
    return pd.DataFrame(rows, columns=FEATURES)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")


@app.get("/metrics")
def metrics(request: Request):
    report = request.app.state.report
    if report is None:
        return JSONResponse(status_code=404, content={"detail": "No matching evaluation report."})
    return report


@app.get("/schema")
def schema(request: Request):
    artifact = request.app.state.artifact
    return {
        "dataset_type": artifact.get("dataset_type", "ulb"),
        "model_name": artifact["model_name"],
        "model_version": artifact["version"],
        "threshold": artifact["threshold"],
        "cost_optimal_threshold": artifact.get("cost_optimal_threshold"),
        "features": artifact["features"],
        "required_features": list(IEEE_REQUIRED) if artifact.get("dataset_type") == "ieee" else FEATURES,
    }


@app.get("/feature-importance")
def feature_importance(request: Request):
    report = request.app.state.report
    if report is None:
        return JSONResponse(status_code=404, content={"detail": "No matching evaluation report."})
    return {
        "model_name": report.get("selected_model"),
        "model_version": report.get("version"),
        "features": report.get("feature_importance", []),
    }


@app.get("/examples")
def examples(request: Request):
    return request.app.state.examples


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transactions: list[dict[str, Any]] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    fraud_score: float
    is_fraud: bool


class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    predictions: list[Prediction]


class FeatureDriver(BaseModel):
    feature: str
    value: Any = None
    contribution: float
    direction: str


class ExplainedPrediction(BaseModel):
    fraud_score: float
    is_fraud: bool
    risk_tier: str
    top_reasons: list[FeatureDriver]


class ExplainResponse(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    predictions: list[ExplainedPrediction]


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Pydantic's default errors include the input, which can contain financial data.
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request: provide 1-1000 valid transactions matching "
                 "the loaded model schema with finite numeric values."},
    )


def _invalid_payload_response():
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request: provide transactions matching the loaded model "
                 "schema with finite numeric values and nonnegative time/amount fields."},
    )


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.artifact["version"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(body: PredictionRequest, request: Request):
    artifact = request.app.state.artifact
    try:
        frame = _rows_to_frame(body.transactions, artifact)
    except ValueError:
        return _invalid_payload_response()
    scores = score_frame(artifact, frame)
    return {
        "model_name": artifact["model_name"],
        "model_version": artifact["version"],
        "threshold": artifact["threshold"],
        "predictions": scores[["fraud_score", "is_fraud"]].to_dict(orient="records"),
    }


@app.post("/explain", response_model=ExplainResponse)
def explain(
    body: PredictionRequest,
    request: Request,
    top_k: int = Query(default=5, ge=1, le=20),
):
    if len(body.transactions) > 50:
        return JSONResponse(
            status_code=422,
            content={"detail": "Explain endpoint supports up to 50 transactions per request."},
        )
    artifact = request.app.state.artifact
    try:
        frame = _rows_to_frame(body.transactions, artifact)
    except ValueError:
        return _invalid_payload_response()
    scores = score_frame(artifact, frame)
    tiers = assign_risk_tiers(scores["fraud_score"].to_numpy(), artifact["threshold"])
    try:
        reasons = explain_rows(artifact["pipeline"], frame, top_k=top_k)
    except ValueError:
        reasons = [[] for _ in range(len(frame))]
    return {
        "model_name": artifact["model_name"],
        "model_version": artifact["version"],
        "threshold": artifact["threshold"],
        "predictions": [
            {
                "fraud_score": float(row.fraud_score),
                "is_fraud": bool(row.is_fraud),
                "risk_tier": tier,
                "top_reasons": drivers,
            }
            for row, tier, drivers in zip(scores.itertuples(), tiers, reasons)
        ],
    }
