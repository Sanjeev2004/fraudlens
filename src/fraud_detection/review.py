"""Single-operator local fraud review workflow."""

import hashlib
import json
import os
import secrets
import sqlite3
from contextlib import closing, contextmanager
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict


def authorize(x_review_key: str = Header(default="")):
    key = os.getenv("FRAUD_REVIEW_KEY")
    if not key:
        raise HTTPException(503, "Review service disabled")
    if not secrets.compare_digest(key.encode(), x_review_key.encode()):
        raise HTTPException(401, "Invalid review key")


router = APIRouter(prefix="/v1", dependencies=[Depends(authorize)])


class DecisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction_id: UUID
    transaction: dict[str, Any]


class Resolution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Literal["fraud", "legitimate", "inconclusive"]


@contextmanager
def database():
    path = os.getenv("FRAUD_REVIEW_DB", "fraud-review.sqlite3")
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS decisions (
                id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                decision TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS resolutions (
                id TEXT PRIMARY KEY, outcome TEXT NOT NULL,
                resolved_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        yield db


def record_decision(body, artifact, evaluate):
    identifier = str(body.transaction_id)
    payload = json.dumps(body.transaction, sort_keys=True, allow_nan=False)
    fingerprint = hashlib.sha256(payload.encode()).hexdigest()
    with database() as db:
        # Serialize local writers so concurrent retries cannot score twice.
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute("SELECT * FROM decisions WHERE id=?", (identifier,)).fetchone()
        if prior:
            if prior["fingerprint"] != fingerprint:
                raise HTTPException(409, "Transaction ID already used for different input")
            return json.loads(prior["decision"])
        score = evaluate()
        threshold = float(artifact["threshold"])
        if not 0 <= score <= 1 or not 0 <= threshold <= 1:
            raise HTTPException(503, "Invalid model output")
        flagged = score >= threshold
        result = {
            "transaction_id": identifier,
            "model_version": artifact["version"],
            "model_name": artifact["model_name"],
            "policy_version": "threshold-v1",
            "threshold": threshold,
            "fraud_score": score,
            "action": "review" if flagged else "pass",
            "reason": "threshold_met" if flagged else "below_threshold",
        }
        db.execute(
            "INSERT INTO decisions(id,fingerprint,decision) VALUES(?,?,?)",
            (identifier, fingerprint, json.dumps(result)),
        )
        return result


@router.get("/reviews")
def reviews(limit: int = Query(50, ge=1, le=200)):
    with database() as db:
        rows = db.execute("""
            SELECT decision, created_at FROM decisions LEFT JOIN resolutions USING(id)
            WHERE outcome IS NULL AND json_extract(decision,'$.action')='review'
            ORDER BY json_extract(decision,'$.fraud_score') DESC, decisions.rowid LIMIT ?
        """, (limit,))
        return [dict(json.loads(row["decision"]), created_at=row["created_at"]) for row in rows]


@router.post("/reviews/{transaction_id}")
def resolve(transaction_id: UUID, body: Resolution):
    identifier = str(transaction_id)
    with database() as db:
        db.execute("""
            INSERT INTO resolutions(id,outcome)
            SELECT id, ? FROM decisions WHERE id=? AND json_extract(decision,'$.action')='review'
            ON CONFLICT(id) DO NOTHING
        """, (body.outcome, identifier))
        row = db.execute("SELECT * FROM resolutions WHERE id=?", (identifier,)).fetchone()
        if not row:
            raise HTTPException(404, "No review for this transaction")
        if row["outcome"] != body.outcome:
            raise HTTPException(409, "Review already resolved")
        return dict(row)
