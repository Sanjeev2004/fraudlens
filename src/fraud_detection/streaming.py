"""Ordered BankSim microbatches for the local Kafka lab."""

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fraud_detection.decision import ALLOWED, decide
from fraud_detection.online import fingerprint


class Payment(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_min_length=1, str_max_length=128)
    event_id: str
    step: int = Field(ge=0, lt=2**31)
    customer: str
    merchant: str
    category: str
    cents: int = Field(ge=0, lt=2**46)

    def event(self):
        return (self.event_id, self.step, self.customer, self.merchant, self.category, self.cents)


@dataclass
class State:
    receipts: dict = field(default_factory=dict)
    step: int = -1

    def prepare(self, records):
        pending = {}
        valid = []
        rejected = []
        duplicates = 0
        latest = self.step
        for offset, raw in records:
            try:
                payment = Payment.model_validate_json(raw or b"")
            except ValidationError:
                rejected.append((offset, "INVALID_SCHEMA"))
                continue
            event = payment.event()
            digest = fingerprint(event)
            previous = pending.get(event[0], self.receipts.get(event[0]))
            if previous is not None:
                if previous == digest:
                    duplicates += 1
                else:
                    rejected.append((offset, "EVENT_CONFLICT"))
            elif payment.step < latest:
                rejected.append((offset, "LATE_EVENT"))
            else:
                latest = payment.step
                pending[event[0]] = digest
                valid.append((offset, event))
        return valid, rejected, duplicates, pending, latest


def route(valid, history, bundle, policy, version=None):
    if not valid:
        return []
    frame = pd.DataFrame(history.batch([event for _, event in valid]))
    # Early batches can have no previous observations for any entity.
    frame = frame.astype({col: "float64" for col in frame if col != "category"})
    x = frame[bundle["features"]].copy()
    x["category"] = pd.Categorical(x.category, categories=bundle["categories"])
    raw = bundle["model"].predict(x, raw_score=True, num_threads=2)
    scores = bundle["calibrator"].predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]
    threshold = bundle["threshold"]
    explanations = [{} for _ in valid]
    if version:
        from scipy.special import expit

        candidate = bundle.get("compact")
        alternate = None
        if candidate:
            compact_raw = bundle["model"].predict(
                x, raw_score=True, num_iteration=candidate["trees"], num_threads=2
            )
            alternate = expit(candidate["coef"] * compact_raw + candidate["bias"])
        iterations = -1
        if version == "compact":
            if not candidate:
                raise RuntimeError("Candidate artifact mismatch")
            scores, alternate = alternate, scores
            raw = compact_raw
            iterations = candidate["trees"]
            threshold = candidate["threshold"]
        contrib = bundle["model"].predict(
            x, pred_contrib=True, num_iteration=iterations, num_threads=2
        )
        if not np.allclose(contrib.sum(axis=1), raw):
            raise RuntimeError("Tree contributions do not reconcile")
        for i, values in enumerate(contrib):
            explanations[i] = {
                "version": version,
                "sha256": bundle["digest"],
                "shadow_score": float(alternate[i]) if alternate is not None else None,
                "margin": float(raw[i]),
                "base": float(values[-1]),
                "shap": dict(zip(bundle["features"], values[:-1].tolist(), strict=True)),
            }
    result = decide(policy, "banksim", frame[sorted(ALLOWED["banksim"])], scores, threshold)
    return [
        (
            event[0],
            json.dumps(
                dict(
                    row,
                    event_id=event[0],
                    source_offset=offset,
                    policy=policy.version,
                    threshold=threshold,
                    **explanation,
                ),
                allow_nan=False,
            ),
        )
        for (offset, event), row, explanation in zip(
            valid, result.to_dict("records"), explanations, strict=True
        )
    ]
