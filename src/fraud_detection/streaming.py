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


def route(valid, history, bundle, policy):
    if not valid:
        return []
    frame = pd.DataFrame(history.batch([event for _, event in valid]))
    # Early batches can have no previous observations for any entity.
    frame = frame.astype({col: "float64" for col in frame if col != "category"})
    x = frame[bundle["features"]].copy()
    x["category"] = pd.Categorical(x.category, categories=bundle["categories"])
    raw = bundle["model"].predict(x, raw_score=True, num_threads=2)
    scores = bundle["calibrator"].predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]
    result = decide(
        policy, "banksim", frame[sorted(ALLOWED["banksim"])], scores, bundle["threshold"]
    )
    return [
        (
            event[0],
            json.dumps(
                dict(
                    row,
                    event_id=event[0],
                    source_offset=offset,
                    policy=policy.version,
                    threshold=bundle["threshold"],
                ),
                allow_nan=False,
            ),
        )
        for (offset, event), row in zip(valid, result.to_dict("records"), strict=True)
    ]
