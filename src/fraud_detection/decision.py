"""Offline, deterministic routing. No payment or account side effects."""

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

ALLOWED = {
    "paysim": {"amount", "dest_count_24", "exact_debit", "op_TRANSFER"},
    "banksim": {"amount", "customer_count", "relative_amount", "first_visit"},
    "ieee_cis": {"TransactionAmt"},
    "ibm_aml": {"fan_in", "fan_out", "in_1h", "out_1h", "reciprocal_24h"},
}
ACTIONS = ("APPROVE", "VERIFY", "REVIEW", "DECLINE")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Rule(Strict):
    shadow: bool = False
    code: str = Field(pattern=r"^[A-Z][A-Z0-9_]*$")
    action: Literal["VERIFY", "REVIEW", "DECLINE"]
    minimum: dict[str, float] = Field(min_length=1)


class Policy(Strict):
    rules: list[Rule]


class Config(Strict):
    version: str = Field(min_length=1)
    policies: dict[str, Policy]

    @model_validator(mode="after")
    def check(self):
        if self.policies.keys() != ALLOWED.keys():
            raise ValueError("Expected one policy per dataset")
        for name, policy in self.policies.items():
            seen = {"MODEL_THRESHOLD", "NO_TRIGGER"}
            for rule in policy.rules:
                if rule.code in seen or rule.minimum.keys() - (ALLOWED[name] | {"score"}):
                    raise ValueError("Duplicate or reserved reason, or unknown feature")
                seen.add(rule.code)
                if min(rule.minimum.values()) < 0 or rule.minimum.get("score", 0) > 1:
                    raise ValueError("Invalid minimum")
                if name == "ibm_aml" and rule.action != "REVIEW":
                    raise ValueError("AML rules can only refer for review")
                if rule.action == "DECLINE" and (
                    "score" not in rule.minimum or len(rule.minimum) < 2
                ):
                    raise ValueError("Decline requires score plus independent evidence")
        return self


def decide(config, name, features, scores, threshold):
    """Apply a score gate, then retain every matched reason in policy order."""
    scores = np.asarray(scores, dtype=float)
    if (
        scores.shape != (len(features),)
        or not np.all((0 <= scores) & (scores <= 1))
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid scores or model threshold")
    if set(features) - ALLOWED[name]:
        raise ValueError("Unexpected rule inputs")
    baseline = scores >= threshold
    rank = np.where(baseline, 2, 0)
    reasons = np.where(baseline, "MODEL_THRESHOLD", "").astype(object)
    shadow = np.full(len(features), "", dtype=object)
    for rule in config.policies[name].rules:
        match = np.ones(len(scores), dtype=bool)
        for key, minimum in rule.minimum.items():
            if key == "score":
                values = scores
            else:
                if key not in features:
                    raise ValueError(f"Missing rule field {key}")
                values = features[key].to_numpy(dtype=float, na_value=np.nan)
                if np.isinf(values).any() or (key != "relative_amount" and np.isnan(values).any()):
                    raise ValueError(f"Invalid rule field {key}")
            match &= values >= minimum
        if rule.action == "DECLINE":
            match &= baseline
        if rule.shadow:
            old = shadow[match]
            shadow[match] = np.where(old == "", rule.code, old + "|" + rule.code)
            continue
        rank[match] = np.maximum(rank[match], ACTIONS.index(rule.action))
        old = reasons[match]
        reasons[match] = np.where(old == "", rule.code, old + "|" + rule.code)
    reasons[rank == 0] = "NO_TRIGGER"
    labels = list(ACTIONS)
    if name == "ibm_aml":
        labels[0] = "MONITOR"
    return pd.DataFrame(
        {
            "score": scores,
            "model_alert": baseline,
            "action": np.take(labels, rank),
            "reasons": reasons,
            "shadow_matches": shadow,
        }
    )
