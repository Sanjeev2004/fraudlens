"""Verify the local AML challenger and measure review capacity with tied scores."""

import json

import joblib
import numpy as np

from scripts.aml_challenger import FIELDS, OUT, evaluate, load, scores


def verify():
    report = json.loads((OUT / "results.json").read_text())
    bundle = joblib.load(OUT / "challenger.joblib")
    if bundle["features"] != FIELDS:
        raise ValueError("Feature order changed")
    x, y, _time, _enc = load("test", bundle["categories"])
    s = scores(bundle, x)
    result = evaluate(y, s, bundle["threshold"])
    if result != report["test"]:
        raise ValueError("Saved model results differ")
    print(result)
    summary = {}
    for k in (100, 500, 1000):
        cutoff = np.partition(s, -k)[-k]
        summary[str(k)] = evaluate(y, s, cutoff)
    groups = {}
    for name, mask in {
        "reciprocal_24h": x[:, FIELDS.index("reciprocal_24h")] == 1,
        "five_or_more_incoming_peers": x[:, FIELDS.index("fan_in")] >= 5,
        "five_or_more_outgoing_peers": x[:, FIELDS.index("fan_out")] >= 5,
    }.items():
        groups[name] = {
            "rows": int(mask.sum()),
            "positive": int(y[mask].sum()),
            "flagged": int((s[mask] >= bundle["threshold"]).sum()),
        }
    (OUT / "review.json").write_text(
        json.dumps({"top_k_including_ties": summary, "overlapping_test_segments": groups}, indent=2)
    )
    print(groups)


if __name__ == "__main__":
    verify()
