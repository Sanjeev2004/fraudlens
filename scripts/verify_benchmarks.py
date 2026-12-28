"""Reload trusted local benchmark artifacts and reproduce the test counts."""
import json

import joblib
import numpy as np

from scripts.gold_benchmark import evaluate, pay, read


def verify(name):
    folder = pay.ROOT / "artifacts" / (name + "_benchmark")
    report = json.loads((folder / "results.json").read_text())
    bundle = joblib.load(folder / "benchmark.joblib")
    best = max(report["validation"], key=lambda key: report["validation"][key]["ap"])
    if best != bundle["name"] or report["validation"][best]["threshold"] != bundle["threshold"]:
        raise ValueError(name + " selection mismatch")
    if name == "paysim":
        x, y = pay.load("test")
    else:
        x, y, _ = read(name, "test", bundle["expressions"])
    scores = bundle["estimator"].predict_proba(x)[:, 1]
    metrics = evaluate(y, scores, bundle["threshold"])
    for k, value in metrics.items():
        key = "frauds" if name == "paysim" and k == "positives" else k
        if not np.isclose(value, report["test"][key], rtol=0, atol=1e-10):
            raise ValueError(f"{name} {key} mismatch")
    print(name, best, metrics, flush=True)


if __name__ == "__main__":
    for dataset in ("banksim", "ieee_cis", "paysim", "ibm_aml"):
        verify(dataset)
