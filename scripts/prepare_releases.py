"""Create a calibrated 50-tree candidate from the BankSim 100-tree booster."""

import hashlib
import json

import joblib
from sklearn.linear_model import LogisticRegression

from scripts.banksim_challenger import OUT, load, matrix, threshold
from scripts.gold_benchmark import evaluate
from scripts.paysim_benchmark import ROOT


def main():
    path = OUT / "challenger.joblib"
    b = joblib.load(path)
    df = load()
    va = df[(df.split == "validation") & (df.step > 143)]
    te = df[df.split == "test"]

    def margins(frame):
        return (
            b["model"]
            .predict(
                matrix(frame, b["categories"]), num_iteration=50, raw_score=True, num_threads=2
            )
            .reshape(-1, 1)
        )

    raw = margins(va)
    cal = LogisticRegression().fit(raw, va.fraud)
    cut = threshold(va.fraud.to_numpy(), cal.predict_proba(raw)[:, 1])
    metrics = evaluate(te.fraud.to_numpy(), cal.predict_proba(margins(te))[:, 1], cut)
    manifest = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "trees": 50,
        "coef": float(cal.coef_[0, 0]),
        "bias": float(cal.intercept_[0]),
        "threshold": float(cut),
        "test": metrics,
    }
    print(manifest)
    (ROOT / "src/fraud_detection/candidate.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
