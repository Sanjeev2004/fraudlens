"""Chronological PaySim benchmark. Scores are ranks, not calibrated probabilities."""

import gc
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/gold/paysim"
OUT = ROOT / "artifacts/paysim_benchmark"
OPS = ["TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT", "PAYMENT"]
NUM = [
    "amount",
    "log_amount",
    "recent_count",
    "recent_mean",
    "amount_vs_mean",
    "prior_count",
    "time_since_last",
    "prior_unique_peers",
]


def load(split):
    spec = json.loads((DATA / "manifest.json").read_text())
    assert set(spec["features"]) == set(NUM + ["operation"])
    expressions = [f"coalesce({col}::FLOAT,-1) AS {col}" for col in NUM]
    expressions += [f"(operation='{op}')::FLOAT AS op_{op}" for op in OPS]
    with duckdb.connect(config={"threads": 1, "memory_limit": "450MB"}) as db:
        frame = db.execute(
            f"SELECT {','.join(expressions)},target FROM read_parquet(?) WHERE split=?",
            [str(DATA / "features.parquet"), split],
        ).fetchnumpy()
    y = frame.pop("target")
    expected = next(s for s in spec["splits"] if s["split"] == split)
    if (len(y), int(y.sum())) != (expected["rows"], expected["positives"]):
        raise ValueError("PaySim split mismatch")
    x = np.column_stack(list(frame.values()))
    if not np.isfinite(x).all() or not (x[:, -len(OPS) :].sum(axis=1) == 1).all():
        raise ValueError("Invalid features or unknown operation")
    return x, y


def threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
    return float(t[np.argmax(f)])


def metrics(y, s, t, amount):
    flagged = s >= t
    pos = y == 1
    tp = int((flagged & pos).sum())
    fp = int(flagged.sum()) - tp
    fn = int(pos.sum()) - tp
    missed = float(amount[pos & ~flagged].sum(dtype=np.float64))
    return {
        "rows": len(y),
        "frauds": int(pos.sum()),
        "ap": float(average_precision_score(y, s)),
        "threshold": t,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "alerts": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "missed_amount": missed,
        "scenario_cost": missed + 10 * (tp + fp),
    }


def candidates(weight):
    yield (
        "logistic",
        make_pipeline(
            StandardScaler(), LogisticRegression(class_weight={0: 1, 1: weight}, max_iter=300)
        ),
    )
    yield (
        "xgboost",
        XGBClassifier(
            n_estimators=60,
            max_depth=5,
            tree_method="hist",
            n_jobs=2,
            scale_pos_weight=weight,
            random_state=42,
        ),
    )
    yield (
        "lightgbm",
        LGBMClassifier(
            n_estimators=60,
            num_leaves=24,
            n_jobs=2,
            scale_pos_weight=weight,
            random_state=42,
            verbosity=-1,
        ),
    )
    yield (
        "catboost",
        CatBoostClassifier(
            iterations=60,
            depth=5,
            thread_count=2,
            scale_pos_weight=weight,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        ),
    )


def benchmark():
    OUT.mkdir(parents=True, exist_ok=True)
    x, y = load("train")
    v, z = load("validation")
    weight = float(np.sqrt((len(y) - y.sum()) / y.sum()))
    validation = {}
    best = -1
    with threadpool_limits(limits=2):
        for name, model in candidates(weight):
            print("Training", name, flush=True)
            model.fit(x, y)
            scores = model.predict_proba(v)[:, 1]
            t = threshold(z, scores)
            row = metrics(z, scores, t, v[:, 0])
            validation[name] = row
            print(name, row["ap"], flush=True)
            if row["ap"] > best:
                best = row["ap"]
                winner = name
                chosen = model
                cutoff = t
    del x, y, v, z, model
    gc.collect()
    bundle = {
        "estimator": chosen,
        "name": winner,
        "threshold": cutoff,
        "columns": NUM + ["op_" + op for op in OPS],
        "missing_numeric": -1,
    }
    xt, yt = load("test")
    scores = chosen.predict_proba(xt)[:, 1]
    test = metrics(yt, scores, cutoff, xt[:, 0])
    report = {
        "train_rows": sum(
            s["rows"]
            for s in json.loads((DATA / "manifest.json").read_text())["splits"]
            if s["split"] == "train"
        ),
        "positive_weight": weight,
        "validation": validation,
        "winner": winner,
        "test": test,
        "cost_assumption": "Missed fraud amount plus 10 dataset units per alert. Hypothetical only.",
    }
    joblib.dump(bundle, OUT / "benchmark.joblib")
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report
