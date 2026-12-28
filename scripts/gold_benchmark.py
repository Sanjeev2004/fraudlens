"""Compare models on the labelled gold partitions. Keep external IEEE rows separate."""

import gc
import json

import duckdb
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits

from scripts import paysim_benchmark as pay

CATEGORIES = {"operation", "card_kind", "currency", "network"}
NUMERIC = set(pay.NUM) | {"cross_bank", "cross_currency"}


def encode_sql(db, path, features):
    expressions = []
    for col in features:
        if col in NUMERIC:
            expressions.append(f"coalesce({col}::FLOAT,-1) AS {col}")
        elif col in CATEGORIES:
            values = db.execute(
                f"""SELECT DISTINCT {col} FROM read_parquet(?)
                WHERE split='train' ORDER BY 1""",
                [str(path)],
            ).fetchall()
            for i, (value,) in enumerate(values):
                lit = "NULL" if value is None else "'" + value.replace("'", "''") + "'"
                expressions.append(f"({col} IS NOT DISTINCT FROM {lit})::FLOAT AS {col}_{i}")
        else:
            raise ValueError(f"Unapproved model input {col}")
    return expressions


def read(name, split, expressions=None):
    folder = pay.ROOT / "data/gold" / name
    path = folder / "features.parquet"
    spec = json.loads((folder / "manifest.json").read_text())
    if split not in ("train", "validation", "test"):
        raise ValueError(split)
    with duckdb.connect(config={"threads": 1, "memory_limit": "400MB"}) as db:
        if expressions is None:
            expressions = encode_sql(db, path, spec["features"])
        frame = db.execute(
            f"SELECT {','.join(expressions)},target FROM read_parquet(?) WHERE split=?",
            [str(path), split],
        ).fetchnumpy()
    y = frame.pop("target")
    expected = next(s for s in spec["splits"] if s["split"] == split)
    if (len(y), int(y.sum())) != (expected["rows"], expected["positives"]):
        raise ValueError("Unexpected split totals")
    x = np.column_stack(list(frame.values()))
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return x, y, expressions


def evaluate(y, s, t):
    alerts = s >= t
    tp = int(y[alerts].sum())
    n = int(alerts.sum())
    positives = int(y.sum())
    return {
        "ap": float(average_precision_score(y, s)),
        "threshold": float(t),
        "rows": len(y),
        "positives": positives,
        "alerts": n,
        "tp": tp,
        "fp": n - tp,
        "fn": positives - tp,
        "precision": tp / max(n, 1),
        "recall": tp / positives,
    }


def benchmark(name):
    out = pay.ROOT / "artifacts" / (name + "_benchmark")
    out.mkdir(exist_ok=True, parents=True)
    x, y, expr = read(name, "train")
    v, z, _ = read(name, "validation", expr)
    weight = float(np.sqrt((len(y) - y.sum()) / y.sum()))
    report = {"train_rows": len(y), "positive_weight": weight, "validation": {}}
    best = -1
    with threadpool_limits(limits=2):
        for key, model in pay.candidates(weight):
            print("Fitting", key, flush=True)
            model.fit(x, y)
            s = model.predict_proba(v)[:, 1]
            row = evaluate(z, s, pay.threshold(z, s))
            report["validation"][key] = row
            if row["ap"] > best:
                best = row["ap"]
                report["winner"] = key
                bundle = {
                    "estimator": model,
                    "expressions": expr,
                    "threshold": row["threshold"],
                    "name": key,
                }
    del x, y, v, z, model
    gc.collect()
    xt, yt, _ = read(name, "test", expr)
    report["test"] = evaluate(yt, bundle["estimator"].predict_proba(xt)[:, 1], bundle["threshold"])
    joblib.dump(bundle, out / "benchmark.joblib")
    (out / "results.json").write_text(json.dumps(report, indent=2))
    return report


def pay_review():
    model = joblib.load(pay.OUT / "benchmark.joblib")
    x, y = pay.load("validation")
    scores = model["estimator"].predict_proba(x)[:, 1]
    _p, r, t = precision_recall_curve(y, scores)
    rows = {"baseline": evaluate(y, scores, model["threshold"])}
    for minimum in (0.3, 0.5, 0.8):
        i = np.flatnonzero(r[:-1] >= minimum)[-1]
        rows[str(minimum)] = evaluate(y, scores, t[i])
    (pay.OUT / "validation_review.json").write_text(json.dumps(rows, indent=2))
    return rows
