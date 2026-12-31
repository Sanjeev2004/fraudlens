"""One-layer directed mean GraphSAGE encoder with a supervised edge classifier."""

import json

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from scripts.aml_network import CUTOFF, OUT, RAW, SEED, connect


def endpoints(keys, ids):
    # Unknown nodes share a zero vector, not an identity feature.
    idx = np.searchsorted(keys, ids)
    found = keys[np.minimum(idx, len(keys) - 1)] == ids
    return np.where(found, idx, len(keys)).astype("int32")


def load(db, split, keys, labels, categories):
    data = db.execute(
        """SELECT hash(from_bank,from_account) AS src,hash(to_bank,to_account) AS dst,
        ln(1+paid)::FLOAT AS amount,(from_bank<>to_bank)::FLOAT AS inter,
        (payment_currency<>receiving_currency)::FLOAT AS fx,
        list_position(?,payment_format)::INTEGER AS op,
        list_position(?,payment_currency)::INTEGER AS cur,
        epoch(event_time)::BIGINT AS tick,laundering AS target
        FROM read_parquet(?) WHERE split=? AND event_time>=?::timestamp""",
        [*categories, str(RAW), split, CUTOFF],
    ).fetchnumpy()
    src, dst = (endpoints(keys, data[k]) for k in ("src", "dst"))
    known = (src < len(keys)) & (dst < len(keys))
    same = (labels[src] == labels[dst]) & known
    fields = [
        data["amount"] / 10,
        data["inter"],
        data["fx"],
        data["src"] == data["dst"],
        src == len(keys),
        dst == len(keys),
    ]
    for k, values in zip(("op", "cur"), categories, strict=True):
        fields.extend(np.ma.filled(data[k], 0) == i for i in range(1, len(values) + 1))
    fields.extend([same, np.ones(len(src))])
    edge = np.column_stack(fields).astype("float32")
    if not np.isfinite(edge).all():
        raise ValueError("Unexpected missing transaction features")
    print(split, len(src), "known fraction", round(known.mean(), 3), flush=True)
    return src, dst, edge, data["target"], data["tick"]


def forward(nodes, batch, weights):
    src, dst, edge = batch
    w, h, v = weights
    pairs = nodes[np.concatenate((src, dst))]
    latent = np.maximum(0, pairs @ w)
    a, b = np.split(latent, 2)
    inputs = np.column_stack((a, b, edge))
    hidden = np.maximum(0, inputs @ h)
    return expit(hidden @ v), (pairs, latent, inputs, hidden)


def gradients(weights, state, residual):
    w, h, v = weights
    pairs, latent, inputs, hidden = state
    delta = (residual[:, None] * v) * (hidden > 0)
    propagated = delta @ h[: 2 * w.shape[1]].T
    dz = np.vstack(np.split(propagated, 2, axis=1)) * (latent > 0)
    return [pairs.T @ dz, inputs.T @ delta, hidden.T @ residual]


def fit(nodes, train):
    rng = np.random.default_rng(SEED)
    src, dst, x, y, _ = train
    positives = np.flatnonzero(y)
    idx = np.r_[positives, rng.choice(np.flatnonzero(y == 0), 80000, replace=False)]
    shapes = [(nodes.shape[1], 12), (24 + x.shape[1], 24), (24,)]
    weights = [(rng.standard_normal(s) * np.sqrt(2 / s[0])).astype("float32") for s in shapes]
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    step = 0
    for _ in range(14):
        rng.shuffle(idx)
        for start in range(0, len(idx), 1024):
            ids = idx[start : start + 1024]
            p, state = forward(nodes, (src[ids], dst[ids], x[ids]), weights)
            residual = (p - y[ids]) / len(ids)
            step += 1
            for j, g in enumerate(gradients(weights, state, residual)):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                weights[j] -= (
                    0.004 * (m[j] / (1 - 0.9**step)) / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
                )
    return weights, len(idx)


def evaluate(nodes, rows, weights, threshold=None):
    src, dst, x, y, _ = rows
    scores = np.concatenate(
        [
            forward(nodes, (src[i : i + 8192], dst[i : i + 8192], x[i : i + 8192]), weights)[0]
            for i in range(0, len(y), 8192)
        ]
    )
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    if threshold is None:
        threshold = float(np.quantile(scores, 0.998, method="higher"))
    alerts = scores >= threshold
    tp = int(y[alerts].sum())
    return {
        "rows": len(y),
        "positives": int(y.sum()),
        "alerts": int(alerts.sum()),
        "tp": tp,
        "ap": float(average_precision_score(y, scores)),
        "precision": tp / max(1, int(alerts.sum())),
        "recall": tp / int(y.sum()),
        "threshold": threshold,
    }


def main():
    with connect() as db, threadpool_limits(limits=1), np.load(OUT / "snapshot.npz") as graph:
        assert str(graph["cutoff"]) == CUTOFF
        keys = graph["keys"]
        labels = np.r_[graph["labels"], -1]
        nodes = np.pad(graph["features"] / 10, ((0, 1), (0, 0)))
        categories = [
            [
                r[0]
                for r in db.execute(
                    f"""SELECT DISTINCT {field} FROM read_parquet(?)
                WHERE split='train' ORDER BY 1""",
                    [str(RAW)],
                ).fetchall()
            ]
            for field in ("payment_format", "payment_currency")
        ]
        train = load(db, "train", keys, labels, categories)
        val = load(db, "validation", keys, labels, categories)
        if train[-1].max() >= val[-1].min():
            raise ValueError("Training overlap")
        end = val[-1].max()
        models = {}
        report = {
            "cutoff": CUTOFF,
            "categories": categories,
            "seed": SEED,
            "training_population": len(train[3]),
        }
        for name in ("graph", "local"):
            features = nodes.copy()
            if name == "local":
                features[:, 5:] = 0
                train[2][:, -2] = 0
                val[2][:, -2] = 0
            weights, n = fit(features, train)
            models[name] = (features, weights)
            report[name] = {"fit_rows": n, "validation": evaluate(features, val, weights)}
            print(name, report[name], flush=True)
            np.savez(OUT / f"{name}_weights.npz", *weights)
        del train, val
        test = load(db, "test", keys, labels, categories)
        if end >= test[-1].min() or len(test[3]) != 761639:
            raise ValueError("Test split changed")
        for name, (features, weights) in models.items():
            if name == "local":
                test[2][:, -2] = 0
            report[name]["test"] = evaluate(
                features, test, weights, report[name]["validation"]["threshold"]
            )
            print(name, report[name]["test"], flush=True)
        (OUT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
