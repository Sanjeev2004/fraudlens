"""IBM AML challenger with prior network activity and validation-only calibration."""

import gc
import json

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from scripts.aml_graph import OUT
from scripts.gold_benchmark import evaluate
from scripts.paysim_benchmark import threshold

BASE = [
    "amount",
    "cross_bank",
    "cross_currency",
    "self_transfer",
    "typical",
    "total_paid_24h",
    "amount_ratio",
]
NETWORK = [
    "pair_count",
    "pair_gap",
    "reverse_gap",
    "fan_out",
    "fan_in",
    "out_24h",
    "in_24h",
    "out_1h",
    "in_1h",
    "out_gap",
    "in_gap",
    "reciprocal_24h",
]
CATS = ["currency", "operation"]
FIELDS = BASE + NETWORK + CATS


def load(split, enc=None):
    path = str(OUT / "graph.parquet")
    with duckdb.connect(config={"threads": 1, "memory_limit": "450MB"}) as db:
        if enc is None:
            enc = {}
            for key in CATS:
                enc[key] = [
                    r[0]
                    for r in db.execute(
                        f"""SELECT DISTINCT {key} FROM read_parquet(?)
                    WHERE split='train' AND {key} IS NOT NULL ORDER BY 1""",
                        [path],
                    ).fetchall()
                ]
        expr = [f"{key}::FLOAT AS {key}" for key in BASE + NETWORK]
        for key in CATS:
            expr.append(f"list_position(?,{key})::FLOAT AS {key}")
        rows = db.execute(
            f"SELECT {','.join(expr)},target,tick FROM read_parquet(?) WHERE split=?",
            [enc[k] for k in CATS] + [path, split],
        ).fetchnumpy()
    y = rows.pop("target")
    t = rows.pop("tick")
    x = np.column_stack([np.ma.filled(rows[k], np.nan) for k in FIELDS])
    if np.isinf(x).any():
        raise ValueError("Infinite value")
    return x, y, t, enc


def scores(bundle, x):
    raw = bundle["model"].predict(x, raw_score=True, num_threads=2)
    return bundle["calibrator"].predict_proba(raw.reshape(-1, 1))[:, 1]


def run():
    x, y, t, enc = load("train")
    v, z, vt, _ = load("validation", enc)
    if t.max() >= vt.min():
        raise ValueError("Overlapping splits")
    tune = vt <= np.median(vt)
    a, b = v[tune], z[tune]
    params = {
        "objective": "binary",
        "lambda_l2": 2.0,
        "max_delta_step": 2.0,
        "min_sum_hessian_in_leaf": 0.5,
        "boost_from_average": False,
        "num_threads": 2,
        "verbosity": -1,
        "seed": 42,
        "max_bin": 63,
        "force_col_wise": True,
        "feature_pre_filter": False,
    }

    def data(matrix, labels, fields):
        return lgb.Dataset(
            matrix, label=labels, feature_name=fields, categorical_feature=CATS, params=params
        ).construct()

    rng = np.random.default_rng(42)
    idx = np.concatenate(
        [np.flatnonzero(y), rng.choice(np.flatnonzero(y == 0), 250000, replace=False)]
    )
    rng.shuffle(idx)
    small = data(x[idx], y[idx], FIELDS)

    def objective(trial):
        cfg = {
            "learning_rate": trial.suggest_float("learning_rate", 0.04, 0.15),
            "num_leaves": trial.suggest_categorical("num_leaves", [15, 31, 63]),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 30, 140),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 15, log=True),
        }
        m = lgb.train(params | cfg, small, num_boost_round=90)
        return average_precision_score(b, m.predict(a, num_threads=2))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4)
    )
    study.optimize(objective, n_trials=8)
    best = params | study.best_params
    print("Refitting on all training rows", len(y), flush=True)
    model = lgb.train(best, data(x, y, FIELDS), num_boost_round=90)
    keep = [FIELDS.index(k) for k in BASE + CATS]
    control = lgb.train(best, data(x[:, keep], y, BASE + CATS), num_boost_round=90)
    base_ap = average_precision_score(b, control.predict(a[:, keep], num_threads=2))
    full_ap = average_precision_score(b, model.predict(a, num_threads=2))
    del control, x
    gc.collect()
    raw = model.predict(v[~tune], raw_score=True, num_threads=2)
    cal = LogisticRegression().fit(raw.reshape(-1, 1), z[~tune])
    if cal.coef_[0, 0] <= 0:
        raise ValueError("Reversed calibration")
    bundle = {"model": model, "calibrator": cal, "categories": enc, "features": FIELDS}
    validation = scores(bundle, v)
    cut = threshold(z[~tune], validation[~tune])
    bundle["threshold"] = cut
    test, yt, tt, _ = load("test", enc)
    if vt.max() >= tt.min():
        raise ValueError("Overlapping test period")
    pred = scores(bundle, test)
    sample = test[rng.choice(len(yt), 2000, replace=False)]
    contrib = model.predict(sample, pred_contrib=True, num_threads=2)
    if not np.allclose(contrib.sum(axis=1), model.predict(sample, raw_score=True, num_threads=2)):
        raise ValueError("Bad SHAP reconstruction")
    imp = dict(zip(FIELDS, np.abs(contrib[:, :-1]).mean(axis=0).tolist(), strict=True))
    report = {
        "train_rows": len(y),
        "tuning_sample": len(idx),
        "tuning_validation": len(b),
        "trials": [{"config": r.params, "ap": r.value} for r in study.trials],
        "config": best,
        "control_ap": float(base_ap),
        "graph_ap": float(full_ap),
        "validation": evaluate(z, validation, cut),
        "test": evaluate(yt, pred, cut),
        "test_brier_raw": float(brier_score_loss(yt, model.predict(test, num_threads=2))),
        "test_brier_calibrated": float(brier_score_loss(yt, pred)),
        "shap": dict(sorted(imp.items(), key=lambda pair: -pair[1])),
    }
    joblib.dump(bundle, OUT / "challenger.joblib")
    (OUT / "results.json").write_text(json.dumps(report, indent=2))
    return report
