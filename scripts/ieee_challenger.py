"""IEEE-CIS chronological LightGBM challenger with train-only category dictionaries."""

import gc
import json
from pathlib import Path

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from scripts.gold_benchmark import evaluate
from scripts.paysim_benchmark import threshold

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/silver/ieee_cis/transactions.parquet"
OUT = ROOT / "artifacts/ieee_cis_challenger"
EXCLUDE = {"TransactionID", "TransactionDT", "isFraud", "split"}
EXTRA = ["missing_count", "hour", "email_match", "amount_fraction"]


def load(split, vocab, path=SOURCE):
    """Stream bounded dataframe batches into one compact feature matrix."""
    with duckdb.connect(config={"threads": 1, "memory_limit": "600MB"}) as db:
        n = db.execute(
            "select count(*) from read_parquet(?) where split=?", [str(path), split]
        ).fetchone()[0]
        rows = db.execute("select * from read_parquet(?) where split=?", [str(path), split])
        fields = [c[0] for c in rows.description if c[0] not in EXCLUDE]
        strings = {c[0] for c in rows.description if c[0] in fields and str(c[1]) == "VARCHAR"}
        x = np.empty((n, len(fields) + len(EXTRA)), dtype=np.float32)
        y = np.empty(n, dtype=np.int8)
        time = np.empty(n, dtype=np.int64)
        start = 0
        while True:
            frame = rows.fetch_df_chunk(4)
            if frame.empty:
                break
            end = start + len(frame)
            block = x[start:end]
            y[start:end] = frame.isFraud
            time[start:end] = frame.TransactionDT
            block[:, -4] = frame[fields].isna().sum(axis=1)
            block[:, -3] = (frame.TransactionDT // 3600) % 24
            p, r = frame.P_emaildomain, frame.R_emaildomain
            block[:, -2] = np.where(p.isna() | r.isna(), np.nan, p == r)
            block[:, -1] = np.rint(frame.TransactionAmt * 1000) % 1000
            for j, key in enumerate(fields):
                if key in strings:
                    if split == "train":
                        vocab.setdefault(key, {})
                        for value in frame[key].dropna().unique():
                            vocab[key].setdefault(value, len(vocab[key]))
                    block[:, j] = frame[key].map(vocab[key])
                else:
                    block[:, j] = frame[key].to_numpy(dtype=np.float32, na_value=np.nan)
            start = end
        if start != n or not n or np.isinf(x).any():
            raise ValueError("Invalid matrix")
    return x, y, time, fields + EXTRA


def predict(bundle, x):
    raw = bundle["model"].predict(x, raw_score=True, num_threads=2)
    return bundle["calibrator"].predict_proba(raw.reshape(-1, 1))[:, 1]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    vocab = {}
    x, y, t, fields = load("train", vocab)
    v, z, vt, cols = load("validation", vocab)
    if fields != cols or t.max() >= vt.min():
        raise ValueError("Training/validation overlap or schema drift")
    # Earlier validation times for tuning, later validation times for calibration.
    tune = vt <= np.median(vt)
    valid = v[tune]
    target = z[tune]
    params = {
        "objective": "binary",
        "verbosity": -1,
        "num_threads": 2,
        "seed": 42,
        "force_col_wise": True,
        "max_bin": 63,
        "feature_pre_filter": False,
    }

    def dataset(matrix, names):
        return lgb.Dataset(
            matrix,
            label=y,
            feature_name=names,
            categorical_feature=[k for k in names if k in vocab],
            params=params,
        ).construct()

    train = dataset(x, fields)
    print("Train shape", x.shape, "Tuning rows", len(target), flush=True)

    def objective(trial):
        config = {
            "learning_rate": trial.suggest_float("learning_rate", 0.04, 0.15, log=True),
            "num_leaves": trial.suggest_categorical("num_leaves", [31, 63, 95]),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 30, 150),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.55, 0.95),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 6),
        }
        model = lgb.train(params | config, train, num_boost_round=110)
        score = average_precision_score(target, model.predict(valid, num_threads=2))
        print(trial.number, score, flush=True)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3)
    )
    study.optimize(objective, n_trials=6)
    best = params | study.best_params
    model = lgb.train(best, train, num_boost_round=110)
    train = None
    gc.collect()
    # Remove identity columns AND the aggregate containing their missingness.
    keep = [
        i
        for i, k in enumerate(fields)
        if not k.startswith(("id_", "Device")) and k not in {"has_identity", "missing_count"}
    ]
    reduced = dataset(x[:, keep], [fields[i] for i in keep])
    comparison = lgb.train(best, reduced, num_boost_round=110)
    reduced_ap = average_precision_score(target, comparison.predict(valid[:, keep], num_threads=2))
    del x, reduced, comparison
    gc.collect()
    raw = model.predict(v[~tune], raw_score=True, num_threads=2)
    cal = LogisticRegression().fit(raw.reshape(-1, 1), z[~tune])
    if cal.coef_[0, 0] <= 0:
        raise ValueError("Calibration reversed ranking")
    bundle = {"model": model, "calibrator": cal, "categories": vocab, "features": fields}
    cut = threshold(z[~tune], cal.predict_proba(raw.reshape(-1, 1))[:, 1])
    bundle["threshold"] = cut
    validation = evaluate(z, predict(bundle, v), cut)
    test, yt, tt, test_fields = load("test", vocab)
    if fields != test_fields or vt.max() >= tt.min():
        raise ValueError("Invalid test partition")
    scores = predict(bundle, test)
    results = evaluate(yt, scores, cut)
    sample = test[np.random.default_rng(42).choice(len(yt), 1000, replace=False)]
    shap = model.predict(sample, pred_contrib=True, num_threads=2)
    if not np.allclose(shap.sum(axis=1), model.predict(sample, raw_score=True, num_threads=2)):
        raise ValueError("SHAP contributions did not reconstruct margins")
    imp = dict(zip(fields, np.abs(shap[:, :-1]).mean(axis=0).tolist(), strict=True))
    report = {
        "features": len(fields),
        "training_rows": len(y),
        "tune_rows": len(target),
        "calibration_rows": int((~tune).sum()),
        "tune_ap": study.best_value,
        "without_identity_and_missing_count_ap": float(reduced_ap),
        "trials": [{"params": r.params, "ap": r.value} for r in study.trials],
        "best": best,
        "validation": validation,
        "test": results,
        "test_brier_raw": float(brier_score_loss(yt, model.predict(test, num_threads=2))),
        "test_brier_calibrated": float(brier_score_loss(yt, scores)),
        "mean_absolute_shap": dict(sorted(imp.items(), key=lambda item: -item[1])),
    }
    joblib.dump(bundle, OUT / "challenger.joblib")
    (OUT / "results.json").write_text(json.dumps(report, indent=2))
    return report
