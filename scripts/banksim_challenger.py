"""BankSim customer and merchant behaviour benchmark."""

import json

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from scripts.gold_benchmark import evaluate
from scripts.paysim_benchmark import ROOT, threshold
from scripts.preprocess import export, literal, require

OUT = ROOT / "artifacts/banksim_challenger"
RAW = ROOT / "data/silver/banksim/transactions.parquet"
BASE = ["amount", "category"]
CUSTOMER = [
    "customer_count",
    "customer_gap",
    "customer_mean",
    "customer_sd",
    "recent_orders",
    "recent_spend",
    "relative_amount",
    "spending_z",
    "category_count",
    "category_mean",
]
MERCHANT = [
    "merchant_count",
    "merchant_mean",
    "merchant_sd",
    "merchant_customers",
    "merchant_relative",
    "merchant_recent",
    "pair_count",
    "pair_gap",
    "first_visit",
]
FIELDS = BASE + CUSTOMER + MERCHANT


def history(source, *, include_customer=False):
    identity = "customer," if include_customer else ""
    return f"""
    WITH h AS (
    SELECT {identity} step,split,fraud,merchant,category,amount,
        count(*) OVER c AS customer_count,step-max(step) OVER c AS customer_gap,
        avg(amount) OVER c AS customer_mean,stddev_samp(amount) OVER c AS customer_sd,
        count(*) OVER recent AS recent_orders,sum(amount) OVER recent AS recent_spend,
        count(*) OVER cat AS category_count, avg(amount) OVER cat AS category_mean,
        count(*) OVER m AS merchant_count,avg(amount) OVER m AS merchant_mean,
        stddev_samp(amount) OVER m AS merchant_sd,
        count(distinct customer) OVER m AS merchant_customers,
        count(*) OVER mr AS merchant_recent,
        count(*) OVER pair_hist AS pair_count,step-max(step) OVER pair_hist AS pair_gap
    FROM {source}
    WINDOW c AS (PARTITION BY customer ORDER BY step RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
        recent AS (PARTITION BY customer ORDER BY step RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING),
        cat AS (PARTITION BY customer,category ORDER BY step RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
        m AS (PARTITION BY merchant ORDER BY step RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
        mr AS (PARTITION BY merchant ORDER BY step RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING),
        pair_hist AS (PARTITION BY customer,merchant ORDER BY step RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING))
    SELECT *,amount/nullif(customer_mean,0) AS relative_amount,
        (amount-customer_mean)/nullif(customer_sd,0) AS spending_z,
        amount/nullif(merchant_mean,0) AS merchant_relative,
        (pair_count=0)::INTEGER AS first_visit FROM h
    """


def matrix(frame, categories):
    x = frame[FIELDS].copy()
    x["category"] = pd.Categorical(x.category, categories=categories)
    return x


def scores(bundle, frame):
    x = matrix(frame, bundle["categories"])
    raw = bundle["model"].predict(x, raw_score=True, num_threads=2)
    return bundle["calibrator"].predict_proba(raw.reshape(-1, 1))[:, 1]


def load():
    with duckdb.connect(config={"threads": 1, "memory_limit": "900MB"}) as db:
        return db.execute(
            "SELECT * FROM read_parquet(?) ORDER BY step,merchant,amount",
            [str(OUT / "features.parquet")],
        ).df()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={"threads": 1, "memory_limit": "900MB"}) as db:
        export(db, history(literal(RAW)), OUT / "features.parquet")
    df = load()
    tr = df[df.split == "train"]
    va = df[df.split == "validation"]
    te = df[df.split == "test"]
    require(
        [(len(d), int(d.fraud.sum())) for d in (tr, va, te)]
        == [(417848, 5280), (87702, 960), (89093, 960)],
        "Split mismatch",
    )
    require(tr.step.max() < va.step.min() and va.step.max() < te.step.min(), "Overlapping splits")
    require(
        (df.pair_count <= df.customer_count).all()
        and (df.merchant_customers <= df.merchant_count).all()
        and (df.pair_gap.dropna() > 0).all(),
        "History mismatch",
    )
    categories = sorted(tr.category.unique())
    x = matrix(tr, categories)
    val = matrix(va, categories)
    tune = va.step <= 143
    y = va.fraud.to_numpy()
    params = {
        "objective": "binary",
        "lambda_l2": 2,
        "max_delta_step": 2,
        "verbosity": -1,
        "feature_pre_filter": False,
        "num_threads": 2,
        "seed": 42,
        "force_col_wise": True,
    }

    def data(fields):
        return lgb.Dataset(x[fields], label=tr.fraud, params=params).construct()

    train = data(FIELDS)

    def objective(trial):
        cfg = {
            "learning_rate": trial.suggest_float("learning_rate", 0.035, 0.14),
            "num_leaves": trial.suggest_categorical("num_leaves", [15, 31, 63]),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 35, 180),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 8, log=True),
        }
        model = lgb.train(params | cfg, train, num_boost_round=100)
        return average_precision_score(y[tune], model.predict(val[tune], num_threads=2))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4)
    )
    study.optimize(objective, n_trials=8)
    best = params | study.best_params
    model = lgb.train(best, train, num_boost_round=100)
    comparison = {"full": study.best_value}
    for key, fields in [("amount_category", BASE), ("with_customer", BASE + CUSTOMER)]:
        control = lgb.train(best, data(fields), num_boost_round=100)
        comparison[key] = float(
            average_precision_score(y[tune], control.predict(val.loc[tune, fields], num_threads=2))
        )
    calraw = model.predict(val[~tune], raw_score=True, num_threads=2)
    cal = LogisticRegression().fit(calraw.reshape(-1, 1), y[~tune])
    require(cal.coef_[0, 0] > 0, "Reversed calibration")
    bundle = {"model": model, "calibrator": cal, "categories": categories, "features": FIELDS}
    vs = scores(bundle, va)
    cut = threshold(y[~tune], vs[~tune])
    bundle["threshold"] = cut
    pred = scores(bundle, te)
    actual = te.fraud.to_numpy()
    review = te[["merchant", "first_visit", "fraud"]].assign(score=pred, alert=pred >= cut)
    review["detected"] = review.alert & review.fraud.eq(1)
    review.groupby("merchant").agg(
        transactions=("score", "size"),
        mean_score=("score", "mean"),
        alerts=("alert", "sum"),
        frauds=("fraud", "sum"),
        detected=("detected", "sum"),
    ).sort_values("alerts", ascending=False).to_csv(OUT / "merchant_review.csv")
    segments = {}
    for k, g in review.groupby("first_visit"):
        segments["first" if k else "repeat"] = {
            "rows": len(g),
            "frauds": int(g.fraud.sum()),
            "alerts": int(g.alert.sum()),
            "detected": int(g.detected.sum()),
        }
    test = matrix(te, categories)
    sample = test.sample(2000, random_state=42)
    contrib = model.predict(sample, pred_contrib=True, num_threads=2)
    require(
        np.allclose(contrib.sum(axis=1), model.predict(sample, raw_score=True, num_threads=2)),
        "SHAP mismatch",
    )
    imp = dict(zip(FIELDS, np.abs(contrib[:, :-1]).mean(axis=0).tolist(), strict=True))
    report = {
        "train_rows": len(tr),
        "tuning_ap": comparison,
        "config": best,
        "trials": [{"params": r.params, "ap": r.value} for r in study.trials],
        "validation": evaluate(y, vs, cut),
        "test": evaluate(actual, pred, cut),
        "test_brier_raw": float(brier_score_loss(actual, model.predict(test, num_threads=2))),
        "test_brier_calibrated": float(brier_score_loss(actual, pred)),
        "segments": segments,
        "shap": dict(sorted(imp.items(), key=lambda item: -item[1])),
    }
    joblib.dump(bundle, OUT / "challenger.joblib")
    (OUT / "results.json").write_text(json.dumps(report, indent=2))
    return report
