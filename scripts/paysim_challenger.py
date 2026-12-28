"""PaySim challenger. Opening balance is assumed available at request time."""

import json
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import optuna
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from scripts import paysim_benchmark as base
from scripts.preprocess import export, literal, require

OUT = base.ROOT / "artifacts/paysim_challenger"
SOURCE = base.ROOT / "data/silver/paysim/transactions.parquet"
COLS = [
    "amount",
    "opening",
    "balance_gap",
    "exact_debit",
    "dest_count",
    "dest_unique_senders",
    "dest_count_24",
    "dest_mean_24",
    "dest_recency",
    "sender_count",
    "sender_recency",
] + ["op_" + op for op in base.OPS]


def feature_sql(source):
    indicators = ", ".join(f"(type='{op}')::INTEGER AS op_{op}" for op in base.OPS)
    return f"""
        SELECT split,step,isFraud AS target,amount,oldbalanceOrg AS opening,
          oldbalanceOrg-amount AS balance_gap,
          (oldbalanceOrg=amount AND type<>'CASH_IN')::INTEGER AS exact_debit,
          count(*) OVER dest AS dest_count,
          count(distinct nameOrig) OVER dest AS dest_unique_senders,
          count(*) OVER recent AS dest_count_24, avg(amount) OVER recent AS dest_mean_24,
          step-max(step) OVER dest AS dest_recency,
          count(*) OVER sender AS sender_count,step-max(step) OVER sender AS sender_recency,
          {indicators}
        FROM {source}
        WINDOW dest AS (PARTITION BY nameDest ORDER BY step RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
               recent AS (PARTITION BY nameDest ORDER BY step RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING),
               sender AS (PARTITION BY nameOrig ORDER BY step RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    """


def read(db, path, condition):
    cols = ", ".join(f"coalesce({c}::FLOAT,-1) AS {c}" for c in COLS)
    data = db.execute(f"SELECT {cols}, target FROM {literal(path)} WHERE {condition}").fetchnumpy()
    y = data.pop("target")
    return np.column_stack(list(data.values())), y


def fit(x, y, params):
    model = CatBoostClassifier(
        **params,
        random_seed=42,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
        loss_function="Logloss",
    )
    return model.fit(x, y)


def calibrate(cal, raw):
    return cal.predict_proba(raw.reshape(-1, 1))[:, 1]


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        path = OUT / "features.parquet"
        with duckdb.connect(
            config={
                "threads": 1,
                "memory_limit": "1100MB",
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db:
            print("Building prior-only destination histories", flush=True)
            export(db, feature_sql(literal(SOURCE)), path)
            totals = db.execute(f"""SELECT split,count(*),sum(target) FROM {literal(path)}
                GROUP BY split ORDER BY split""").fetchall()
            require(
                totals
                == [("test", 918617, 4006), ("train", 4463587, 3643), ("validation", 980416, 564)],
                "Unexpected snapshot",
            )
            # Use a temporal tail of training for calibration, without downsampling.
            train = "split='train' AND step<=280"
            x, y = read(db, path, train)
            xc, yc = read(db, path, "split='train' AND step>280")
            v, z = read(db, path, "split='validation'")
            require(len(np.unique(yc)) == 2, "Calibration needs both classes")
            rng = np.random.default_rng(42)
            idx = np.concatenate(
                [np.flatnonzero(y), rng.choice(np.flatnonzero(y == 0), 200000, replace=False)]
            )
            rng.shuffle(idx)
            sx, sy = x[idx], y[idx]
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4),
            )

            def objective(trial):
                params = {
                    "depth": trial.suggest_int("depth", 4, 7),
                    "iterations": trial.suggest_int("iterations", 40, 100, step=20),
                    "learning_rate": trial.suggest_float("learning_rate", 0.06, 0.25, log=True),
                    "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 12, log=True),
                }
                m = fit(sx, sy, params)
                return average_precision_score(z, m.predict_proba(v)[:, 1])

            study.optimize(objective, n_trials=8)
            print("Refitting best configuration", study.best_params, flush=True)
            model = fit(x, y, study.best_params)
            raw = model.predict(xc, prediction_type="RawFormulaVal")
            cal = LogisticRegression().fit(raw.reshape(-1, 1), yc)
            require(cal.coef_[0, 0] > 0, "Unexpected calibration slope")

            def predict(a):
                return calibrate(cal, model.predict(a, prediction_type="RawFormulaVal"))

            vs = predict(v)
            cutoff = base.threshold(z, vs)
            val = base.metrics(z, vs, cutoff, v[:, 0])
            baseline = json.loads((base.OUT / "results.json").read_text())
            report = {
                "assumption": "Origin opening balance available before authorization",
                "train_rows": len(y),
                "calibration_rows": len(yc),
                "calibration_positives": int(yc.sum()),
                "tuning_rows": len(sy),
                "parameters": study.best_params,
                "trials": [{"params": t.params, "validation_ap": t.value} for t in study.trials],
                "baseline_validation": baseline["validation"][baseline["winner"]],
                "validation": val,
                "validation_brier_before": float(brier_score_loss(z, model.predict_proba(v)[:, 1])),
                "validation_brier_after": float(brier_score_loss(z, vs)),
            }
            del x, xc
            sx = v = None
            xt, yt = read(db, path, "split='test'")
            test = base.metrics(yt, predict(xt), cutoff, xt[:, 0])
            report["test"] = test
            sample = xt[rng.choice(len(yt), 5000, replace=False)]
            shap = model.get_feature_importance(Pool(sample), type="ShapValues", thread_count=2)
            require(
                np.allclose(
                    shap.sum(axis=1), model.predict(sample, prediction_type="RawFormulaVal")
                ),
                "SHAP reconstruction failed",
            )
            importance = np.abs(shap[:, :-1]).mean(axis=0)
            report["mean_abs_shap"] = dict(
                sorted(zip(COLS, importance.tolist(), strict=True), key=lambda pair: -pair[1])
            )
            joblib.dump(
                {"model": model, "calibrator": cal, "threshold": cutoff, "features": COLS},
                OUT / "challenger.joblib",
            )
            (OUT / "results.json").write_text(json.dumps(report, indent=2))
            return report
