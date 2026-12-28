"""IEEE-CIS Fraud Detection adapter: loading, feature engineering, chronological splits, and training."""

import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from fraud_detection.explain import global_feature_importance
from fraud_detection.fast_training import (
    FAST_MODELS,
    PACKAGES,
    check_device,
    dump_model,
    write_json,
)
from fraud_detection.risk import (
    choose_cost_threshold,
    compute_calibration_summary,
    estimate_business_impact,
)
from fraud_detection.training import choose_threshold, evaluate

IEEE_TARGET = "isFraud"
IEEE_ID = "TransactionID"
IEEE_REQUIRED = ("TransactionDT", "TransactionAmt")
IEEE_ENGINEERED = (
    "log_amount",
    "amt_cents",
    "hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "missing_count",
    "email_domain_match",
    "card_missing_count",
)
IEEE_KNOWN_CATEGORICAL = {
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "DeviceType", "DeviceInfo",
    "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29",
    "id_30", "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38",
}


def downcast_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory footprint of large IEEE-CIS numeric tables."""
    out = frame.copy()
    for col in out.select_dtypes(include=["float64"]).columns:
        out[col] = out[col].astype(np.float32)
    for col in out.select_dtypes(include=["int64"]).columns:
        if col == IEEE_TARGET or col == IEEE_ID:
            continue
        col_min, col_max = out[col].min(), out[col].max()
        if np.iinfo(np.int32).min <= col_min and col_max <= np.iinfo(np.int32).max:
            out[col] = out[col].astype(np.int32)
    return out


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported IEEE-CIS file format: {path.suffix}. Use .csv or .parquet.")


def resolve_ieee_paths(data: str | Path, identity: str | Path | None = None) -> tuple[Path, Path | None]:
    """Accept either a directory containing train_transaction.* or a direct file path."""
    path = Path(data)
    if path.is_dir():
        tx_path = None
        for candidate in ("train_transaction.parquet", "train_transaction.csv"):
            if (path / candidate).is_file():
                tx_path = path / candidate
                break
        if tx_path is None:
            raise FileNotFoundError(
                f"No train_transaction.csv or train_transaction.parquet found in {path}."
            )
        id_path = Path(identity) if identity else None
        if id_path is None:
            for candidate in ("train_identity.parquet", "train_identity.csv"):
                if (path / candidate).is_file():
                    id_path = path / candidate
                    break
        return tx_path, id_path
    if not path.is_file():
        raise FileNotFoundError(f"IEEE-CIS transaction file not found: {path}")
    id_path = Path(identity) if identity else None
    if id_path is not None and not id_path.is_file():
        raise FileNotFoundError(f"IEEE-CIS identity file not found: {id_path}")
    return path, id_path


def load_ieee_dataset(
    data: str | Path,
    identity: str | Path | None = None,
    sample_rows: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Load and validate IEEE-CIS transaction (+ optional identity) data."""
    tx_path, id_path = resolve_ieee_paths(data, identity)
    tx = _read_table(tx_path)
    required = {*IEEE_REQUIRED, IEEE_TARGET}
    missing = required - set(tx.columns)
    if missing:
        raise ValueError(f"IEEE-CIS dataset missing required columns: {sorted(missing)}")
    if (pd.to_numeric(tx["TransactionDT"], errors="coerce") < 0).any():
        raise ValueError("TransactionDT must be nonnegative.")
    if (pd.to_numeric(tx["TransactionAmt"], errors="coerce") < 0).any():
        raise ValueError("TransactionAmt must be nonnegative.")
    if not tx["TransactionDT"].notna().all() or not tx["TransactionAmt"].notna().all():
        raise ValueError("TransactionDT and TransactionAmt cannot contain missing values.")
    if not np.isfinite(tx[["TransactionDT", "TransactionAmt"]].to_numpy(dtype=float)).all():
        raise ValueError("TransactionDT and TransactionAmt must contain finite values.")
    if not tx[IEEE_TARGET].isin([0, 1]).all() or tx[IEEE_TARGET].nunique() != 2:
        raise ValueError("isFraud must contain both 0 (legitimate) and 1 (fraud).")

    identity_matched = 0
    if id_path is not None:
        id_df = _read_table(id_path)
        if IEEE_ID not in tx.columns or IEEE_ID not in id_df.columns:
            raise ValueError("TransactionID is required in both tables to join identity data.")
        if id_df[IEEE_ID].duplicated().any():
            raise ValueError("train_identity contains duplicate TransactionID values.")
        overlap = [c for c in id_df.columns if c != IEEE_ID and c in tx.columns]
        if overlap:
            id_df = id_df.drop(columns=overlap)
        tx = tx.merge(id_df, on=IEEE_ID, how="left")
        id_cols = [c for c in id_df.columns if c != IEEE_ID]
        if id_cols:
            identity_matched = int(tx[id_cols].notna().any(axis=1).sum())

    tx = tx.drop(columns=[IEEE_ID], errors="ignore")
    tx[IEEE_TARGET] = tx[IEEE_TARGET].astype(int)
    original_rows = len(tx)
    if sample_rows is not None:
        if sample_rows < 50:
            raise ValueError("sample_rows must be at least 50.")
        if sample_rows < len(tx):
            # Take the most recent window chronologically to preserve temporal evaluation realism.
            tx = tx.sort_values("TransactionDT", kind="mergesort").tail(sample_rows).reset_index(drop=True)
    if tx[IEEE_TARGET].value_counts().min() < 20:
        raise ValueError("Need at least 20 examples of each class for reliable splits.")

    tx = downcast_frame(tx)
    raw_features = [c for c in tx.columns if c != IEEE_TARGET]
    categorical_cols = [
        c for c in raw_features
        if c in IEEE_KNOWN_CATEGORICAL
        or pd.api.types.is_object_dtype(tx[c])
        or pd.api.types.is_string_dtype(tx[c])
        or isinstance(tx[c].dtype, pd.CategoricalDtype)
    ]
    numeric_cols = [c for c in raw_features if c not in set(categorical_cols)]
    time_span_days = float((tx["TransactionDT"].max() - tx["TransactionDT"].min()) / 86400.0)
    summary = {
        "dataset_type": "ieee",
        "input_rows": original_rows,
        "unique_rows": len(tx),
        "duplicate_rows_removed": 0,
        "identity_joined": id_path is not None,
        "identity_match_rows": identity_matched,
        "identity_match_rate": float(identity_matched / original_rows) if original_rows else 0.0,
        "feature_count_raw": len(raw_features),
        "numeric_feature_count": len(numeric_cols),
        "categorical_feature_count": len(categorical_cols),
        "fraud_count": int(tx[IEEE_TARGET].sum()),
        "fraud_prevalence": float(tx[IEEE_TARGET].mean()),
        "time_span_days": time_span_days,
        "amount_mean": float(tx["TransactionAmt"].mean()),
        "amount_median": float(tx["TransactionAmt"].median()),
        "fraud_amount_total": float(tx.loc[tx[IEEE_TARGET] == 1, "TransactionAmt"].sum()),
    }
    return tx, summary


def _infer_column_types(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    raw_features = [c for c in frame.columns if c != IEEE_TARGET]
    cat_cols = [
        c for c in raw_features
        if c in IEEE_KNOWN_CATEGORICAL
        or pd.api.types.is_object_dtype(frame[c])
        or pd.api.types.is_string_dtype(frame[c])
        or isinstance(frame[c].dtype, pd.CategoricalDtype)
    ]
    num_cols = [c for c in raw_features if c not in set(cat_cols)]
    return num_cols, cat_cols


def engineer_ieee_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Stateless, leakage-free row-level feature engineering for IEEE-CIS."""
    df = frame.copy()
    amt = pd.to_numeric(df["TransactionAmt"], errors="coerce").clip(lower=0.0).astype(np.float32)
    dt = pd.to_numeric(df["TransactionDT"], errors="coerce").clip(lower=0.0).astype(np.float64)
    hour = np.floor((dt / 3600.0) % 24.0).astype(np.float32)
    df["log_amount"] = np.log1p(amt).astype(np.float32)
    df["amt_cents"] = np.round((amt - np.floor(amt)) * 100.0).astype(np.float32) / np.float32(100.0)
    df["hour"] = hour
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["day_of_week"] = np.floor((dt / 86400.0) % 7.0).astype(np.float32)
    df["missing_count"] = df.isna().sum(axis=1).astype(np.float32)
    if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
        p = df["P_emaildomain"].astype("string")
        r = df["R_emaildomain"].astype("string")
        both_present = p.notna() & r.notna()
        match = np.where(both_present, (p == r).astype(np.float32), np.float32(-1.0))
        df["email_domain_match"] = match.astype(np.float32)
    else:
        df["email_domain_match"] = np.float32(-1.0)
    card_cols = [c for c in ("card1", "card2", "card3", "card4", "card5", "card6") if c in df.columns]
    if card_cols:
        df["card_missing_count"] = df[card_cols].isna().sum(axis=1).astype(np.float32)
    else:
        df["card_missing_count"] = np.float32(0.0)
    return df


def _to_str_df(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype("object").where(frame.notna(), "__MISSING__").astype(str)


def build_ieee_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    for_linear: bool = False,
) -> Pipeline:
    """Build a leak-free feature engineering + preprocessing pipeline."""
    eng_num_cols = list(numeric_cols) + [c for c in IEEE_ENGINEERED if c not in numeric_cols]
    transformers = []
    if for_linear:
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, eng_num_cols))
        if categorical_cols:
            cat_pipe = Pipeline([
                ("str", FunctionTransformer(_to_str_df, validate=False, feature_names_out="one-to-one")),
                ("encode", OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float32
                )),
                ("scale", StandardScaler()),
            ])
            transformers.append(("cat", cat_pipe, categorical_cols))
    else:
        # Tree boosters (XGBoost/LightGBM) handle NaN natively; pass numeric features straight through.
        transformers.append(("num", "passthrough", eng_num_cols))
        if categorical_cols:
            cat_pipe = Pipeline([
                ("str", FunctionTransformer(_to_str_df, validate=False, feature_names_out="one-to-one")),
                ("encode", OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float32
                )),
            ])
            transformers.append(("cat", cat_pipe, categorical_cols))
    return Pipeline([
        ("engineer", FunctionTransformer(
            engineer_ieee_features, validate=False, feature_names_out=None
        )),
        ("columns", ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)),
    ])


def split_ieee_dataset(frame: pd.DataFrame, strategy: str = "time", seed: int = 42):
    """Split IEEE-CIS into (train, validation, test, fit, stopping).

    ``strategy="time"`` performs a strict chronological 70/15/15 split with the
    boosting early-stopping slice drawn from the latest 15% of ``train``.
    """
    if strategy not in {"time", "stratified"}:
        raise ValueError("Split strategy must be 'time' or 'stratified'.")
    if strategy == "time":
        ordered = frame.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
        n = len(ordered)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)
        train = ordered.iloc[:train_end]
        validation = ordered.iloc[train_end:val_end]
        test = ordered.iloc[val_end:]
        fit_end = int(len(train) * 0.85)
        fit = train.iloc[:fit_end]
        stopping = train.iloc[fit_end:]
    else:
        train, remainder = train_test_split(
            frame, test_size=0.30, random_state=seed, stratify=frame[IEEE_TARGET]
        )
        validation, test = train_test_split(
            remainder, test_size=0.50, random_state=seed, stratify=remainder[IEEE_TARGET]
        )
        fit, stopping = train_test_split(
            train, test_size=0.15, random_state=seed, stratify=train[IEEE_TARGET]
        )
    for name, part in [("train", train), ("validation", validation),
                       ("test", test), ("fit", fit), ("stopping", stopping)]:
        if part[IEEE_TARGET].nunique() < 2:
            raise ValueError(
                f"Split '{name}' does not contain both classes under strategy='{strategy}'."
            )
    return train, validation, test, fit, stopping


def validate_ieee_features(frame: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """Validate and align incoming IEEE-CIS transaction rows to the trained schema."""
    if len(frame) == 0:
        raise ValueError("At least one transaction is required.")
    for col in IEEE_REQUIRED:
        if col not in frame.columns:
            raise ValueError(f"Missing required IEEE-CIS feature: {col}")
        values = pd.to_numeric(frame[col], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{col} must contain only finite, non-missing numbers.")
        if (values < 0).any():
            raise ValueError(f"{col} must be nonnegative.")
    unexpected = set(frame.columns) - set(expected_features)
    if unexpected:
        raise ValueError(f"Unexpected columns in IEEE-CIS input: {sorted(unexpected)[:5]}")
    aligned = frame.copy()
    for col in expected_features:
        if col not in aligned.columns:
            aligned[col] = np.nan
    return aligned.loc[:, expected_features]


def _hash_path(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_ieee_run(
    data: str | Path,
    output: str | Path,
    identity: str | Path | None = None,
    seed: int = 42,
    jobs: int = 2,
    min_precision: float = 0.80,
    device: str = "cpu",
    models=FAST_MODELS,
    max_trees: int = 400,
    patience: int = 30,
    split_strategy: str = "time",
    sample_rows: int | None = None,
    calibrate: bool = False,
    fp_cost: float = 10.0,
    resume: bool = False,
):
    """Validate IEEE-CIS data once and prepare resumable staged training state."""
    if not 0 < min_precision <= 1 or jobs < 1:
        raise ValueError("Minimum precision must be in (0, 1] and jobs must be positive.")
    models = tuple(models)
    if not models or len(set(models)) != len(models) or set(models) - set(FAST_MODELS):
        raise ValueError(f"Choose unique models from {FAST_MODELS}.")
    if max_trees < 1 or patience < 1:
        raise ValueError("max_trees and patience must be positive.")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be auto, cpu or cuda.")
    if fp_cost < 0:
        raise ValueError("fp_cost must be nonnegative.")
    if "xgboost" in models:
        device = check_device(device, seed)
    elif device == "auto":
        device = "cpu"

    start = time.perf_counter()
    tx_path, id_path = resolve_ieee_paths(data, identity)
    output = Path(output)
    digest = _hash_path(tx_path)
    id_digest = _hash_path(id_path) if id_path else None
    source_hash = hashlib.sha256()
    for name in ("ieee.py", "risk.py", "explain.py", "training.py"):
        source_hash.update(Path(__file__).with_name(name).read_bytes())
    packages = {p: version(p) for p in PACKAGES}
    config = {
        "dataset_type": "ieee",
        "seed": seed, "jobs": jobs, "min_precision": min_precision,
        "device": device, "models": list(models), "max_trees": max_trees,
        "patience": patience, "split_strategy": split_strategy,
        "sample_rows": sample_rows, "calibrate": calibrate, "fp_cost": fp_cost,
        "dataset_sha256": digest, "identity_sha256": id_digest,
        "source_sha256": source_hash.hexdigest(), "packages": packages,
        "python": platform.python_version(),
    }
    manifest_path = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise ValueError("Output directory must be empty; use --resume or a new run directory.")
        if not manifest_path.exists():
            raise ValueError("Cannot resume: run_config.json is missing. Use a new directory.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config"] != config:
            raise ValueError("Cannot resume: data, code, settings or versions changed.")
    else:
        manifest = {"version": datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"), "config": config}

    print("Loading and validating IEEE-CIS dataset...", flush=True)
    frame, summary = load_ieee_dataset(tx_path, id_path, sample_rows=sample_rows, seed=seed)
    num_cols, cat_cols = _infer_column_types(frame)
    features = [c for c in frame.columns if c != IEEE_TARGET]
    training, validation, test, fit, stopping = split_ieee_dataset(
        frame, strategy=split_strategy, seed=seed
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    write_json(manifest_path, manifest)
    print(
        f"Ready: {len(frame):,} rows, {len(features)} raw features "
        f"({len(cat_cols)} categorical), split={split_strategy}.",
        flush=True,
    )
    return {
        "config": config, "output": output, "manifest": manifest, "summary": summary,
        "features": features, "numeric_cols": num_cols, "categorical_cols": cat_cols,
        "training": training, "validation": validation, "test": test,
        "fit": fit, "stopping": stopping, "results": {},
        "preparation_seconds": time.perf_counter() - start,
    }


def fit_ieee_model(state, name: str):
    """Fit and checkpoint one IEEE-CIS model."""
    config, output = state["config"], state["output"]
    if name not in config["models"]:
        raise ValueError(f"Model {name} was not configured for this run.")
    checkpoint = output / "checkpoints" / f"{name}.joblib"
    if checkpoint.exists():
        result = joblib.load(checkpoint)
        state["results"][name] = result
        print(f"Reused completed checkpoint: {name}", flush=True)
        return result["validation"]
    if (output / "report.json").exists():
        raise ValueError("Completed run cannot be retrained. Use a new directory.")

    features = state["features"]
    num_cols, cat_cols = state["numeric_cols"], state["categorical_cols"]
    seed, jobs = config["seed"], config["jobs"]
    fit, stopping, training = state["fit"], state["stopping"], state["training"]
    validation = state["validation"]

    common = {"n_estimators": config["max_trees"], "learning_rate": 0.05,
              "n_jobs": jobs, "random_state": seed}
    if name == "logistic_regression":
        pre = build_ieee_preprocessor(num_cols, cat_cols, for_linear=True)
        pipeline = Pipeline([
            ("prep", pre),
            ("model", LogisticRegression(C=0.5, max_iter=500, tol=1e-3, random_state=seed)),
        ])
    elif name == "xgboost":
        pre = build_ieee_preprocessor(num_cols, cat_cols, for_linear=False)
        pipeline = Pipeline([
            ("prep", pre),
            ("model", XGBClassifier(
                **common, tree_method="hist", device=config["device"],
                max_depth=6, subsample=0.8, colsample_bytree=0.8,
                max_bin=256, eval_metric="aucpr", early_stopping_rounds=config["patience"],
            )),
        ])
    else:
        pre = build_ieee_preprocessor(num_cols, cat_cols, for_linear=False)
        pipeline = Pipeline([
            ("prep", pre),
            ("model", LGBMClassifier(
                **common, num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                max_bin=255, metric="average_precision", verbosity=-1,
                deterministic=True, force_col_wise=True,
            )),
        ])

    print(f"Training IEEE-CIS {name} on {config['device'] if name == 'xgboost' else 'cpu'}...", flush=True)
    start = time.perf_counter()
    with threadpool_limits(limits=jobs):
        if name == "logistic_regression":
            pipeline.fit(training[features], training[IEEE_TARGET])
            best_iteration = None
        else:
            prep = pipeline.named_steps["prep"]
            estimator = pipeline.named_steps["model"]
            x_fit = prep.fit_transform(fit[features], fit[IEEE_TARGET])
            x_stop = prep.transform(stopping[features])
            options = {"eval_set": [(x_stop, stopping[IEEE_TARGET])]}
            if name == "xgboost":
                options["verbose"] = False
            else:
                options["callbacks"] = [early_stopping(
                    config["patience"], first_metric_only=True, verbose=False
                )]
            estimator.fit(x_fit, fit[IEEE_TARGET], **options)
            best_iteration = (
                int(estimator.best_iteration) + 1 if name == "xgboost"
                else int(estimator.best_iteration_)
            )
    elapsed = time.perf_counter() - start
    if name == "xgboost":
        pipeline.set_params(model__device="cpu")

    # Optional Platt scaling fitted on the held-out early-stopping slice (not validation/test!).
    final_model = pipeline
    if config.get("calibrate"):
        try:
            from sklearn.frozen import FrozenEstimator
            cal = CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid")
        except ImportError:
            cal = CalibratedClassifierCV(pipeline, method="sigmoid", cv="prefit")
        cal.fit(stopping[features], stopping[IEEE_TARGET])
        final_model = cal

    scores = final_model.predict_proba(validation[features])[:, 1]
    threshold, met = choose_threshold(validation[IEEE_TARGET], scores, config["min_precision"])
    cost_threshold, expected_val_cost = choose_cost_threshold(
        validation[IEEE_TARGET], scores, validation["TransactionAmt"], fp_cost=config["fp_cost"]
    )
    row = {
        "model": name,
        **evaluate(validation[IEEE_TARGET], scores, threshold),
        "precision_target_met": met,
        "training_seconds": elapsed,
        "best_iteration": best_iteration,
        "cost_optimal_threshold": cost_threshold,
        "expected_validation_cost": expected_val_cost,
        "brier_score": compute_calibration_summary(validation[IEEE_TARGET], scores)["brier_score"],
    }
    result = {"pipeline": final_model, "threshold": threshold,
              "cost_optimal_threshold": cost_threshold, "validation": row}
    dump_model(checkpoint, result)
    state["results"][name] = result
    print(
        f"Saved {name}: {elapsed:.2f}s, val AP={row['average_precision']:.4f}, "
        f"Brier={row['brier_score']:.4f}, trees={best_iteration}",
        flush=True,
    )
    return row


def finish_ieee_run(state):
    """Evaluate all configured IEEE-CIS models on held-out test, explain, and export."""
    output, config = state["output"], state["config"]
    if (output / "report.json").exists():
        print("Run already complete; returning saved metrics without re-evaluating test.")
        return json.loads((output / "report.json").read_text(encoding="utf-8"))
    missing = set(config["models"]) - set(state["results"])
    if missing:
        raise ValueError(f"Train the remaining models before evaluation: {sorted(missing)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

    features = state["features"]
    rows = [state["results"][name]["validation"] for name in config["models"]]
    selected = max(rows, key=lambda r: r["average_precision"])["model"]
    test = state["test"]
    test_rows = []
    fig, axis = plt.subplots(figsize=(8, 6))
    for name in config["models"]:
        result = state["results"][name]
        pipeline, threshold = result["pipeline"], result["threshold"]
        pipeline.predict_proba(test[features].iloc[:min(100, len(test))])
        start = time.perf_counter()
        scores = pipeline.predict_proba(test[features])[:, 1]
        seconds = time.perf_counter() - start
        cal = compute_calibration_summary(test[IEEE_TARGET], scores)
        impact = estimate_business_impact(
            test[IEEE_TARGET], scores, threshold,
            amounts=test["TransactionAmt"], fp_cost=config["fp_cost"],
        )
        test_rows.append({
            "model": name,
            **evaluate(test[IEEE_TARGET], scores, threshold),
            "brier_score": cal["brier_score"],
            "business_impact": impact,
            "prediction_seconds": seconds,
            "batch_transactions_per_second": len(test) / seconds,
            "amortized_ms_per_transaction": seconds * 1000 / len(test),
        })
        PrecisionRecallDisplay.from_predictions(test[IEEE_TARGET], scores, name=name, ax=axis)
        cm_fig, cm_axis = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            test[IEEE_TARGET], scores >= threshold, labels=[0, 1],
            display_labels=["Legitimate", "Fraud"], ax=cm_axis, colorbar=False,
        )
        cm_axis.set_title(name)
        cm_fig.tight_layout()
        cm_fig.savefig(output / f"confusion_{name}.png", dpi=140)
        plt.close(cm_fig)
    axis.axhline(test[IEEE_TARGET].mean(), linestyle="--", color="gray", label="Prevalence")
    axis.set_title("IEEE-CIS held-out test precision-recall comparison")
    axis.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output / "precision_recall.png", dpi=140)
    plt.close(fig)

    selected_result = state["results"][selected]
    selected_pipeline = selected_result["pipeline"]
    selected_scores = selected_pipeline.predict_proba(test[features])[:, 1]
    selected_calibration = compute_calibration_summary(test[IEEE_TARGET], selected_scores)
    importance = global_feature_importance(selected_pipeline, test[features], top_k=20)
    if importance:
        imp_fig, imp_ax = plt.subplots(figsize=(8, 6))
        top = importance[::-1]
        imp_ax.barh([item["feature"] for item in top],
                    [item["mean_abs_contribution"] for item in top],
                    color="#7a9e55")
        imp_ax.set_title(f"Top feature contributions ({selected})")
        imp_ax.set_xlabel("Mean |TreeSHAP / linear contribution|")
        imp_fig.tight_layout()
        imp_fig.savefig(output / "feature_importance.png", dpi=140)
        plt.close(imp_fig)

    validation_table, test_table = pd.DataFrame(rows), pd.DataFrame(test_rows)
    validation_table.to_csv(output / "validation_metrics.csv", index=False)
    test_table.drop(columns=["business_impact"]).to_csv(output / "test_metrics.csv", index=False)
    test_table.drop(columns=["business_impact"]).merge(
        validation_table[["model", "training_seconds", "best_iteration"]], on="model"
    ).to_csv(output / "comparison.csv", index=False)

    artifact = {
        "pipeline": selected_pipeline,
        "threshold": selected_result["threshold"],
        "cost_optimal_threshold": selected_result["cost_optimal_threshold"],
        "features": features,
        "dataset_type": "ieee",
        "model_name": selected,
        "version": state["manifest"]["version"],
    }
    dump_model(output / "model.joblib", artifact)
    sample = test[features].iloc[:32]
    reloaded = joblib.load(output / "model.joblib")
    before = artifact["pipeline"].predict_proba(sample)[:, 1]
    after = reloaded["pipeline"].predict_proba(sample)[:, 1]
    np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(before >= artifact["threshold"], after >= artifact["threshold"])

    splits = {
        name: {"rows": len(state[key]), "frauds": int(state[key][IEEE_TARGET].sum())}
        for name, key in [("train", "training"), ("validation", "validation"),
                          ("test", "test"), ("boost_fit", "fit"), ("boost_stopping", "stopping")]
    }
    baseline = evaluate(test[IEEE_TARGET], np.zeros(len(test)), 0.5)
    report = {
        "version": artifact["version"],
        "dataset_type": "ieee",
        "selected_model": selected,
        "mode": "fast",
        "selection_metric": "validation average_precision",
        "threshold_policy": "Maximum validation recall at minimum precision; fallback maximum F1.",
        "minimum_validation_precision": config["min_precision"],
        "cost_optimal_threshold": selected_result["cost_optimal_threshold"],
        "calibrated": bool(config.get("calibrate")),
        "calibration": selected_calibration,
        "feature_importance": importance,
        "dataset": {**state["summary"], "sha256": config["dataset_sha256"]},
        "splits": splits,
        "seed": config["seed"],
        "jobs": config["jobs"],
        "split_strategy": (
            "chronological 70/15/15 sorted by TransactionDT"
            if config["split_strategy"] == "time"
            else "stratified random 70/15/15"
        ),
        "stopping_policy": (
            "last 15% of training chronologically"
            if config["split_strategy"] == "time"
            else "15% of training stratified"
        ),
        "training_devices": {
            n: config["device"] if n == "xgboost" else "cpu" for n in config["models"]
        },
        "export_device": "cpu",
        "configuration": config,
        "preparation_seconds": state["preparation_seconds"],
        "total_model_fit_seconds": sum(r["training_seconds"] for r in rows),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": config["packages"],
        },
        "validation": rows,
        "test": test_rows,
        "all_legitimate_baseline": baseline,
        "limitations": [
            "IEEE-CIS is a historical Vesta e-commerce dataset; performance can shift over time.",
            "Card-level rolling velocity aggregations require an online feature store at serving time.",
            "Unless --calibrate is enabled, tree scores are uncalibrated rankings.",
            "Dollar savings use configured review cost rather than live chargeback operational costs.",
        ],
    }
    selected_metrics = next(r for r in test_rows if r["model"] == selected)
    (output / "requirements-model.txt").write_text(
        "\n".join(f"{p}=={v}" for p, v in config["packages"].items()) + "\n", encoding="utf-8"
    )
    examples = test.groupby(IEEE_TARGET, sort=True).head(4)
    write_json(output / "demo_samples.json", {
        "version": artifact["version"],
        "dataset_type": "ieee",
        "note": "Curated held-out IEEE-CIS examples, not representative traffic.",
        "examples": [
            {
                "label": int(row[IEEE_TARGET]),
                "transaction": {
                    k: (None if pd.isna(v) else float(v) if isinstance(v, (int, float, np.number)) else str(v))
                    for k, v in row[features].items()
                },
            }
            for _, row in examples.iterrows()
        ],
    })
    (output / "resume_bullets.md").write_text(
        _ieee_resume_text(report, selected_metrics), encoding="utf-8"
    )
    write_json(output / "report.json", report)
    print(f"Selected IEEE-CIS model by validation AP: {selected}. Saved to {output.resolve()}")
    return report


def _ieee_resume_text(report: dict, metrics: dict) -> str:
    test = report["splits"]["test"]
    impact = metrics["business_impact"]
    return (
        "# Measured IEEE-CIS project results\n\n"
        f"Run: {report['version']}; dataset SHA-256: {report['dataset']['sha256']}\n\n"
        f"- Built a leakage-aware IEEE-CIS fraud detection pipeline ({report['split_strategy']}) "
        f"across {report['dataset']['unique_rows']:,} transactions with engineered temporal/amount/missingness "
        f"features and native TreeSHAP explanations; selected {report['selected_model']} achieving "
        f"{metrics['average_precision']:.3f} test AP, {metrics['precision']:.1%} precision, "
        f"{metrics['recall']:.1%} recall, and Brier {metrics['brier_score']:.4f} on {test['rows']:,} "
        f"future held-out transactions ({test['frauds']:,} frauds).\n"
        f"- Estimated fraud prevented: ${impact['fraud_amount_prevented']:,.2f} vs "
        f"${impact['false_alert_review_cost']:,.2f} review cost (net savings "
        f"${impact['net_savings_vs_no_model']:,.2f} vs no model).\n"
    )


def train_ieee_fast(data, output, **options):
    state = prepare_ieee_run(data, output, **options)
    for name in state["config"]["models"]:
        fit_ieee_model(state, name)
    return finish_ieee_run(state)
