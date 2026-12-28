"""Zero-extra-dependency per-transaction feature attribution (TreeSHAP / linear)."""

import numpy as np
import pandas as pd


def _unwrap_pipeline(pipeline):
    """Return ``(preprocessing_steps, estimator)`` even for calibrated wrappers."""
    if hasattr(pipeline, "named_steps"):
        steps = list(pipeline.steps[:-1])
        estimator = pipeline.steps[-1][1]
    else:
        steps = []
        estimator = pipeline
    # Unwrap CalibratedClassifierCV so TreeSHAP/linear math runs on the fitted base model.
    if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
        estimator = estimator.calibrated_classifiers_[0].estimator
        if hasattr(estimator, "named_steps"):
            steps = steps + list(estimator.steps[:-1])
            estimator = estimator.steps[-1][1]
    return steps, estimator


def _transform_and_names(steps, frame: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    current = frame
    display_frame = frame
    names = list(frame.columns)
    for _, step in steps:
        if hasattr(step, "get_feature_names_out"):
            # ColumnTransformer computes exact output names without input args.
            if type(step).__name__ == "ColumnTransformer":
                try:
                    names = [str(n) for n in step.get_feature_names_out()]
                except (TypeError, ValueError):
                    pass
            else:
                try:
                    names = [str(n) for n in step.get_feature_names_out(names)]
                except (TypeError, ValueError):
                    try:
                        names = [str(n) for n in step.get_feature_names_out()]
                    except (TypeError, ValueError):
                        pass
        current = step.transform(current)
        if isinstance(current, pd.DataFrame):
            display_frame = current
            names = list(current.columns)
    # Strip sklearn ColumnTransformer prefixes like "num__" / "cat__" for cleaner UI labels.
    cleaned = [n.split("__", 1)[1] if "__" in n else n for n in names]
    matrix = np.asarray(current, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if len(cleaned) != matrix.shape[1]:
        cleaned = [f"f_{i}" for i in range(matrix.shape[1])]
    return matrix, cleaned, display_frame


def _unwrap_all_steps(pipeline):
    """Flatten nested sklearn Pipelines (e.g. ``prep`` -> ``engineer``, ``columns``)."""
    raw_steps, estimator = _unwrap_pipeline(pipeline)
    flat = []
    for name, step in raw_steps:
        if hasattr(step, "steps"):
            flat.extend(step.steps)
        else:
            flat.append((name, step))
    return flat, estimator


def compute_contributions(pipeline, frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Compute exact per-feature log-odds contributions for supported estimators.

    Supports XGBoost (native TreeSHAP), LightGBM (native TreeSHAP), and
    Logistic Regression (exact linear contributions).
    """
    steps, estimator = _unwrap_all_steps(pipeline)
    matrix, names, _ = _transform_and_names(steps, frame)
    cls_name = type(estimator).__name__
    if cls_name == "XGBClassifier" or hasattr(estimator, "get_booster"):
        import xgboost as xgb

        dmatrix = xgb.DMatrix(np.asarray(matrix, dtype=np.float32))
        contribs = estimator.get_booster().predict(dmatrix, pred_contribs=True)
        return np.asarray(contribs[:, :-1], dtype=float), names
    if cls_name == "LGBMClassifier" or hasattr(estimator, "booster_"):
        contribs = estimator.booster_.predict(matrix, pred_contrib=True)
        return np.asarray(contribs[:, :-1], dtype=float), names
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float).ravel()
        return matrix * coef, names
    raise ValueError(f"Explainability is not implemented for estimator type {cls_name!r}.")


def global_feature_importance(pipeline, frame: pd.DataFrame, top_k: int = 20,
                              max_samples: int = 1000) -> list[dict]:
    """Return top features ranked by mean absolute contribution."""
    sample = frame if len(frame) <= max_samples else frame.iloc[:max_samples]
    try:
        contribs, names = compute_contributions(pipeline, sample)
    except ValueError:
        return []
    mean_abs = np.mean(np.abs(contribs), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    return [
        {"feature": names[i], "mean_abs_contribution": float(mean_abs[i])}
        for i in order
    ]


def _safe_json_value(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if pd.isna(value):
        return None
    return str(value)


def explain_rows(pipeline, frame: pd.DataFrame, top_k: int = 5) -> list[list[dict]]:
    """Return top ``top_k`` risk drivers for every row in ``frame``."""
    steps, _ = _unwrap_all_steps(pipeline)
    _, names, display_frame = _transform_and_names(steps, frame)
    contribs, _ = compute_contributions(pipeline, frame)
    explanations = []
    for row_idx in range(contribs.shape[0]):
        values = contribs[row_idx]
        order = np.argsort(np.abs(values))[::-1][:top_k]
        drivers = []
        for feat_idx in order:
            name = names[feat_idx]
            contrib = float(values[feat_idx])
            if name in display_frame.columns:
                raw_val = display_frame.iloc[row_idx][name]
            elif name in frame.columns:
                raw_val = frame.iloc[row_idx][name]
            else:
                raw_val = None
            drivers.append({
                "feature": name,
                "value": _safe_json_value(raw_val),
                "contribution": contrib,
                "direction": "increases_risk" if contrib >= 0 else "decreases_risk",
            })
        explanations.append(drivers)
    return explanations
