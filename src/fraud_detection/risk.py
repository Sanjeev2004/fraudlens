"""Risk tiering, probability calibration metrics, and cost-sensitive utilities."""

import numpy as np
from sklearn.metrics import brier_score_loss


def assign_risk_tier(score: float, threshold: float) -> str:
    """Map a fraud score and model decision threshold to an analyst risk tier."""
    if score >= min(0.95, max(threshold * 1.5, threshold + 0.15)):
        return "CRITICAL"
    if score >= threshold:
        return "HIGH"
    if score >= threshold * 0.5:
        return "MEDIUM"
    return "LOW"


def assign_risk_tiers(scores: np.ndarray, threshold: float) -> list[str]:
    return [assign_risk_tier(float(s), float(threshold)) for s in scores]


def compute_calibration_summary(labels, scores, n_bins: int = 10) -> dict:
    """Compute Brier score and equal-width reliability-curve bin statistics."""
    y = np.asarray(labels, dtype=float)
    p = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    brier = float(brier_score_loss(y, p))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        count = int(mask.sum())
        bins.append({
            "bin_start": float(low),
            "bin_end": float(high),
            "count": count,
            "mean_predicted": float(p[mask].mean()) if count else None,
            "observed_fraud_rate": float(y[mask].mean()) if count else None,
        })
    return {"brier_score": brier, "bins": bins}


def choose_cost_threshold(
    labels,
    scores,
    amounts=None,
    fp_cost: float = 10.0,
    fn_cost_default: float = 150.0,
    num_candidates: int = 199,
) -> tuple[float, float]:
    """Select the threshold minimizing expected dollar loss on validation data.

    Returns ``(threshold, expected_total_cost)``.
    """
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if amounts is None:
        fn_costs = np.full(len(y), float(fn_cost_default))
    else:
        fn_costs = np.clip(np.asarray(amounts, dtype=float), 0.0, None)
    # Include quantile-based candidates so skewed probability distributions are covered.
    quantiles = np.unique(np.quantile(s, np.linspace(0.01, 0.999, num_candidates)))
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), quantiles]))
    best_threshold = 0.5
    best_cost = float("inf")
    fraud_mask = y == 1
    legit_mask = ~fraud_mask
    for threshold in grid:
        predicted = s >= threshold
        fp = int((predicted & legit_mask).sum())
        fn_loss = float(fn_costs[~predicted & fraud_mask].sum())
        cost = fp * float(fp_cost) + fn_loss
        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)
    return best_threshold, best_cost


def estimate_business_impact(
    labels,
    scores,
    threshold: float,
    amounts=None,
    fp_cost: float = 10.0,
    fn_cost_default: float = 150.0,
) -> dict:
    """Summarize estimated dollar savings and review cost at a given threshold."""
    y = np.asarray(labels, dtype=int)
    predicted = np.asarray(scores, dtype=float) >= float(threshold)
    if amounts is None:
        tx_amounts = np.full(len(y), float(fn_cost_default))
    else:
        tx_amounts = np.clip(np.asarray(amounts, dtype=float), 0.0, None)
    fraud_mask = y == 1
    legit_mask = ~fraud_mask
    tp_mask = fraud_mask & predicted
    fn_mask = fraud_mask & ~predicted
    fp_count = int((legit_mask & predicted).sum())
    fraud_total = float(tx_amounts[fraud_mask].sum())
    fraud_prevented = float(tx_amounts[tp_mask].sum())
    fraud_missed = float(tx_amounts[fn_mask].sum())
    review_cost = fp_count * float(fp_cost)
    # Without a model, every fraud is missed and review cost is 0.
    net_savings = fraud_prevented - review_cost
    return {
        "fp_cost": float(fp_cost),
        "fraud_amount_total": fraud_total,
        "fraud_amount_prevented": fraud_prevented,
        "fraud_amount_missed": fraud_missed,
        "false_alert_review_cost": review_cost,
        "total_loss_with_model": fraud_missed + review_cost,
        "total_loss_without_model": fraud_total,
        "net_savings_vs_no_model": net_savings,
    }
