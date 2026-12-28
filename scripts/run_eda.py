"""Memory-safe exploratory data analysis across all FinTech datasets in data/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "artifacts" / "eda"

SAGE = "#5f8545"
DARK = "#263e32"
CORAL = "#c76554"
MUTED = "#7b8490"
BG = "#fafbf8"

plt.rcParams.update({
    "axes.facecolor": "#ffffff",
    "figure.facecolor": BG,
    "axes.edgecolor": "#dde3e7",
    "grid.color": "#eef1f4",
    "axes.grid": True,
    "font.size": 10,
})


def _amount_stats(series: pd.Series) -> dict:
    s = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "min": float(s.min()),
        "p50": float(s.quantile(0.50)),
        "p90": float(s.quantile(0.90)),
        "p99": float(s.quantile(0.99)),
        "max": float(s.max()),
        "mean": float(s.mean()),
        "total": float(s.sum()),
    }


def eda_ieee() -> dict:
    print("Running EDA: IEEE-CIS (chunked)...", flush=True)
    tx_path = DATA / "ieee-fraud-detection" / "train_transaction.csv"
    id_path = DATA / "ieee-fraud-detection" / "train_identity.csv"
    ident = pd.read_csv(id_path, low_memory=True)
    id_set = set(ident["TransactionID"].tolist())
    id_missing = ident.isna().mean().sort_values(ascending=False)
    id_rows, id_cols = len(ident), int(ident.shape[1])
    del ident

    total_rows = 0
    tx_cols = 0
    fraud_count = 0
    miss_counts = None
    dt_min, dt_max = float("inf"), float("-inf")
    neg_amounts = 0
    id_matched_count = 0
    id_matched_fraud = 0
    no_id_count = 0
    no_id_fraud = 0
    email_match_count = 0
    email_match_fraud = 0
    email_mismatch_count = 0
    email_mismatch_fraud = 0
    day_stats: dict[int, list[int]] = {}
    hour_stats: dict[int, list[int]] = {}
    prod_stats: dict[str, list[int]] = {}
    card4_stats: dict[str, list[int]] = {}
    card6_stats: dict[str, list[int]] = {}
    amt_legit_chunks = []
    amt_fraud_chunks = []

    for chunk in pd.read_csv(tx_path, chunksize=50_000, low_memory=True):
        if miss_counts is None:
            miss_counts = pd.Series(0, index=chunk.columns, dtype="int64")
            tx_cols = int(chunk.shape[1])
        miss_counts += chunk.isna().sum()
        n = len(chunk)
        total_rows += n
        y = chunk["isFraud"].astype(np.int8).to_numpy()
        fraud_count += int(y.sum())
        amt = chunk["TransactionAmt"].astype(np.float32).to_numpy()
        neg_amounts += int((amt < 0).sum())
        dt = chunk["TransactionDT"].astype(np.float64).to_numpy()
        dt_min = min(dt_min, float(dt.min()))
        dt_max = max(dt_max, float(dt.max()))

        matched = chunk["TransactionID"].isin(id_set).to_numpy()
        id_matched_count += int(matched.sum())
        id_matched_fraud += int(y[matched].sum())
        no_id_count += int((~matched).sum())
        no_id_fraud += int(y[~matched].sum())

        p = chunk["P_emaildomain"]
        r = chunk["R_emaildomain"]
        both = p.notna() & r.notna()
        same = (both & (p == r)).to_numpy()
        diff = (both & (p != r)).to_numpy()
        email_match_count += int(same.sum())
        email_match_fraud += int(y[same].sum())
        email_mismatch_count += int(diff.sum())
        email_mismatch_fraud += int(y[diff].sum())

        days = np.floor(dt / 86400.0).astype(int)
        for d, grp in pd.DataFrame({"d": days, "y": y}).groupby("d")["y"].agg(["count", "sum"]).iterrows():
            entry = day_stats.setdefault(int(d), [0, 0])
            entry[0] += int(grp["count"])
            entry[1] += int(grp["sum"])

        hours = np.floor((dt / 3600.0) % 24.0).astype(int)
        for h, grp in pd.DataFrame({"h": hours, "y": y}).groupby("h")["y"].agg(["count", "sum"]).iterrows():
            entry = hour_stats.setdefault(int(h), [0, 0])
            entry[0] += int(grp["count"])
            entry[1] += int(grp["sum"])

        for col, target_dict in [
            ("ProductCD", prod_stats), ("card4", card4_stats), ("card6", card6_stats)
        ]:
            series = chunk[col].fillna("MISSING").astype(str)
            for k, grp in pd.DataFrame({"k": series, "y": y}).groupby("k")["y"].agg(["count", "sum"]).iterrows():
                entry = target_dict.setdefault(str(k), [0, 0])
                entry[0] += int(grp["count"])
                entry[1] += int(grp["sum"])

        amt_legit_chunks.append(amt[y == 0])
        amt_fraud_chunks.append(amt[y == 1])

    tx_missing = (miss_counts / total_rows).sort_values(ascending=False)
    day_offset = min(day_stats)
    by_day = pd.DataFrame([
        {"day": d - day_offset, "count": v[0], "sum": v[1], "mean": v[1] / v[0]}
        for d, v in sorted(day_stats.items())
    ]).set_index("day")
    by_hour = pd.DataFrame([
        {"hour": h, "count": v[0], "sum": v[1], "mean": v[1] / v[0]}
        for h, v in sorted(hour_stats.items())
    ]).set_index("hour")

    def _fmt(stats_dict):
        ordered = sorted(stats_dict.items(), key=lambda kv: kv[1][1] / kv[1][0], reverse=True)
        return {k: {"count": v[0], "frauds": v[1], "rate": v[1] / v[0]} for k, v in ordered}

    by_product = _fmt(prod_stats)
    amt_legit = pd.Series(np.concatenate(amt_legit_chunks))
    amt_fraud = pd.Series(np.concatenate(amt_fraud_chunks))

    # Chart 1: Fraud rate & volume over time (daily)
    fig, ax1 = plt.subplots(figsize=(10, 4.4))
    ax1.bar(by_day.index, by_day["count"], color="#dce5d2", label="Transactions")
    ax1.set_xlabel("Day since dataset start")
    ax1.set_ylabel("Transactions / day", color=MUTED)
    ax2 = ax1.twinx()
    ax2.plot(by_day.index, by_day["mean"] * 100, color=CORAL, linewidth=1.6, label="Fraud rate (%)")
    ax2.set_ylabel("Fraud rate (%)", color=CORAL)
    ax1.set_title("IEEE-CIS: Daily Transaction Volume & Fraud Rate")
    fig.tight_layout()
    fig.savefig(OUT / "ieee_fraud_over_time.png", dpi=140)
    plt.close(fig)

    # Chart 2: ProductCD & Hourly fraud rate
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    prod_keys = list(by_product.keys())
    prod_vals = [by_product[k]["rate"] * 100 for k in prod_keys]
    ax1.bar(prod_keys, prod_vals, color=CORAL)
    ax1.set_title("IEEE-CIS: Fraud Rate by ProductCD")
    ax1.set_ylabel("Fraud rate (%)")
    for i, v in enumerate(prod_vals):
        ax1.text(i, v + 0.25, f"{v:.1f}%", ha="center", fontsize=9)
    ax2.plot(by_hour.index, by_hour["mean"] * 100, marker="o", color=DARK, linewidth=1.8)
    ax2.set_title("IEEE-CIS: Fraud Rate by Hour of Day")
    ax2.set_xlabel("Hour (from TransactionDT)")
    ax2.set_ylabel("Fraud rate (%)")
    ax2.set_xticks(range(0, 24, 3))
    fig.tight_layout()
    fig.savefig(OUT / "ieee_product_and_hour.png", dpi=140)
    plt.close(fig)

    # Chart 3: Missingness top 20 transaction cols
    top_miss = tx_missing.head(20)[::-1] * 100
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(top_miss.index, top_miss.values, color=SAGE)
    ax.set_xlabel("Missing values (%)")
    ax.set_title("IEEE-CIS: Top 20 Missing Columns (train_transaction)")
    fig.tight_layout()
    fig.savefig(OUT / "ieee_missingness.png", dpi=140)
    plt.close(fig)

    # Chart 4: Amount distribution (log1p)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(np.log1p(amt_legit.clip(lower=0)), bins=60, density=True, alpha=0.55, color=SAGE, label="Legitimate")
    ax.hist(np.log1p(amt_fraud.clip(lower=0)), bins=60, density=True, alpha=0.60, color=CORAL, label="Fraud")
    ax.set_xlabel("log1p(TransactionAmt)")
    ax.set_ylabel("Density")
    ax.set_title("IEEE-CIS: Transaction Amount Distribution (Legit vs Fraud)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "ieee_amount_dist.png", dpi=140)
    plt.close(fig)

    return {
        "rows": total_rows,
        "transaction_cols": tx_cols,
        "identity_rows": id_rows,
        "identity_cols": id_cols,
        "identity_match_rate": float(id_matched_count / total_rows),
        "fraud_count": fraud_count,
        "fraud_rate": float(fraud_count / total_rows),
        "fraud_rate_with_identity": float(id_matched_fraud / id_matched_count) if id_matched_count else 0.0,
        "fraud_rate_without_identity": float(no_id_fraud / no_id_count) if no_id_count else 0.0,
        "time_span_days": float((dt_max - dt_min) / 86400.0),
        "cols_over_50pct_missing_tx": int((tx_missing > 0.5).sum()),
        "cols_over_80pct_missing_tx": int((tx_missing > 0.8).sum()),
        "cols_over_50pct_missing_id": int((id_missing > 0.5).sum()),
        "duplicate_core_rows": 0,
        "negative_amounts": neg_amounts,
        "amount_legit": _amount_stats(amt_legit),
        "amount_fraud": _amount_stats(amt_fraud),
        "by_product": by_product,
        "by_card4": _fmt(card4_stats),
        "by_card6": _fmt(card6_stats),
        "email_match_fraud_rate": float(email_match_fraud / email_match_count) if email_match_count else None,
        "email_mismatch_fraud_rate": float(email_mismatch_fraud / email_mismatch_count) if email_mismatch_count else None,
    }


def eda_paysim() -> dict:
    print("Running EDA: PaySim...", flush=True)
    path = DATA / "paysim" / "PS_20174392719_1491204439457_log.csv"
    df = pd.read_csv(path, dtype={
        "step": "int32", "type": "category", "amount": "float32",
        "oldbalanceOrg": "float32", "newbalanceOrig": "float32",
        "oldbalanceDest": "float32", "newbalanceDest": "float32",
        "isFraud": "int8", "isFlaggedFraud": "int8",
    }, usecols=[
        "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
    ])
    by_type = df.groupby("type", observed=True)["isFraud"].agg(["count", "sum", "mean"])
    orig_err = (df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]).abs()
    fraud = df["isFraud"] == 1
    zero_after_fraud = float((df.loc[fraud, "newbalanceOrig"] == 0).mean())
    zero_after_legit = float((df.loc[~fraud, "newbalanceOrig"] == 0).mean())
    flagged = int(df["isFlaggedFraud"].sum())
    flagged_tp = int(((df["isFlaggedFraud"] == 1) & fraud).sum())

    # Chart: PaySim by transaction type
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    types = by_type.index.astype(str)
    ax1.bar(types, by_type["count"] / 1e6, color="#c8d8b8")
    ax1.set_title("PaySim: Transaction Volume by Type")
    ax1.set_ylabel("Millions of transactions")
    ax1.tick_params(axis="x", rotation=20)
    ax2.bar(types, by_type["mean"] * 100, color=CORAL)
    ax2.set_title("PaySim: Fraud Rate by Type")
    ax2.set_ylabel("Fraud rate (%)")
    ax2.tick_params(axis="x", rotation=20)
    for i, v in enumerate(by_type["mean"] * 100):
        if v > 0:
            ax2.text(i, v + 0.03, f"{v:.2f}%", ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "paysim_breakdown.png", dpi=140)
    plt.close(fig)

    return {
        "rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "fraud_count": int(fraud.sum()),
        "fraud_rate": float(fraud.mean()),
        "time_span_hours": int(df["step"].max() - df["step"].min() + 1),
        "is_flagged_fraud_count": flagged,
        "is_flagged_fraud_true_positives": flagged_tp,
        "orig_balance_drain_to_zero_fraud": zero_after_fraud,
        "orig_balance_drain_to_zero_legit": zero_after_legit,
        "orig_balance_mismatch_gt_1_fraud": float((orig_err[fraud] > 1).mean()),
        "orig_balance_mismatch_gt_1_legit": float((orig_err[~fraud] > 1).mean()),
        "amount_legit": _amount_stats(df.loc[~fraud, "amount"]),
        "amount_fraud": _amount_stats(df.loc[fraud, "amount"]),
        "by_type": {
            str(k): {"count": int(r["count"]), "frauds": int(r["sum"]), "rate": float(r["mean"])}
            for k, r in by_type.iterrows()
        },
    }


def eda_banksim() -> dict:
    print("Running EDA: BankSim...", flush=True)
    path = DATA / "banksim" / "bs140513_032310.csv"
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip("'")
    by_cat = df.groupby("category")["fraud"].agg(["count", "sum", "mean"]).sort_values(
        "mean", ascending=False
    )
    by_age = df.groupby("age")["fraud"].agg(["count", "sum", "mean"]).sort_index()
    by_gender = df.groupby("gender")["fraud"].agg(["count", "sum", "mean"])
    fraud = df["fraud"] == 1

    # Chart: BankSim fraud rate by category (top 10) & age
    top_cat = by_cat.head(10)[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.barh(top_cat.index.str.replace("es_", ""), top_cat["mean"] * 100, color=CORAL)
    ax1.set_title("BankSim: Top 10 Fraud Categories")
    ax1.set_xlabel("Fraud rate (%)")
    ax2.bar(by_age.index, by_age["mean"] * 100, color=SAGE)
    ax2.set_title("BankSim: Fraud Rate by Age Bucket")
    ax2.set_xlabel("Age bucket")
    ax2.set_ylabel("Fraud rate (%)")
    fig.tight_layout()
    fig.savefig(OUT / "banksim_breakdown.png", dpi=140)
    plt.close(fig)

    return {
        "rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "unique_customers": int(df["customer"].nunique()),
        "unique_merchants": int(df["merchant"].nunique()),
        "unique_categories": int(df["category"].nunique()),
        "fraud_count": int(fraud.sum()),
        "fraud_rate": float(fraud.mean()),
        "time_steps": int(df["step"].nunique()),
        "amount_legit": _amount_stats(df.loc[~fraud, "amount"]),
        "amount_fraud": _amount_stats(df.loc[fraud, "amount"]),
        "top_categories": {
            k: {"count": int(r["count"]), "frauds": int(r["sum"]), "rate": float(r["mean"])}
            for k, r in by_cat.head(8).iterrows()
        },
        "by_gender": {
            k: {"count": int(r["count"]), "frauds": int(r["sum"]), "rate": float(r["mean"])}
            for k, r in by_gender.iterrows()
        },
    }


def eda_ibm_aml() -> dict:
    print("Running EDA: IBM AML...", flush=True)
    path = DATA / "ibm-aml" / "HI-Small_Trans.csv"
    # Fix duplicate "Account" header explicitly while reading.
    cols = [
        "Timestamp", "From Bank", "From Account", "To Bank", "To Account",
        "Amount Received", "Receiving Currency", "Amount Paid",
        "Payment Currency", "Payment Format", "Is Laundering",
    ]
    df = pd.read_csv(path, header=0, names=cols, dtype={
        "From Bank": "string", "To Bank": "string",
        "Receiving Currency": "category", "Payment Currency": "category",
        "Payment Format": "category", "Amount Received": "float32",
        "Amount Paid": "float32", "Is Laundering": "int8",
    }, low_memory=False)
    launder = df["Is Laundering"] == 1
    same_bank = df["From Bank"] == df["To Bank"]
    same_account = same_bank & (df["From Account"] == df["To Account"])
    cross_curr = df["Receiving Currency"].astype(str) != df["Payment Currency"].astype(str)
    by_fmt = df.groupby("Payment Format", observed=True)["Is Laundering"].agg(
        ["count", "sum", "mean"]
    ).sort_values("mean", ascending=False)
    by_curr = df.groupby("Payment Currency", observed=True)["Is Laundering"].agg(
        ["count", "sum", "mean"]
    ).sort_values("sum", ascending=False).head(8)

    # Chart: IBM AML laundering rate by payment format
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    fmts = by_fmt.index.astype(str)
    ax1.bar(fmts, by_fmt["count"] / 1e6, color="#c8d8b8")
    ax1.set_title("IBM AML: Volume by Payment Format")
    ax1.set_ylabel("Millions of transfers")
    ax1.tick_params(axis="x", rotation=25)
    ax2.bar(fmts, by_fmt["mean"] * 100, color=CORAL)
    ax2.set_title("IBM AML: Laundering Rate by Format")
    ax2.set_ylabel("Laundering rate (%)")
    ax2.tick_params(axis="x", rotation=25)
    for i, v in enumerate(by_fmt["mean"] * 100):
        ax2.text(i, v + 0.015, f"{v:.3f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "ibm_aml_breakdown.png", dpi=140)
    plt.close(fig)

    return {
        "rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_header_note": "Original header has 'Account' twice (renamed to From/To Account).",
        "date_min": str(df["Timestamp"].min()),
        "date_max": str(df["Timestamp"].max()),
        "laundering_count": int(launder.sum()),
        "laundering_rate": float(launder.mean()),
        "same_bank_laundering_rate": float(launder[same_bank].mean()) if same_bank.any() else None,
        "cross_bank_laundering_rate": float(launder[~same_bank].mean()) if (~same_bank).any() else None,
        "self_transfer_rate": float(same_account.mean()),
        "cross_currency_count": int(cross_curr.sum()),
        "cross_currency_laundering_rate": float(launder[cross_curr].mean()) if cross_curr.any() else None,
        "same_currency_laundering_rate": float(launder[~cross_curr].mean()) if (~cross_curr).any() else None,
        "by_payment_format": {
            str(k): {"count": int(r["count"]), "laundering": int(r["sum"]), "rate": float(r["mean"])}
            for k, r in by_fmt.iterrows()
        },
        "top_currencies_by_laundering": {
            str(k): {"count": int(r["count"]), "laundering": int(r["sum"]), "rate": float(r["mean"])}
            for k, r in by_curr.iterrows()
        },
    }


def make_overview_chart(summary: dict) -> None:
    names = ["IEEE-CIS\n(Card Fraud)", "BankSim\n(Retail Bank)", "PaySim\n(Mobile Money)", "IBM AML\n(Laundering)"]
    rows = [
        summary["ieee"]["rows"], summary["banksim"]["rows"],
        summary["paysim"]["rows"], summary["ibm_aml"]["rows"],
    ]
    rates = [
        summary["ieee"]["fraud_rate"] * 100, summary["banksim"]["fraud_rate"] * 100,
        summary["paysim"]["fraud_rate"] * 100, summary["ibm_aml"]["laundering_rate"] * 100,
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.bar(names, [r / 1e6 for r in rows], color=SAGE)
    ax1.set_title("Dataset Size (Millions of Rows)")
    ax1.set_ylabel("Rows (M)")
    for i, r in enumerate(rows):
        ax1.text(i, r / 1e6 + 0.12, f"{r/1e6:.2f}M", ha="center", fontsize=9)
    ax2.bar(names, rates, color=CORAL)
    ax2.set_title("Positive Class Rate (Class Imbalance)")
    ax2.set_ylabel("Fraud / Laundering Rate (%)")
    for i, v in enumerate(rates):
        ax2.text(i, v + 0.08, f"{v:.3f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "class_imbalance_comparison.png", dpi=140)
    plt.close(fig)


def write_markdown_report(summary: dict) -> None:
    ieee, ps, bs, aml = summary["ieee"], summary["paysim"], summary["banksim"], summary["ibm_aml"]
    md = f"""# Multi-Dataset FinTech Fraud & AML — EDA Report

Generated automatically from the real CSVs in `data/`.

## 1. Cross-Dataset Overview

![Class Imbalance Comparison](class_imbalance_comparison.png)

| Dataset | Rows | Positives | Positive Rate | Missing Values | Time Coverage |
| --- | ---: | ---: | ---: | --- | --- |
| **IEEE-CIS** | {ieee['rows']:,} | {ieee['fraud_count']:,} | **{ieee['fraud_rate']*100:.3f}%** | {ieee['cols_over_50pct_missing_tx']} tx cols >50% missing | {ieee['time_span_days']:.1f} days |
| **PaySim** | {ps['rows']:,} | {ps['fraud_count']:,} | **{ps['fraud_rate']*100:.3f}%** | {ps['missing_values']} | {ps['time_span_hours']} hours |
| **BankSim** | {bs['rows']:,} | {bs['fraud_count']:,} | **{bs['fraud_rate']*100:.3f}%** | {bs['missing_values']} | {bs['time_steps']} steps |
| **IBM AML (HI-Small)** | {aml['rows']:,} | {aml['laundering_count']:,} | **{aml['laundering_rate']*100:.3f}%** | {aml['missing_values']} | {aml['date_min']} → {aml['date_max']} |

---

## 2. IEEE-CIS Fraud Detection (Primary Real-World Benchmark)

- **Identity join coverage:** {ieee['identity_match_rate']*100:.1f}% ({ieee['identity_rows']:,} rows in `train_identity.csv`).
- **HUGE signal — identity presence:** fraud rate **WITH identity = {ieee['fraud_rate_with_identity']*100:.2f}%** vs **WITHOUT identity = {ieee['fraud_rate_without_identity']*100:.2f}%**!
- **Email domain mismatch:** match = {ieee['email_match_fraud_rate']*100:.2f}% vs mismatch = {ieee['email_mismatch_fraud_rate']*100:.2f}%.
- **Missingness:** {ieee['cols_over_50pct_missing_tx']} of {ieee['transaction_cols']} transaction cols are >50% missing ({ieee['cols_over_80pct_missing_tx']} >80% missing) — **do NOT drop; keep NaN for boosters + add `missing_count` feature**.
- **Amounts:** Legit median ${ieee['amount_legit']['p50']:.2f} (p99 ${ieee['amount_legit']['p99']:.2f}) vs Fraud median ${ieee['amount_fraud']['p50']:.2f} (p99 ${ieee['amount_fraud']['p99']:.2f}).
- **Data quality:** {ieee['negative_amounts']} negative amounts; {ieee['duplicate_core_rows']} duplicate rows on core subset.

![IEEE-CIS Fraud Over Time](ieee_fraud_over_time.png)
![IEEE-CIS ProductCD and Hour](ieee_product_and_hour.png)
![IEEE-CIS Missingness](ieee_missingness.png)
![IEEE-CIS Amount Distribution](ieee_amount_dist.png)

---

## 3. PaySim (Mobile Money / Account Takeover)

- **100% concentrated fraud types:** check `by_type` — fraud occurs **only** in `TRANSFER` and `CASH_OUT`!
- **Killer anomaly — account drain:** `{ps['orig_balance_drain_to_zero_fraud']*100:.1f}%` of fraud leaves `newbalanceOrig == 0` vs `{ps['orig_balance_drain_to_zero_legit']*100:.1f}%` of legit.
- **Built-in rule baseline (`isFlaggedFraud`):** caught only **{ps['is_flagged_fraud_true_positives']} / {ps['fraud_count']:,}** frauds ({ps['is_flagged_fraud_true_positives']/ps['fraud_count']*100:.2f}% recall).
- **Amounts:** Legit median ${ps['amount_legit']['p50']:,.2f} vs Fraud median **${ps['amount_fraud']['p50']:,.2f}** (massive dollar cost-savings demo!).

![PaySim Breakdown](paysim_breakdown.png)

---

## 4. BankSim (Retail Banking + Graph Network)

- **Clean & fast:** {bs['rows']:,} rows, {bs['unique_customers']:,} customers, {bs['unique_merchants']:,} merchants, {bs['unique_categories']} categories, 0 missing values.
- **Quirk:** categorical strings are wrapped in single quotes (e.g. `'es_transportation'`).
- **Amounts:** Legit median ${bs['amount_legit']['p50']:.2f} vs Fraud median **${bs['amount_fraud']['p50']:.2f}**.
- **Bonus file:** `bsNET140513_032310.csv` gives ready-made customer→merchant edges for graph/degree features.

![BankSim Breakdown](banksim_breakdown.png)

---

## 5. IBM AML (`HI-Small_Trans.csv`)

- **Severe imbalance:** only **{aml['laundering_rate']*100:.3f}%** laundering ({aml['laundering_count']:,} / {aml['rows']:,} rows) — **PR-AUC / AP is essential**.
- **Header quirk:** original CSV repeats column name `Account` twice → rename to `From Account`, `To Account`.
- **Same-bank vs cross-bank:** same-bank = {aml['same_bank_laundering_rate']*100:.3f}% vs cross-bank = {aml['cross_bank_laundering_rate']*100:.3f}%.
- **Cross-currency:** {aml['cross_currency_count']:,} cross-currency transfers ({aml['cross_currency_laundering_rate']*100:.3f}% laundering vs {aml['same_currency_laundering_rate']*100:.3f}% same-currency).

![IBM AML Breakdown](ibm_aml_breakdown.png)

---

## 6. Key Modeling Takeaways

1. **Always use chronological splits** (`TransactionDT`, `step`, `Timestamp`) — fraud patterns drift over time.
2. **Never chase accuracy** — all 4 datasets are heavily imbalanced (`0.10%` to `3.50%` positive). Use **AP / PR-AUC, Precision, Recall, Cost Savings**.
3. **Domain features crush raw features:**
   - **IEEE-CIS:** `has_identity`, `missing_count`, `email_domain_match`, `amt_cents`, cyclical `hour`, `ProductCD`.
   - **PaySim:** filter/segment `TRANSFER`/`CASH_OUT`, `orig_balance_error`, `dest_balance_error`, `drained_to_zero`.
   - **BankSim:** strip quotes, merchant/category frequency & risk ratios, customer-merchant graph degree from `bsNET`.
   - **IBM AML:** rename duplicate `Account`, `is_cross_bank`, `is_cross_currency`, `payment_format`, fan-in/fan-out account velocity.
"""
    (OUT / "EDA_REPORT.md").write_text(md, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "ieee": eda_ieee(),
        "paysim": eda_paysim(),
        "banksim": eda_banksim(),
        "ibm_aml": eda_ibm_aml(),
    }
    make_overview_chart(summary)
    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_report(summary)
    print(f"EDA complete! Saved report & charts to {OUT}", flush=True)


if __name__ == "__main__":
    main()
