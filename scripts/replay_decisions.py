"""Historical policy replay using only trusted, locally generated challenger bundles."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from fraud_detection.decision import ALLOWED, Config, decide
from scripts import aml_challenger as aml
from scripts import banksim_challenger as bank
from scripts import ieee_challenger as ieee
from scripts import paysim_challenger as pay

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "config/decision_policy.json"
OUT = ROOT / "artifacts/decision_replays"


def inputs(name, b):
    keys = sorted(ALLOWED[name])
    if name == "banksim":
        frame = bank.load().query("split=='test'").reset_index(drop=True)
        if b["features"] != bank.FIELDS:
            raise ValueError("BankSim schema drift")
        return frame[keys], bank.scores(b, frame), frame.fraud.to_numpy()
    if name == "ieee_cis":
        x, y, _, fields = ieee.load("test", b["categories"])
        if b["features"] != fields:
            raise ValueError("IEEE schema drift")
        s = ieee.predict(b, x)
    elif name == "ibm_aml":
        x, y, _, _ = aml.load("test", b["categories"])
        fields = aml.FIELDS
        if b["features"] != fields:
            raise ValueError("AML schema drift")
        s = aml.scores(b, x)
    elif name == "paysim":
        fields = pay.COLS
        if b["features"] != fields:
            raise ValueError("PaySim schema drift")
        with duckdb.connect(config={"threads": 1}) as db:
            x, y = pay.read(db, pay.OUT / "features.parquet", "split='test'")
        raw = b["model"].predict(x, prediction_type="RawFormulaVal", thread_count=2)
        s = pay.calibrate(b["calibrator"], raw)
    else:
        raise ValueError(name)
    return pd.DataFrame({k: x[:, fields.index(k)] for k in keys}), s, y


def summarize(mask, y):
    tp = int(y[mask].sum())
    n = int(mask.sum())
    return {"rows": n, "positive": tp, "negative": n - tp}


def replay(name, cfg, folder):
    source = ROOT / "artifacts" / f"{name}_challenger"
    model = source / "challenger.joblib"
    bundle = joblib.load(model)
    threshold = bundle["threshold"]
    features, s, y = inputs(name, bundle)
    log = decide(cfg, name, features, s, threshold)
    baseline = log.model_alert.to_numpy()
    actual = summarize(baseline, y)
    reference = json.loads((source / "results.json").read_text())["test"]
    if (len(y), actual["positive"], actual["negative"], int(y.sum())) != (
        reference["rows"],
        reference["tp"],
        reference["fp"],
        reference["tp"] + reference["fn"],
    ):
        raise ValueError(f"Model replay differs from reference for {name}")
    actions = {k: summarize(log.action.to_numpy() == k, y) for k in sorted(log.action.unique())}
    extra = (~baseline) & log.action.isin(["REVIEW", "VERIFY"]).to_numpy()
    path = folder / f"{name}.parquet"
    audit = pd.concat([log, features], axis=1)
    audit.insert(0, "row_in_run", np.arange(len(y)))
    with duckdb.connect(config={"threads": 1}) as db:
        db.register("records", audit)
        db.execute("COPY records TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(path)])
        saved = db.execute("SELECT * FROM read_parquet(?) ORDER BY row_in_run", [str(path)]).df()
    if not np.array_equal(saved.row_in_run, np.arange(len(y))):
        raise ValueError("Audit rows missing")
    rerun = decide(cfg, name, saved[features.columns], saved.score, threshold)
    pd.testing.assert_frame_equal(log, rerun)
    pd.testing.assert_frame_equal(log, saved[log.columns])
    return {
        "rows": len(y),
        "threshold": threshold,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "model_alerts": actual,
        "actions": actions,
        "extra_interventions": summarize(extra, y),
    }


def run():
    raw = POLICY.read_bytes()
    cfg = Config.model_validate_json(raw)
    folder = OUT / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    (folder / POLICY.name).write_bytes(raw)
    report = {"run": folder.name, "policy": cfg.version, "datasets": {}}
    print(folder, flush=True)
    for name in cfg.policies:
        result = replay(name, cfg, folder)
        report["datasets"][name] = result
        print(name, result["actions"], flush=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
