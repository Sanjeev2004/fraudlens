"""Phase 31. Run with python -m scripts.phase31 using trusted local artifacts."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from fraud_detection.decision import ALLOWED, Config, decide
from scripts import banksim_challenger as bank

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def metrics(rows, positives, tp, alerts):
    if not (0 <= tp <= positives <= rows and 0 <= alerts - tp <= rows - positives and rows):
        raise ValueError("Inconsistent confusion matrix")
    fp = alerts - tp
    return {
        "rows": rows,
        "positives": positives,
        "tp": tp,
        "fp": fp,
        "fn": positives - tp,
        "tn": rows - positives - fp,
        "alerts": alerts,
        "alert_rate": alerts / rows,
        "precision": tp / alerts if alerts else None,
        "recall": tp / positives if positives else None,
        "f1": 2 * tp / (alerts + positives) if alerts + positives else None,
        "fpr": fp / (rows - positives) if rows > positives else None,
    }


def evaluate(y, amounts, mask, scenario):
    result = metrics(len(y), int(y.sum()), int(y[mask].sum()), int(mask.sum()))
    exposure = float(amounts[y & mask].sum())
    cost = result["alerts"] * scenario["per_alert"] + result["fp"] * scenario["per_false_alert"]
    result.update(
        flagged_fraud_amount=exposure,
        operating_cost=cost,
        net_vs_no_alerts=exposure * scenario["prevented_fraction"] - cost,
    )
    return result


def validate(s):
    if not all(np.isfinite(v) and v >= 0 for v in s.values()) or s["prevented_fraction"] > 1:
        raise ValueError("Invalid scenario costs or prevention rate")


def replay(read, reference, scenarios):
    frame = bank.load().query("split=='test'").reset_index(drop=True)
    bundle = joblib.load(bank.OUT / "challenger.joblib")
    cut = bundle["threshold"]
    start = perf_counter()
    scores = bank.scores(bundle, frame)
    seconds = perf_counter() - start
    policy = Config.model_validate(read(ROOT / "config/decision_policy.json"))
    log = decide(policy, "banksim", frame[sorted(ALLOWED["banksim"])], scores, cut)
    y = frame.fraud.to_numpy().astype(bool)
    amounts = frame.amount.to_numpy(dtype=float)
    if not np.all(np.isfinite(amounts) & (amounts >= 0)):
        raise ValueError("Invalid transaction amounts")
    masks = {
        "model": log.model_alert.to_numpy(),
        "model + rules": log.action.ne("APPROVE").to_numpy(),
        "half cutoff": scores >= cut / 2,
        "higher cutoff": scores >= (1 + cut) / 2,
    }
    cases = {}
    for name, scenario in scenarios.items():
        validate(scenario)
        outcomes = {k: evaluate(y, amounts, m, scenario) for k, m in masks.items()}
        if any(outcomes["model"][key] != reference[key] for key in ("rows", "tp", "fp", "fn")):
            raise ValueError("BankSim replay disagrees with saved test results")
        cases[name] = outcomes
    return {
        "policy": policy.version,
        "threshold": cut,
        "scoring_seconds": seconds,
        "total_fraud_amount": float(amounts[y].sum()),
        "scenarios": cases,
    }


def engineering(before, after, stream, online, recovery):
    for key in ("unique_load_payments", "post_attempts", "concurrency"):
        if before[key] != after[key]:
            raise ValueError("Payment workloads differ")
    if (
        stream["inputs"] != stream["committed_offset"]
        or stream["inputs"]
        != stream["unique_decisions"]
        + stream["ignored_duplicates"]
        + sum(stream["dead_letters"].values())
        or sum(b["rows"] for b in stream["batches"]) != stream["inputs"]
    ):
        raise ValueError("Unaccounted stream events")
    return {
        "before": before,
        "after": after,
        "stream": stream,
        "online": online,
        "recovery": recovery,
        "throughput_ratio": after["attempts_per_second"] / before["attempts_per_second"],
        "p95_reduction": 1 - after["submission"]["p95_ms"] / before["submission"]["p95_ms"],
        "cache_p50_reduction": 1
        - after["cached_status"]["p50_ms"] / after["cold_status"]["p50_ms"],
    }


def collect():
    sources = {}

    def read(path):
        raw = path.read_bytes()
        sources[path.relative_to(ROOT).as_posix()] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "modified": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
        }
        return json.loads(raw)

    models = {}
    for name in ("banksim", "ibm_aml", "ieee_cis", "paysim"):
        r = read(ART / f"{name}_challenger/results.json")
        t = r["test"]
        m = metrics(t["rows"], t.get("positives", t.get("frauds")), t["tp"], t["alerts"])
        if (m["fp"], m["fn"]) != (t["fp"], t["fn"]):
            raise ValueError(name)
        m.update(ap=t["ap"], threshold=t["threshold"])
        if "test_brier_raw" in r:
            m.update(brier_raw=r["test_brier_raw"], brier_calibrated=r["test_brier_calibrated"])
        models[name] = m
    network = read(ART / "aml_network/results.json")
    for name in ("local", "graph"):
        t = network[name]["test"]
        models["network " + name] = dict(
            metrics(t["rows"], t["positives"], t["tp"], t["alerts"]), ap=t["ap"]
        )
    systems = engineering(
        *(
            read(ART / f"{path}.json")
            for path in (
                "payments/load-before-pool",
                "payments/load",
                "streaming/summary",
                "online/banksim",
                "recovery/verified",
            )
        )
    )
    assumptions = read(ROOT / "config/phase31.json")
    analysis = replay(read, models["banksim"], assumptions)
    return {
        "created": datetime.now(UTC).isoformat(),
        "models": models,
        "systems": systems,
        "assumptions": assumptions,
        "analysis": analysis,
        "sources": sources,
    }


def render(r):
    a = r["analysis"]
    lines = [
        "# FraudLens | Phase 31",
        r["created"],
        "## Offline test results",
        "Separate datasets and thresholds. Compare the two network runs only with each other.",
        "",
        "Dataset | Rows | AP | Precision | Recall | F1 | FPR | Alert rate",
        "---|---:|---:|---:|---:|---:|---:|---:",
    ]
    for name, m in r["models"].items():
        lines.append(
            f"{name} | {m['rows']:,} | "
            + " | ".join(
                f"{m[k]:.3%}" if m[k] is not None else "n/a"
                for k in ("ap", "precision", "recall", "f1", "fpr", "alert_rate")
            )
        )
    lines.extend(
        [
            "",
            "## BankSim policy replay",
            (
                f"Model cutoff {a['threshold']:.5f}. Higher cutoff is halfway to 1. "
                f"Batch scoring took {a['scoring_seconds']:.3f}s. Total fraud amount {a['total_fraud_amount']:,.2f}."
            ),
            (
                "Exploratory test scenarios only. All amounts use synthetic dataset units. "
                "Net versus no alerts = flagged fraud amount × assumed prevention rate "
                "minus cost per intervention and additional friction per false alert. "
                "All intervention types share the same assumptions. No realized savings measured."
            ),
        ]
    )
    for name, case in a["scenarios"].items():
        s = r["assumptions"][name]
        lines.extend(
            [
                "",
                f"### {name}",
                (
                    f"Prevention {s['prevented_fraction']:.0%}, "
                    f"cost per intervention {s['per_alert']}, extra per false alert {s['per_false_alert']}."
                ),
                "",
                "Policy | Alerts | TP | FP | Missed | Flagged fraud amount | Cost | Net",
                "---|---:|---:|---:|---:|---:|---:|---:",
            ]
        )
        for key, m in case.items():
            lines.append(
                f"{key} | {m['alerts']} | {m['tp']} | {m['fp']} | {m['fn']} | "
                f"{m['flagged_fraud_amount']:,.2f} | {m['operating_cost']:,.2f} | {m['net_vs_no_alerts']:,.2f}"
            )
        x, y = case["model"], case["model + rules"]
        lines.extend(
            [
                "",
                (
                    f"Rules added {y['tp'] - x['tp']} detections and {y['fp'] - x['fp']} false alerts. "
                    f"Incremental net {y['net_vs_no_alerts'] - x['net_vs_no_alerts']:+,.2f}."
                ),
            ]
        )
    e = r["systems"]
    p, k, o = e["after"], e["stream"], e["online"]
    times = [b["commit_ms"] for b in k["batches"]]
    lines.extend(
        [
            "",
            "## Local engineering benchmarks",
            (
                "Single runs with saved historical baseline. Timing varies with host load. "
                "See report.json for source timestamps, hashes and raw measurements."
            ),
            "",
            (
                f"- Wallet with {p['concurrency']} workers, {p['post_attempts']} attempts, "
                f"{p['unique_load_payments']} unique payments. {p['attempts_per_second']} attempts/s, "
                f"{p['settled_per_second']} settlements/s, {p['reconciliation_errors']} reconciliation errors."
            ),
            (
                f"- Submission P50/P95/P99 (ms) {p['submission']['p50_ms']} / {p['submission']['p95_ms']} / "
                f"{p['submission']['p99_ms']}. Throughput ratio {e['throughput_ratio']:.2f}x, "
                f"P95 reduction {e['p95_reduction']:.2%}, cached status P50 reduction {e['cache_p50_reduction']:.2%}."
            ),
            (
                f"- Kafka {k['inputs']} inputs, {k['unique_decisions']} decisions, "
                f"{k['inputs_per_second']:.1f} inputs/s including poll and retry. "
                f"Received batch to commit P50/P95 {np.median(times):.1f}/{np.percentile(times, 95):.1f} ms "
                f"across {len(times)} batches of varying size."
            ),
            (
                f"- Redis peak {o['peak_redis_bytes'] / 2**20:.1f} MiB. Online single-event P95 "
                f"{o['single_event_ms']['p95']:.2f} ms."
            ),
            (
                f"- Restore check across {e['recovery']['verified_tables']} tables took "
                f"{e['recovery']['restore_check_seconds']}s."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = collect()
    markdown = render(report)
    out = ART / "phase31"
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    (out / "report.md").write_text(markdown, encoding="utf8")
    print(out)
