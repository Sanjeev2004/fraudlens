"""Validate raw-to-gold stages and atomically publish an operations summary."""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from scripts.features import build
from scripts.model_monitor import drift
from scripts.preprocess import DATA, SPECS, preprocess, require

OUT = DATA.parent / "artifacts/pipeline"


def run(rebuild=False):
    started = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    report = {"started": datetime.now(UTC).isoformat(), "datasets": {}}
    with duckdb.connect(config={"threads": 1, "memory_limit": "500MB"}) as db:
        for name, (clock, label, _, expected, positives) in SPECS.items():
            silver = DATA / "silver" / name / "transactions.parquet"
            gold = DATA / "gold" / name / "features.parquet"
            missing = not silver.exists()
            if rebuild or missing:
                preprocess(name)
            if (
                rebuild
                or missing
                or not gold.exists()
                or silver.stat().st_mtime_ns > gold.stat().st_mtime_ns
            ):
                build(name)
            base = db.execute(
                f"""SELECT split,count(*),sum({label}),min({clock}),max({clock})
                FROM read_parquet(?) GROUP BY split ORDER BY min({clock})""",
                [str(silver)],
            ).fetchall()
            require(
                [s[0] for s in base] == ["train", "validation", "test"]
                and base[0][4] < base[1][3]
                and base[1][4] < base[2][3],
                name + " time split",
            )
            require(
                sum(s[1] for s in base) == expected and sum(s[2] for s in base) == positives,
                name + " audit",
            )
            rows = db.execute(
                """SELECT split,count(*),sum(target),countif(
                amount IS NULL OR NOT isfinite(amount) OR recent_count>prior_count OR
                time_since_last<=0 OR (split='unlabelled' AND target IS NOT NULL) OR
                (split!='unlabelled' AND (target IS NULL OR target NOT IN (0,1))))
                FROM read_parquet(?) GROUP BY split""",
                [str(gold)],
            ).fetchall()
            wanted = {s[0]: s[1:3] for s in base}
            if name == "ieee_cis":
                wanted["unlabelled"] = (506691, None)
            require(
                {s[0]: s[1:3] for s in rows} == wanted and not any(s[3] for s in rows),
                name + " gold",
            )
            report["datasets"][name] = {
                "labelled": expected,
                "positive": positives,
                "total": sum(r[1] for r in rows),
                "operation_tv": drift(db, gold),
                "splits": wanted,
            }
            print(name, expected, flush=True)
    report.update(
        completed=datetime.now(UTC).isoformat(), seconds=round(time.monotonic() - started, 2)
    )
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / "latest.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
        path.replace(OUT / "latest.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--every-minutes", type=int, default=0)
    args = parser.parse_args()
    if args.every_minutes < 0:
        parser.error("Interval must be positive")
    while True:
        run(args.rebuild)
        if not args.every_minutes:
            break
        time.sleep(60 * args.every_minutes)
