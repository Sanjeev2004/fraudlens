"""Build chronological transaction features without target-derived histories."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from scripts.preprocess import DATA, SPECS, export, literal, require

# Entity, counterparty, numeric time, window width, request attributes.
CONFIG = {
    "paysim": ("nameOrig", "nameDest", "step", 24, {"operation": "type"}),
    "banksim": ("customer", "merchant", "step", 7, {"operation": "category"}),
    "ieee_cis": (
        "card1",
        "NULL",
        "TransactionDT",
        86400,
        {"operation": "ProductCD", "network": "card4", "card_kind": "card6"},
    ),
    "ibm_aml": (
        "(from_bank,from_account,payment_currency)",
        "(to_bank,to_account)",
        "epoch(event_time)::BIGINT",
        86400,
        {
            "operation": "payment_format",
            "currency": "payment_currency",
            "cross_bank": "from_bank<>to_bank",
            "cross_currency": "payment_currency<>receiving_currency",
        },
    ),
}


def query(name, source):
    entity, peer, clock, width, attrs = CONFIG[name]
    _, label, amount, _, _ = SPECS[name]
    graph = name != "ieee_cis"
    extra = ", ".join(f"{expr} AS {col}" for col, expr in attrs.items())
    features = [
        "amount",
        "log_amount",
        *attrs,
        "recent_count",
        "recent_mean",
        "amount_vs_mean",
        "prior_count",
        "time_since_last",
    ]
    edge = ""
    if graph:
        features.append("prior_unique_peers")
        edge = ", count(DISTINCT peer) OVER history AS prior_unique_peers"
    key = "TransactionID," if not graph else ""
    sql = f"""
    WITH events AS (
       SELECT {key} split, {label} AS target, {clock} AS tick,
              {entity} AS entity_id, {peer} AS peer, {amount} AS amount, {extra}
       FROM {source}
    ), enriched AS (
       SELECT * EXCLUDE(entity_id, peer), ln(1+amount) AS log_amount,
          count(*) OVER recent AS recent_count,
          avg(amount) OVER recent AS recent_mean,
          count(*) OVER history AS prior_count,
          tick - max(tick) OVER history AS time_since_last
          {edge}
       FROM events
       WINDOW history AS (PARTITION BY entity_id ORDER BY tick
                          RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
              recent AS (PARTITION BY entity_id ORDER BY tick
                         RANGE BETWEEN {width} PRECEDING AND 1 PRECEDING)
    )
    SELECT *, amount/nullif(recent_mean,0) AS amount_vs_mean FROM enriched
    """
    return sql, features


def build(name):
    base = DATA / "silver" / name
    out = DATA / "gold" / name
    out.mkdir(parents=True, exist_ok=True)
    raw = literal(base / "transactions.parquet")
    source = raw
    if name == "ieee_cis":
        other = literal(base / "unlabelled.parquet")
        source = f"""(SELECT * FROM {raw} UNION ALL BY NAME
                     SELECT *, 'unlabelled' AS split FROM {other})"""
    sql, features = query(name, source)
    with TemporaryDirectory(dir=out) as folder:
        path = Path(folder) / "features.parquet"
        with duckdb.connect(
            config={
                "threads": 1,
                "memory_limit": "1200MB",
                "temp_directory": folder,
                "preserve_insertion_order": False,
            }
        ) as db:
            run = db.execute
            if name == "ieee_cis":
                require(
                    run(f"SELECT countif(card1 IS NULL) FROM {source}").fetchone()[0] == 0,
                    "Missing card grouping key",
                )
                require(
                    run(f"SELECT max(TransactionDT) FROM {raw}").fetchone()[0]
                    < run(f"SELECT min(TransactionDT) FROM {other}").fetchone()[0],
                    "External transactions overlap training history",
                )
            export(db, sql, path)
            result = literal(path)
            expected = run(f"""SELECT split,count(*),sum({SPECS[name][1]}) FROM {source}
                             GROUP BY split ORDER BY split""").fetchall()
            actual = run(f"""SELECT split,count(*),sum(target) FROM {result}
                           GROUP BY split ORDER BY split""").fetchall()
            require(actual == expected, "Split or target mismatch")
            bad = " OR prior_unique_peers>prior_count" if name != "ieee_cis" else ""
            require(
                not run(f"""SELECT count(*) FROM {result} WHERE
                recent_count>prior_count OR time_since_last<=0 OR
                (prior_count=0)<>(time_since_last IS NULL) OR
                (recent_count=0)<>(recent_mean IS NULL) OR
                NOT isfinite(amount_vs_mean) {bad}""").fetchone()[0],
                "Invalid history",
            )
            covered = run(f"SELECT countif(prior_count>0) FROM {result}").fetchone()[0]
        entity, peer, clock, width, _ = CONFIG[name]
        report = {
            "dataset": name,
            "features": features,
            "entity": entity,
            "peer": peer,
            "clock": clock,
            "recent_window": width,
            "rows_with_history": covered,
            "splits": [{"split": s, "rows": n, "positives": p} for s, n, p in actual],
        }
        manifest = path.with_name("manifest.json")
        manifest.write_text(json.dumps(report, indent=2), encoding="utf8")
        path.replace(out / path.name)
        manifest.replace(out / manifest.name)
    return report
