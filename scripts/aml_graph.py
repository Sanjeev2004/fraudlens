"""Historical directed graph features from the IBM HI-Small simulation."""

from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from scripts.preprocess import DATA, export, literal, require

OUT = Path(__file__).resolve().parents[1] / "artifacts/ibm_aml_challenger"
RAW = DATA / "silver/ibm_aml/transactions.parquet"


def graph(db, source):
    run = db.execute
    # The compact vertex keys are internal only. Never expose these or row IDs to the model.
    run(f"""CREATE TABLE events AS SELECT row_number() OVER ()::INTEGER AS rid,
        epoch(event_time)::BIGINT AS tick, hash(from_bank,from_account) AS src,
        hash(to_bank,to_account) AS dst, paid::DOUBLE AS amount,
        payment_currency AS currency, payment_format AS operation,
        (from_bank<>to_bank)::INTEGER AS cross_bank,
        (payment_currency<>receiving_currency)::INTEGER AS cross_currency,
        split, laundering AS target FROM {source}""")
    run("""CREATE TABLE pairs AS
        SELECT rid, count(*) OVER prev AS pair_count,
        tick-max(tick) OVER prev AS pair_gap,
        CASE WHEN src<dst THEN tick-max(tick) FILTER (src>dst) OVER unordered
             WHEN src>dst THEN tick-max(tick) FILTER (src<dst) OVER unordered END AS reverse_gap
        FROM events
        WINDOW prev AS (PARTITION BY src,dst ORDER BY tick RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
        unordered AS (PARTITION BY least(src,dst),greatest(src,dst) ORDER BY tick RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)""")
    print("Computed prior directed and reverse edges", flush=True)
    for vertex, peer, tag in [("src", "dst", "out"), ("dst", "src", "in")]:
        run(f"""CREATE TABLE {tag}_activity AS SELECT rid,
            count(distinct {peer}) FILTER (WHERE src<>dst) OVER recent AS fan_{tag},
            count(*) OVER recent AS {tag}_24h,
            count(*) OVER brief AS {tag}_1h,
            tick-max(tick) OVER recent AS {tag}_gap
            FROM events WINDOW recent AS (PARTITION BY {vertex} ORDER BY tick
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
            brief AS (PARTITION BY {vertex} ORDER BY tick RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING)""")
        print("Computed", tag, "activity", flush=True)
    run("""CREATE TABLE spending AS SELECT rid,avg(amount) OVER recent AS typical,
        sum(amount) OVER recent AS total_paid_24h FROM events WINDOW recent AS
        (PARTITION BY src,currency ORDER BY tick RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING)""")
    return """SELECT e.* EXCLUDE(src,dst,rid), (src=dst)::INTEGER AS self_transfer,
             p.* EXCLUDE(rid), a.* EXCLUDE(rid), b.* EXCLUDE(rid),
             s.typical, s.total_paid_24h, amount/nullif(typical,0) AS amount_ratio,
             (coalesce(reverse_gap<=86400,false))::INTEGER AS reciprocal_24h
             FROM events e JOIN pairs p USING(rid) JOIN out_activity a USING(rid)
             JOIN in_activity b USING(rid) JOIN spending s USING(rid)"""


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / "graph.parquet"
        with duckdb.connect(
            str(Path(tmp) / "scratch.db"),
            config={"threads": 1, "memory_limit": "1100MB", "preserve_insertion_order": False},
        ) as db:
            sql = graph(db, literal(RAW))
            export(db, sql, path)
            stats = db.execute(f"""SELECT split,count(*),sum(target),sum(reciprocal_24h),
                countif(fan_in>in_24h OR fan_out>out_24h OR reverse_gap<=0 OR pair_gap<=0
                OR in_1h>in_24h OR out_1h>out_24h OR (self_transfer=1 AND reverse_gap IS NOT NULL))
                FROM {literal(path)} GROUP BY split ORDER BY split""").fetchall()
            require(
                [s[:3] for s in stats]
                == [("test", 761639, 1561), ("train", 3554957, 2856), ("validation", 761749, 760)]
                and not any(s[-1] for s in stats),
                "Invalid graph",
            )
        path.replace(OUT / path.name)
    return stats
