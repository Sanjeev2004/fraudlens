"""Local preprocessing for the four FraudLens audits."""

import csv
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

DATA = Path(__file__).resolve().parents[1] / "data"
# Snapshot checks from the audit. Changes require an explicit dataset review.
SPECS = {
    "paysim": ("step", "isFraud", "amount", 6362620, 8213),
    "banksim": ("step", "fraud", "amount", 594643, 7200),
    "ieee_cis": ("TransactionDT", "isFraud", "TransactionAmt", 590540, 20663),
    "ibm_aml": ("event_time", "laundering", "paid", 5078345, 5177),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def source(path):
    return f"read_csv({literal(path)}, header=true, all_varchar=true, parallel=false)"


def export(db, query, path):
    db.execute(
        f"COPY ({query}) TO {literal(path)} "
        "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 16384)"
    )


def quoted(name):
    return f"trim(trim({name}), chr(39)) AS {name}"


def prepare(db, name, work, report):
    run = db.execute
    if name == "paysim":
        raw = source(DATA / name / "PS_20174392719_1491204439457_log.csv")
        run(f"""CREATE TABLE tx AS SELECT step::INTEGER step, type, amount::DECIMAL(20,2) amount,
            nameOrig, oldbalanceOrg::DECIMAL(20,2) oldbalanceOrg,
            newbalanceOrig::DECIMAL(20,2) newbalanceOrig, nameDest,
            oldbalanceDest::DECIMAL(20,2) oldbalanceDest,
            newbalanceDest::DECIMAL(20,2) newbalanceDest,
            isFraud::TINYINT isFraud, isFlaggedFraud::TINYINT isFlaggedFraud FROM {raw}""")
        require(
            not run("""SELECT count(*) FROM tx WHERE nameOrig IS NULL OR nameDest IS NULL
            OR type IS NULL OR type NOT IN ('TRANSFER','PAYMENT','CASH_IN','CASH_OUT','DEBIT')
            OR isFlaggedFraud IS NULL OR isFlaggedFraud NOT IN (0,1)""").fetchone()[0],
            "Bad payment",
        )
        report["balance_checks_type_rows_origin_mismatch_dest_checked_dest_mismatch"] = run("""
            WITH moves AS (SELECT *, IF(type='CASH_IN',amount,-amount) movement,
            nameDest NOT LIKE 'M%' AND (oldbalanceDest<>0 OR newbalanceDest<>0) eligible FROM tx)
            SELECT type,count(*),countif(abs(newbalanceOrig-oldbalanceOrg-movement)>0.01),
            countif(eligible),countif(eligible AND abs(newbalanceDest-oldbalanceDest+movement)>0.01)
            FROM moves GROUP BY type ORDER BY type""").fetchall()
        report["excluded_at_authorization"] = ["newbalanceOrig", "newbalanceDest", "isFlaggedFraud"]
        report["allowed_request_fields"] = ["step", "type", "amount"]
    elif name == "banksim":
        raw = source(DATA / name / "bs140513_032310.csv")
        fields = ["customer", "age", "gender", "zipcodeOri", "merchant", "zipMerchant", "category"]
        run(f"""CREATE TABLE tx AS SELECT step::INTEGER step,
            {",".join(map(quoted, fields))}, amount::DECIMAL(20,2) amount,
            fraud::TINYINT fraud FROM {raw}""")
        require(
            not run("""SELECT count(*) FROM tx WHERE coalesce(customer,'')=''
            OR coalesce(merchant,'')=''""").fetchone()[0],
            "Missing entity",
        )
        raw = source(DATA / name / "bsNET140513_032310.csv")
        run(f"""CREATE TABLE edges AS SELECT trim(Source,chr(39)) customer,
            trim(Target,chr(39)) merchant, Weight::DECIMAL(20,2) amount,
            trim(typeTrans,chr(39)) category, fraud::TINYINT fraud FROM {raw}""")
        run("CREATE VIEW projected AS SELECT customer,merchant,amount,category,fraud FROM tx")
        for left, right in [("edges", "projected"), ("projected", "edges")]:
            require(
                not run(
                    f"SELECT * FROM {left} EXCEPT ALL SELECT * FROM {right} LIMIT 1"
                ).fetchall(),
                "Network projection differs from transactions",
            )
        report["network_projection_verified"] = True
        report["constant_columns"] = [
            x for x in fields if run(f"SELECT count(distinct {x}) FROM tx").fetchone()[0] == 1
        ]
    elif name == "ibm_aml":
        raw = source(DATA / "ibm-aml" / "HI-Small_Trans.csv")
        run(f"""CREATE TABLE tx AS SELECT strptime(ts,'%Y/%m/%d %H:%M') event_time,
            from_bank,from_account,to_bank,to_account, received::DECIMAL(30,8) received,
            receiving_currency, paid::DECIMAL(30,8) paid,payment_currency,payment_format,
            label::TINYINT laundering FROM {raw} AS r(ts,from_bank,from_account,to_bank,
            to_account,received,receiving_currency,paid,payment_currency,payment_format,label)""")
        require(
            not run("""SELECT count(*) FROM tx WHERE received IS NULL OR received<0 OR
            from_bank IS NULL OR from_account IS NULL OR to_bank IS NULL OR to_account IS NULL
            OR receiving_currency IS NULL OR payment_currency IS NULL""").fetchone()[0],
            "Bad transfer",
        )
        report["cross_currency"], report["same_currency_amount_mismatch"] = run("""
            SELECT countif(receiving_currency<>payment_currency),
            countif(receiving_currency=payment_currency AND paid<>received) FROM tx""").fetchone()
        report["graph_keys"] = [["from_bank", "from_account"], ["to_bank", "to_account"]]
    else:
        ieee(db, work, report)


def ieee(db, work, report):
    run = db.execute
    folder = DATA / "ieee-fraud-detection"
    for part in ["train", "test"]:
        for kind in ["identity", "transaction"]:
            path = folder / f"{part}_{kind}.csv"
            with path.open(encoding="utf-8-sig") as f:
                columns = next(csv.reader(f))
            expr = []
            for raw in columns:
                key = raw.replace("id-", "id_")
                dtype = "DOUBLE"
                if key in ["TransactionID", "TransactionDT"]:
                    dtype = "INTEGER"
                elif key == "isFraud":
                    dtype = "TINYINT"
                elif key == "TransactionAmt":
                    dtype = "DECIMAL(18,3)"
                elif key.startswith(("M", "Device")) or key in {
                    "card4",
                    "card6",
                    "ProductCD",
                    "P_emaildomain",
                    "R_emaildomain",
                    "id_12",
                    "id_15",
                    "id_16",
                    "id_23",
                    "id_27",
                    "id_28",
                    "id_29",
                    "id_30",
                    "id_31",
                    "id_33",
                    "id_34",
                    "id_35",
                    "id_36",
                    "id_37",
                    "id_38",
                }:
                    dtype = "VARCHAR"
                expr.append(f'"{raw}"::{dtype} AS "{key}"')
            table = "ids" if kind == "identity" else "payments"
            run(f"CREATE OR REPLACE TABLE {table} AS SELECT {','.join(expr)} FROM {source(path)}")
            require(
                run(f"SELECT count(*)=count(distinct TransactionID) FROM {table}").fetchone()[0],
                f"Invalid key in {path.name}",
            )
        require(
            not run("SELECT * FROM ids ANTI JOIN payments USING(TransactionID) LIMIT 1").fetchall(),
            "Orphan identities",
        )
        query = """SELECT p.*,i.* EXCLUDE(TransactionID),i.TransactionID IS NOT NULL has_identity
                 FROM payments p LEFT JOIN ids i USING(TransactionID)"""
        report[part + "_identities"] = run("SELECT count(*) FROM ids").fetchone()[0]
        if part == "train":
            run("CREATE TABLE tx AS " + query)
        else:
            require(run("SELECT count(*) FROM payments").fetchone()[0] == 506691, "Test count")
            require(
                not run("SELECT 1 FROM payments JOIN tx USING(TransactionID) LIMIT 1").fetchall(),
                "Overlapping IDs",
            )
            export(db, query, work / "unlabelled.parquet")
            test = run(f"DESCRIBE SELECT * FROM {literal(work / 'unlabelled.parquet')}").fetchall()
            require(
                [r[:2] for r in test]
                == [r[:2] for r in run("DESCRIBE tx").fetchall() if r[0] != "isFraud"],
                "Feature schema mismatch",
            )
    report["missing_policy"] = "Retain nulls. Fit any imputation on training rows only."


def preprocess(name):
    t, y, a, n, pos = SPECS[name]
    out = DATA / "silver" / name
    out.mkdir(parents=True, exist_ok=True)
    report = {"dataset": name, "target": y, "time": t}
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        with duckdb.connect(
            str(work / "scratch.db"), config={"threads": 1, "memory_limit": "850MB"}
        ) as db:
            run = db.execute
            run("SET preserve_insertion_order=false")
            prepare(db, name, work, report)
            require(
                run(f"""SELECT count(*),sum({y}),countif({y} IS NULL OR {y} NOT IN (0,1)
                OR {t} IS NULL OR {a} IS NULL OR {a}<0) FROM tx""").fetchone()
                == (n, pos, 0),
                "Unexpected row count, label sum, missing time or invalid amount/label",
            )
            if name != "ieee_cis":
                report["repeated_row_hashes_retained"] = run(
                    "SELECT count(*)-count(distinct hash(tx)) FROM tx"
                ).fetchone()[0]
            first, second = run(f"SELECT quantile_disc({t},[0.70,0.85]) FROM tx").fetchone()[0]
            path = work / "transactions.parquet"
            export(
                db,
                f"""SELECT *,CASE WHEN {t}<={literal(first)} THEN 'train'
                WHEN {t}<={literal(second)} THEN 'validation' ELSE 'test' END AS split FROM tx""",
                path,
            )
            stats = run(f"""SELECT split,count(*),sum({y}),min({t}),max({t})
                FROM {literal(path)} GROUP BY split ORDER BY min({t})""").fetchall()
            require(
                [s[0] for s in stats] == ["train", "validation", "test"]
                and all(i[4] < j[3] for i, j in itertools.pairwise(stats))
                and sum(s[1] for s in stats) == n
                and sum(s[2] for s in stats) == pos,
                "Invalid split",
            )
            report["splits"] = [
                dict(zip(["split", "rows", "positives", "start", "end"], s)) for s in stats
            ]
            if name == "paysim":
                export(
                    db,
                    f"SELECT step,type,amount,isFraud,split FROM {literal(path)}",
                    work / "authorization.parquet",
                )
        (work / "audit.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        for file in work.glob("*.parquet"):
            file.replace(out / file.name)
        (work / "audit.json").replace(out / "audit.json")
    return report
