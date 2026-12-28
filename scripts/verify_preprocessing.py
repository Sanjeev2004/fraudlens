"""Read back the published datasets independently of notebook state."""

import json

from preprocess import DATA, SPECS, duckdb, literal, require


def verify():
    with duckdb.connect(config={"memory_limit": "600MB", "threads": 1}) as db:
        run = db.execute
        for name, (time, label, amount, total, positives) in SPECS.items():
            folder = DATA / "silver" / name
            audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
            path = literal(folder / "transactions.parquet")
            stats = run(f"""
                SELECT split, count(*), sum({label}), min({time}), max({time})
                FROM {path} GROUP BY split ORDER BY min({time})
            """).fetchall()
            require(sum(s[1] for s in stats) == total, name)
            require(sum(s[2] for s in stats) == positives, name)
            require([s[0] for s in stats] == ["train", "validation", "test"], name)
            require(stats[0][4] < stats[1][3] and stats[1][4] < stats[2][3], name)
            for row, expected in zip(stats, audit["splits"], strict=True):
                require(list(map(str, row)) == list(map(str, expected.values())), name)
            if name == "paysim":
                auth = literal(folder / "authorization.parquet")
                cols = run(f"SELECT * FROM {auth} LIMIT 0").description
                require(
                    [x[0] for x in cols] == ["step", "type", "amount", "isFraud", "split"], name
                )
                require(
                    run(f"""SELECT split,count(*),sum(isFraud),min(step),max(step)
                    FROM {auth} GROUP BY split ORDER BY min(step)""").fetchall()
                    == stats,
                    name,
                )
            if name == "ieee_cis":
                test = literal(folder / "unlabelled.parquet")
                require(
                    run(f"SELECT count(distinct TransactionID) FROM {test}").fetchone()[0]
                    == 506691,
                    name,
                )
                require(
                    "isFraud"
                    not in [x[0] for x in run(f"DESCRIBE SELECT * FROM {test}").fetchall()],
                    name,
                )
            print(name, stats, flush=True)


if __name__ == "__main__":
    verify()
