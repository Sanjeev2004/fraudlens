"""Post-hoc inspection only. Label lookups never enter graph fitting."""

import json
from pathlib import Path

import numpy as np

from scripts.aml_network import CUTOFF, OUT, RAW, connect


def evidence():
    summary = json.loads((OUT / "network.json").read_text())
    with np.load(OUT / "snapshot.npz") as snapshot, connect() as db:
        keys = snapshot["keys"]
        labels = snapshot["labels"]
        for sample in summary["examples"]:
            nodes = sample["nodes"]
            focus = [int(keys[v]) for v in nodes]
            rows = db.execute(
                """WITH history AS (
                SELECT hash(from_bank,from_account) AS src,hash(to_bank,to_account) AS dst,
                    event_time,paid,payment_currency, laundering FROM read_parquet(?)
                    WHERE event_time<?::timestamp AND split='train')
                SELECT src,dst,count(*),min(event_time),first(paid ORDER BY event_time,paid),
                first(payment_currency ORDER BY event_time,paid),sum(laundering)
                FROM history WHERE src<>dst AND
                (src IN (SELECT unnest(?::UBIGINT[])) OR dst IN (SELECT unnest(?::UBIGINT[])))
                GROUP BY src,dst ORDER BY min(event_time),src,dst""",
                [str(RAW), CUTOFF, focus, focus],
            ).fetchall()
            ring = set(zip(nodes, nodes[1:] + nodes[:1], strict=True))
            sample["links"] = []
            for u, v, n, t, amount, currency, positive in rows:
                a, b = map(int, np.searchsorted(keys, np.array([u, v], dtype=np.uint64)))
                sample["links"].append(
                    {
                        "a": a,
                        "b": b,
                        "n": n,
                        "time": str(t),
                        "first": str(amount),
                        "currency": currency,
                        "positive": int(positive),
                        "ring": (a, b) in ring,
                    }
                )
            assert sum(x["ring"] for x in sample["links"]) == 3
            sample["groups"] = {
                str(i): int(labels[i]) for x in sample["links"] for i in (x["a"], x["b"])
            }
    return summary


def main():
    network = evidence()
    data = {
        "network": network,
        "metrics": json.loads((OUT / "results.json").read_text()),
        "challenger": json.loads(
            (Path(__file__).parents[1] / "src/fraud_detection/aml_benchmark.json").read_text()
        ),
    }
    (OUT / "evidence.json").write_text(json.dumps(network, indent=2))
    print(
        [
            (x["n"], x["positive"])
            for case in network["examples"]
            for x in case["links"]
            if x["ring"]
        ]
    )
    template = Path(__file__).with_name("aml_explorer.html").read_text(encoding="utf-8-sig")
    (OUT / "explorer.html").write_text(
        template.replace("__REPORT__", json.dumps(data).replace("<", r"\u003c")), encoding="utf8"
    )


if __name__ == "__main__":
    main()
