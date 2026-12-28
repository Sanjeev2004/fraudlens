"""Replay all BankSim transactions against an isolated Redis instance."""

import json
from time import perf_counter

import duckdb
import joblib
import numpy as np
import pandas as pd

from fraud_detection.online import BankHistory
from scripts import banksim_challenger as bank
from scripts.local_redis import server
from scripts.preprocess import literal, require


def run():
    bundle = joblib.load(bank.OUT / "challenger.joblib")
    times = []
    numeric = [k for k in bank.FIELDS if k != "category"]
    counts = {"rows": 0, "tp": 0, "fp": 0, "fn": 0}
    with server() as client, duckdb.connect(config={"threads": 1, "memory_limit": "600MB"}) as db:
        history = BankHistory(client)
        sql = bank.history(literal(bank.RAW), include_customer=True)
        stream = db.execute(
            f"SELECT * FROM ({sql}) ORDER BY step,customer,merchant,amount,category"
        )
        start = perf_counter()
        while True:
            df = stream.fetch_df_chunk(1)
            if df.empty:
                break
            events = [
                (
                    str(counts["rows"] + i),
                    int(r.step),
                    r.customer,
                    r.merchant,
                    r.category,
                    round(r.amount * 100),
                )
                for i, r in enumerate(df.itertuples())
            ]
            if len(times) < 1000:
                output = []
                for event in events[:1000]:
                    before = perf_counter()
                    output.append(history.observe(event))
                    times.append((perf_counter() - before) * 1000)
                output.extend(history.batch(events[1000:]))
            else:
                output = history.batch(events)
            online = pd.DataFrame(output)
            for col in numeric:
                np.testing.assert_allclose(
                    online[col].to_numpy(dtype=float),
                    df[col].to_numpy(dtype=float, na_value=np.nan),
                    rtol=1e-6,
                    atol=1e-6,
                    err_msg=col,
                )
            require(online.category.equals(df.category), "Category mismatch")
            test = df.split.eq("test")
            if test.any():
                pred = bank.scores(bundle, online[test]) >= bundle["threshold"]
                labels = df.loc[test, "fraud"].to_numpy() == 1
                counts["tp"] += int((pred & labels).sum())
                counts["fp"] += int((pred & ~labels).sum())
                counts["fn"] += int((~pred & labels).sum())
            counts["rows"] += len(df)
            if counts["rows"] % 102400 == 0:
                print(counts, flush=True)
        expected = json.loads((bank.OUT / "results.json").read_text())["test"]
        require(
            counts["rows"] == 594643 and all(counts[k] == expected[k] for k in ("tp", "fp", "fn")),
            "Replay counts differ",
        )
        result = {
            **counts,
            "fields": len(bank.FIELDS),
            "seconds": perf_counter() - start,
            "single_event_ms": dict(
                zip(["p50", "p95", "p99"], np.percentile(times, [50, 95, 99]).tolist(), strict=True)
            ),
            "redis_version": client.info("server")["redis_version"],
            "peak_redis_bytes": client.info("memory")["used_memory_peak"],
        }
    out = bank.ROOT / "artifacts/online"
    out.mkdir(parents=True, exist_ok=True)
    (out / "banksim.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(run())
