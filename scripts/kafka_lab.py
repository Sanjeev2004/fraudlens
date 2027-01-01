"""Disposable Kafka integration replay. Must run with a fresh broker and history."""

import json
from collections import Counter
from time import monotonic

import duckdb
import joblib
from confluent_kafka import Consumer, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

from fraud_detection.decision import Config
from fraud_detection.online import BankHistory
from fraud_detection.streaming import Payment, State, route
from scripts import banksim_challenger as bank
from scripts.local_kafka import broker
from scripts.local_redis import server
from scripts.preprocess import require

INPUT = "banksim.payments"
OUTPUT = "banksim.decisions"
DLQ = "banksim.dead"
GROUP = "fraud-scorer-v1"


def sample():
    with duckdb.connect(config={"threads": 1, "memory_limit": "400MB"}) as db:
        rows = db.execute(
            """SELECT step,customer,merchant,category,cast(amount*100 AS bigint)
            FROM read_parquet(?) ORDER BY step,customer,merchant,category,amount LIMIT 12000""",
            [str(bank.RAW)],
        ).fetchall()
    return [
        Payment(event_id=str(i), step=t, customer=c, merchant=m, category=k, cents=amount)
        for i, (t, c, m, k, amount) in enumerate(rows)
    ]


def receive(consumer, n):
    end = monotonic() + 60
    records = []
    while len(records) < n and monotonic() < end:
        for msg in consumer.consume(min(n - len(records), 1000), timeout=0.5):
            if msg.error():
                raise RuntimeError(msg.error())
            records.append((msg.offset(), msg.value()))
    require(len(records) == n, "Kafka receive timeout")
    return records


def run_lab(host, client, events):
    common = {"bootstrap.servers": host, "log_level": 3}
    admin = AdminClient(common)
    for future in admin.create_topics(
        [NewTopic(name, 1, 1) for name in (INPUT, OUTPUT, DLQ)]
    ).values():
        future.result(timeout=40)
    src = Producer({**common, "enable.idempotence": True, "acks": "all"})
    messages = [e.model_dump_json() for e in events]
    messages.extend(
        [
            messages[0],
            events[0].model_copy(update={"cents": events[0].cents + 1}).model_dump_json(),
            b"bad-json",
            events[0].model_copy(update={"event_id": "late"}).model_dump_json(),
        ]
    )
    failures = []
    for i, msg in enumerate(messages):
        src.produce(
            INPUT,
            key=str(i),
            value=msg,
            on_delivery=lambda err, _: failures.append(err) if err else None,
        )
    require(src.flush(45) == 0 and not failures, "Input delivery failed")
    options = {
        **common,
        "enable.auto.commit": False,
        "auto.offset.reset": "earliest",
        "isolation.level": "read_committed",
        "group.id": GROUP,
    }
    producer = Producer(
        {**common, "transactional.id": "bank-local-scorer", "transaction.timeout.ms": 120000}
    )
    producer.init_transactions(60)
    consumer = Consumer(options)
    consumer.subscribe([INPUT])
    state = State()
    history = BankHistory(client)
    bundle = joblib.load(bank.OUT / "challenger.joblib")
    policy = Config.model_validate_json((bank.ROOT / "config/decision_policy.json").read_bytes())
    processed = duplicates = aborts = 0
    batches = []
    try:
        started = monotonic()
        while processed < len(messages):
            records = receive(consumer, min(1000, len(messages) - processed))
            received = monotonic()
            valid, rejected, dupes, pending, step = state.prepare(records)
            for attempt in range(2):
                outputs = route(valid, history, bundle, policy)
                producer.begin_transaction()
                for key, value in outputs:
                    producer.produce(OUTPUT, key=key, value=value)
                for offset, reason in rejected:
                    producer.produce(
                        DLQ, key=str(offset), value=json.dumps({"offset": offset, "reason": reason})
                    )
                if processed == 0 and attempt == 0:
                    producer.flush(30)
                    producer.abort_transaction(30)
                    aborts += 1
                    first = outputs
                    continue
                if attempt:
                    require(first == outputs, "Non-idempotent Redis retry")
                producer.send_offsets_to_transaction(
                    [TopicPartition(INPUT, 0, records[-1][0] + 1)],
                    consumer.consumer_group_metadata(),
                    30,
                )
                producer.commit_transaction(60)
                break
            state.receipts.update(pending)
            state.step = step
            duplicates += dupes
            processed += len(records)
            batches.append({"rows": len(records), "commit_ms": (monotonic() - received) * 1000})
        elapsed = monotonic() - started
        committed = consumer.committed([TopicPartition(INPUT, 0)], timeout=30)[0].offset
        require(committed == len(messages), "Offset mismatch")
    finally:
        consumer.close()
    results = {}
    for topic, count in [(OUTPUT, len(events)), (DLQ, 3)]:
        reader = Consumer({**options, "group.id": "verify-" + topic})
        try:
            reader.assign([TopicPartition(topic, 0, 0)])
            results[topic] = [json.loads(raw) for _, raw in receive(reader, count)]
            require(reader.poll(1) is None, "Extra committed records")
        finally:
            reader.close()
    decisions = results[OUTPUT]
    require(
        [d["event_id"] for d in decisions] == [e.event_id for e in events],
        "Missing or reordered events",
    )
    errors = Counter(d["reason"] for d in results[DLQ])
    require(
        errors == {"INVALID_SCHEMA": 1, "LATE_EVENT": 1, "EVENT_CONFLICT": 1} and duplicates == 1,
        "Incorrect rejection handling",
    )
    return {
        "inputs": len(messages),
        "consume_to_commit_seconds": elapsed,
        "inputs_per_second": len(messages) / elapsed,
        "batches": batches,
        "committed_offset": committed,
        "unique_decisions": len(decisions),
        "ignored_duplicates": duplicates,
        "aborted_and_retried": aborts,
        "dead_letters": dict(errors),
        "actions": dict(Counter(d["action"] for d in decisions)),
        "policy": policy.version,
    }


def run():
    events = sample()
    with broker() as host, server() as client:
        report = run_lab(host, client, events)
    path = bank.ROOT / "artifacts/streaming"
    path.mkdir(parents=True, exist_ok=True)
    (path / "summary.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(run())
