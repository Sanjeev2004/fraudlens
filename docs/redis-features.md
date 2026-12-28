# BankSim Redis feature lab

Use a local Redis executable on PATH or the portable Windows runtime in
artifacts/redis-runtime/Redis-8.12.2-Windows-x64-msys2. The latter is a
third-party Windows build from redis-windows/redis-windows. Its archive SHA256 is
885bbe7c561448d65b7330a74b173a215a9003ef6299eaf765d6e0f9f775c16a.
The launcher starts a disposable, password-protected loopback instance on a
random port, with persistence off. The model and silver data must already
exist for the full replay.

~~~powershell
uv pip install --python .venv/Scripts/python.exe -e ".[online,benchmark,optimization]"
.venv/Scripts/python.exe -m pytest tests/test_online.py tests/test_banksim_challenger.py -q
.venv/Scripts/python.exe -m scripts.replay_online
~~~

## Event contract

Use one BankHistory instance per ordered stream. Each tuple holds a unique
event ID, integer step, customer token, merchant token, category and integer
minor units. Rows in the replay receive sequence IDs scoped to that run.
Do not use sensitive account identifiers. Key hashing is namespacing, not
anonymization. Send committed observations only. Calling observe advances
history and returns features for the submitted event before its step.

The Lua script reads customer, merchant, pair and category state, stages
all updates and writes them with MSET. Per-step snapshots exclude every
event at the current step. The seven-step window covers [step-7, step).
Amounts accumulate as minor units. Welford statistics use floating point.
A single Redis hash slot holds each session. The pipeline batches independent
atomic events, so retry an interrupted batch with identical IDs. Matching
retries return the original features. Conflicting payloads and events older
than any touched context are rejected.

## Operational limits

Session expiration is a fixed server-clock deadline, one hour by default.
It bounds the cache, independently of event time. History and idempotency
receipts expire together. Start a new session and replay history after loss
or expiry. There is no durable checkpoint or failover. The cache size grows
with the number of events until expiry. The one-slot design is for simulation.

The replay compares categorical values exactly and numeric fields at 1e-6
absolute and relative tolerance against DuckDB, including missing values.
It compares aggregate test classifications with the saved BankSim benchmark.
Latency covers the first 1,000 serial observe calls, including client-side
encoding and decoding. It excludes database reads, scoring, and API latency.
Remaining events use pipelines. Wall time starts after the reference SQL
query is submitted. This is a local replay, not a production load test.
