# BankSim Kafka lab

Use the local environment with streaming, benchmark and optimization extras,
the Redis executable described in redis-features.md, BankSim silver data,
and the trusted local BankSim challenger. Extract the Apache Kafka 4.3.2
Scala 2.13 distribution into artifacts/kafka-runtime/kafka_2.13-4.3.2.
The launcher uses the jdk4py Java 21 runtime and the distribution's libs.

~~~powershell
.venv/Scripts/python.exe -m scripts.kafka_lab
.venv/Scripts/python.exe -m pytest tests/test_streaming.py tests/test_online.py -q
~~~

The lab starts a fresh KRaft broker on loopback, with plaintext listeners,
no authentication and no replication. Use synthetic inputs on an isolated
machine only. The broker and Redis instance are discarded after the run.
The aggregate report is stored in artifacts/streaming/summary.json.

## Delivery contract

The producer takes the first 12,000 ordered BankSim records, excluding labels.
These are training-period examples for integration testing only. It adds one
retry, one conflicting ID, one invalid JSON message and one out-of-order event.
A single partition keeps customer and merchant state in a common order.
Do not increase partition count without redesigning ownership of shared keys.

The fraud-scorer-v1 group processes up to 1,000 events per batch. A Kafka
transaction publishes banksim.decisions and banksim.dead records and advances
the banksim.payments offset together. Dead letters include the input offset and
a reason. Re-drive requires access to the original source. The simulator aborts
its first transaction after publishing and retries the batch against the same
Redis session. Read-committed verification checks ordered IDs and record counts.

Kafka transactions do not include Redis. Event receipts live in the local
process and Redis session only. After state loss, restart the entire simulation
from the beginning. This does not guarantee exactly-once recovery across process
restarts. The lab performs no ledger posting or payment authorization.
