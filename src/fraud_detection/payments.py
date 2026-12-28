"""Single-operator BankSim sandbox. One ordered outbox worker per fresh session."""

import json
import secrets
from contextlib import asynccontextmanager
from threading import Event, Thread
from typing import Annotated
from uuid import UUID

import psycopg
from confluent_kafka import Consumer, Producer
from confluent_kafka.admin import AdminClient, NewTopic
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.analyst import analytics, dashboard
from fraud_detection.ledger import post
from fraud_detection.online import BankHistory
from fraud_detection.streaming import Payment, route

INPUT = "wallet.requests"
OUTPUT = "wallet.decisions"


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer: str = Field(pattern=r"^C[0-9]{1,16}$")
    merchant: str = Field(pattern=r"^M[0-9]{1,16}$")
    category: str = Field(min_length=1, max_length=128)
    amount_minor: int = Field(strict=True, gt=0, lt=2**46)
    step: int = Field(strict=True, ge=0, lt=2**31)


def fetch(db, key):
    row = db.execute(
        "SELECT status,decision,transfer_id FROM ledger.payment_requests WHERE id=%s", (key,)
    ).fetchone()
    if not row:
        raise HTTPException(404, "Unknown payment")
    return {"id": str(key), "status": row[0], "decision": row[1], "transfer_id": row[2]}


def reserve(db, key, body):
    with db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(81723002)")
        old = db.execute(
            "SELECT payload FROM ledger.payment_requests WHERE id=%s", (key,)
        ).fetchone()
        if old:
            if old[0] != body.model_dump():
                raise HTTPException(409, "Request ID reused with different details")
            return fetch(db, key)
        last = db.execute("""SELECT (payload->>'step')::int FROM ledger.payment_requests
                         ORDER BY seq DESC LIMIT 1""").fetchone()
        if last and body.step < last[0]:
            raise HTTPException(409, "Earlier simulation step")
        ids = db.execute(
            """SELECT reference FROM ledger.accounts WHERE kind='wallet'
            AND currency='INR' AND reference IN (%s,%s)""",
            (body.customer, body.merchant),
        ).fetchall()
        if len(ids) != 2:
            raise HTTPException(422, "Unknown demo wallet")
        db.execute(
            "INSERT INTO ledger.payment_requests(id,payload) VALUES(%s,%s)",
            (key, Jsonb(body.model_dump())),
        )
        return fetch(db, key)


def settle(db, key, decision):
    with db.transaction():
        payload, status = db.execute(
            """SELECT payload,status FROM ledger.payment_requests
            WHERE id=%s FOR UPDATE""",
            (key,),
        ).fetchone()
        if status != "PENDING":
            return fetch(db, key)
        action = decision["action"]
        transfer = None
        if action == "APPROVE":
            sender, recipient = db.execute(
                """SELECT a.id,b.id FROM ledger.accounts a,ledger.accounts b
                WHERE a.reference=%s AND b.reference=%s""",
                (payload["customer"], payload["merchant"]),
            ).fetchone()
            try:
                transfer = post(db, key, sender, recipient, payload["amount_minor"])
                action = "POSTED"
            except psycopg.errors.CheckViolation as exc:
                if exc.diag.message_primary != "insufficient funds":
                    raise
                action = "INSUFFICIENT_FUNDS"
        db.execute(
            """UPDATE ledger.payment_requests SET status=%s,decision=%s,
            transfer_id=%s WHERE id=%s""",
            (action, Jsonb(decision), transfer, key),
        )
        return fetch(db, key)


class Worker:
    def __init__(self, dsn, host, redis, bundle, policy):
        self.dsn = dsn
        self.history = BankHistory(redis)
        self.bundle = bundle
        self.policy = policy
        self.stop = Event()
        self.error = None
        self.options = {"bootstrap.servers": host, "log_level": 3}
        self.thread = Thread(target=self.process, daemon=True)

    def process(self):
        consumer = None
        try:
            producer = Producer(
                {**self.options, "enable.idempotence": True, "message.timeout.ms": 15000}
            )
            consumer = Consumer(
                {
                    **self.options,
                    "group.id": "wallet-worker",
                    "enable.auto.commit": False,
                    "auto.offset.reset": "earliest",
                }
            )
            consumer.subscribe([INPUT])
            with psycopg.connect(self.dsn, autocommit=True) as db:
                self.loop(db, producer, consumer)
        except Exception as exc:  # noqa: BLE001 - capture worker failure for the API
            self.error = exc
        finally:
            if consumer is not None:
                consumer.close()

    def loop(self, db, producer, consumer):
        def publish(topic, key, data):
            failures = []
            producer.produce(
                topic,
                key=str(key),
                value=json.dumps(data),
                on_delivery=lambda err, _: failures.append(err) if err else None,
            )
            if producer.flush(20) or failures:
                raise RuntimeError("Kafka delivery failed")

        while not self.stop.is_set():
            row = db.execute("""SELECT id FROM ledger.payment_requests WHERE published_at IS NULL
                              ORDER BY seq LIMIT 1""").fetchone()
            if row:
                publish(INPUT, row[0], str(row[0]))
                db.execute("UPDATE ledger.payment_requests SET published_at=now() WHERE id=%s", row)
            msg = consumer.poll(0.1)
            if msg is None:
                continue
            if msg.error():
                raise RuntimeError(msg.error())
            key = UUID(json.loads(msg.value()))
            payload, status = db.execute(
                "SELECT payload,status FROM ledger.payment_requests WHERE id=%s", (key,)
            ).fetchone()
            if status == "PENDING":
                p = Payment(
                    event_id=str(key),
                    step=payload["step"],
                    customer=payload["customer"],
                    merchant=payload["merchant"],
                    category=payload["category"],
                    cents=payload["amount_minor"],
                )
                output = route([(msg.offset(), p.event())], self.history, self.bundle, self.policy)
                result = settle(db, key, json.loads(output[0][1]))
            else:
                result = fetch(db, key)
            publish(OUTPUT, key, result)
            consumer.commit(message=msg, asynchronous=False)


def create_app(worker, token, metrics=None):
    if not token:
        raise ValueError("API key required")

    @asynccontextmanager
    async def lifespan(app):
        admin = AdminClient(worker.options)
        for future in admin.create_topics(
            [NewTopic(name, 1, 1) for name in (INPUT, OUTPUT)]
        ).values():
            future.result(timeout=45)
        worker.thread.start()
        try:
            yield
        finally:
            worker.stop.set()
            worker.thread.join(timeout=45)
            if worker.thread.is_alive():
                raise RuntimeError("Worker shutdown timed out")

    def auth(x_demo_key: str = Header(default="")):
        if not secrets.compare_digest(token.encode(), x_demo_key.encode()):
            raise HTTPException(401, "Demo key required")

    app = FastAPI(title="FraudLens payment simulation", lifespan=lifespan)
    app.get("/", include_in_schema=False)(dashboard)
    secured = APIRouter(dependencies=[Depends(auth)])
    analytics(secured, worker, metrics)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(status_code=422, content={"detail": "Invalid payment or ID"})

    @secured.post("/payments", status_code=202)
    def submit(body: Request, idempotency_key: Annotated[UUID, Header()]):
        if worker.error or not worker.thread.is_alive():
            raise HTTPException(503, "Worker unavailable")
        if body.category not in worker.bundle["categories"]:
            raise HTTPException(422, "Unknown BankSim category")
        with psycopg.connect(worker.dsn, autocommit=True) as db:
            return reserve(db, idempotency_key, body)

    @secured.get("/payments/{payment_id}")
    def status(payment_id: UUID):
        with psycopg.connect(worker.dsn, autocommit=True) as db:
            return fetch(db, payment_id)

    @secured.get("/wallets/{reference}")
    def wallet(reference: str):
        with psycopg.connect(worker.dsn) as db:
            row = db.execute(
                """SELECT balance_minor,currency FROM ledger.accounts
                WHERE reference=%s AND kind='wallet'""",
                (reference,),
            ).fetchone()
            if not row:
                raise HTTPException(404, "Unknown wallet")
            return {"balance_minor": row[0], "currency": row[1]}

    app.include_router(secured)
    return app
