"""Backup and restore a lab ledger in an isolated PostgreSQL cluster."""

import hashlib
import json
import os
import subprocess
import time
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql

from fraud_detection.ledger import account, migrate, post, reconcile
from scripts.local_pg import cluster

OUT = Path(__file__).resolve().parents[1] / "artifacts/recovery"


def invoke(dsn, program, *args):
    config = psycopg.conninfo.conninfo_to_dict(dsn)
    binary = (
        Path(find_spec("pgserver").origin).parent
        / "pginstall/bin"
        / (program + (".exe" if os.name == "nt" else ""))
    )
    subprocess.run(
        [
            binary,
            "-h",
            config["host"],
            "-p",
            config["port"],
            "-U",
            config["user"],
            "-d",
            config["dbname"],
            *args,
        ],
        env={**os.environ, "PGPASSWORD": config["password"]},
        timeout=120,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def fingerprint(db):
    tables = db.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname='ledger' ORDER BY tablename"
    ).fetchall()
    result = {}
    for (name,) in tables:
        digest = hashlib.sha256()
        count = 0
        with db.cursor().copy(
            sql.SQL(
                "COPY (SELECT to_jsonb(t)::text AS value FROM ledger.{} t ORDER BY value) TO STDOUT"
            ).format(sql.Identifier(name))
        ) as stream:
            for row in stream:
                count += 1
                digest.update(row)
        result[name] = [count, digest.hexdigest()]
    if reconcile(db):
        raise RuntimeError("Unbalanced ledger")
    return result


def drill(dsn):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (uuid4().hex + ".dump")
    with psycopg.connect(dsn) as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snapshot = db.execute("SELECT pg_export_snapshot()").fetchone()[0]
        source = fingerprint(db)
        invoke(dsn, "pg_dump", "--snapshot", snapshot, "-Fc", "-n", "ledger", "-f", path)
    started = time.monotonic()
    with cluster() as recovery:
        invoke(
            recovery, "pg_restore", "--exit-on-error", "--single-transaction", "--no-owner", path
        )
        with psycopg.connect(recovery) as db:
            if fingerprint(db) != source:
                raise RuntimeError("Restored data differs")
            migrate(db)
    report = {
        "archive": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "restore_check_seconds": round(time.monotonic() - started, 2),
        "verified_tables": len(source),
        "rows": {k: v[0] for k, v in source.items()},
    }
    (OUT / "verified.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    with cluster() as dsn, psycopg.connect(dsn, autocommit=True) as db:
        migrate(db)
        source = account(db, "clearing", kind="clearing")
        customer = account(db, "C1")
        db.execute(
            "INSERT INTO ledger.customers(account_id,kyc) VALUES(%s,'VERIFIED')", (customer,)
        )
        for _ in range(3):
            post(db, uuid4(), source, customer, 40000)
        drill(dsn)
