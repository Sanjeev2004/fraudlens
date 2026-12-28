"""Start a disposable, loopback-only PostgreSQL cluster for integration tests."""

import os
import secrets
import socket
import subprocess
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import psycopg


@contextmanager
def cluster():
    bin_dir = Path(find_spec("pgserver").origin).parent / "pginstall" / "bin"
    with TemporaryDirectory(prefix="fraudlens-pg-") as folder:
        root = Path(folder)
        pgdata = root / "cluster"
        password = secrets.token_hex(24)
        secret = root / "pw"
        secret.write_text(password + "\n", encoding="ascii")

        def invoke(program, *args):
            exe = bin_dir / (program + (".exe" if os.name == "nt" else ""))
            result = subprocess.run(
                [str(exe), "-D", str(pgdata), *args],
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                log = root / "pg.log"
                raise RuntimeError(
                    log.read_text(errors="replace") if log.exists() else program + " failed"
                )

        invoke(
            "initdb",
            "--username=ledger_test",
            "--auth=scram-sha-256",
            "--pwfile=" + str(secret),
            "--encoding=UTF8",
            "--locale=C",
        )
        secret.unlink()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        invoke("pg_ctl", "-l", str(root / "pg.log"), "-o", f"-h 127.0.0.1 -p {port}", "-w", "start")
        try:
            yield psycopg.conninfo.make_conninfo(
                host="127.0.0.1",
                port=port,
                user="ledger_test",
                dbname="postgres",
                password=password,
                connect_timeout=5,
            )
        finally:
            invoke("pg_ctl", "-m", "fast", "-w", "stop")


if __name__ == "__main__":
    with cluster() as dsn, psycopg.connect(dsn) as conn:
        print(conn.execute("SHOW server_version").fetchone())
