"""Disposable Redis for local tests only."""

import secrets
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from redis import Redis
from redis.exceptions import ConnectionError as RedisConnectionError


@contextmanager
def server():
    folder = Path(__file__).resolve().parents[1] / "artifacts/redis-runtime"
    exe = next(
        folder.glob("Redis-8.12.2-Windows-x64-msys2/redis-server.exe"), None
    ) or shutil.which("redis-server")
    if not exe:
        raise FileNotFoundError("Install redis-server or provide the local portable runtime")
    with TemporaryDirectory() as tmp:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        password = secrets.token_hex(24)
        conf = Path(tmp) / "test.conf"
        conf.write_text(
            f'bind 127.0.0.1\nport {port}\nrequirepass {password}\nsave ""\nappendonly no\nmaxmemory 1100mb\nmaxmemory-policy noeviction\n',
            encoding="ascii",
        )
        with open(Path(tmp) / "server.log", "w") as output:
            proc = subprocess.Popen(
                [str(exe), conf.name],
                cwd=tmp,
                stdout=output,
                stderr=output,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            client = Redis(host="127.0.0.1", port=port, password=password, socket_timeout=10)
            try:
                for _ in range(60):
                    if proc.poll() is not None:
                        raise RuntimeError("Redis exited at startup")
                    try:
                        if client.ping():
                            break
                    except RedisConnectionError:
                        time.sleep(0.1)
                else:
                    raise TimeoutError("Redis startup")
                yield client
            finally:
                if proc.poll() is None:
                    try:
                        client.shutdown(nosave=True)
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                        proc.wait(timeout=10)
                client.close()
