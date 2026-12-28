"""Single-node, disposable KRaft broker for synthetic local events."""

import base64
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from jdk4py import JAVA

ROOT = Path(__file__).resolve().parents[1]
KAFKA = ROOT / "artifacts/kafka-runtime/kafka_2.13-4.3.2"


@contextmanager
def broker():
    with TemporaryDirectory(prefix="fraud-kafka-") as tmp:
        folder = Path(tmp)
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1", 0))
            b.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{a.getsockname()[1]}"
            controller = f"127.0.0.1:{b.getsockname()[1]}"
        config = folder / "broker.properties"
        config.write_text(
            f"""process.roles=broker,controller
node.id=1
controller.quorum.bootstrap.servers={controller}
listeners=PLAINTEXT://{address},CONTROLLER://{controller}
advertised.listeners=PLAINTEXT://{address}
controller.listener.names=CONTROLLER
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
log.dirs={folder.as_posix()}/data
offsets.topic.replication.factor=1
offsets.topic.num.partitions=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
transaction.state.log.num.partitions=1
group.initial.rebalance.delay.ms=0
auto.create.topics.enable=false
log.cleaner.dedupe.buffer.size=16777216
""",
            encoding="utf8",
        )
        java = [str(JAVA), "-Xms96m", "-Xmx384m", "-cp", str(KAFKA / "libs" / "*")]
        options = {"cwd": folder, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        cluster = base64.urlsafe_b64encode(uuid4().bytes).decode().rstrip("=")
        fmt = subprocess.run(
            args=[
                *java,
                "kafka.tools.StorageTool",
                "format",
                "--standalone",
                "-t",
                cluster,
                "-c",
                str(config),
            ],
            capture_output=True,
            check=False,
            timeout=90,
            **options,
        )
        if fmt.returncode:
            raise RuntimeError((fmt.stdout + fmt.stderr).decode(errors="replace")[-1800:])
        log = folder / "runtime.log"
        with log.open("wb") as output:
            proc = subprocess.Popen(
                [*java, "kafka.Kafka", str(config)],
                stdout=output,
                stderr=subprocess.STDOUT,
                **options,
            )
            try:
                for _ in range(240):
                    if proc.poll() is not None:
                        break
                    with socket.socket() as probe:
                        if probe.connect_ex(("127.0.0.1", int(address.split(":")[1]))) == 0:
                            yield address
                            return
                    time.sleep(0.25)
                raise RuntimeError(log.read_text(errors="replace")[-1800:])
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=30)


if __name__ == "__main__":
    with broker() as host:
        print("Broker ready", host)
