"""Execute a Jupyter notebook via jupyter_client and save real outputs in place."""

import os
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbformat.v4 import new_output


def execute_notebook(path: Path, timeout: int = 300) -> None:
    print(f"Executing {path.name}...", flush=True)
    nb = nbformat.read(path, as_version=4)
    env = os.environ.copy()
    env["IPYTHONDIR"] = tempfile.mkdtemp(prefix="ipynb-exec-")
    env["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    km = KernelManager(
        kernel_cmd=[
            sys.executable,
            "-m",
            "ipykernel_launcher",
            "--HistoryManager.enabled=False",
            "-f",
            "{connection_file}",
        ]
    )
    km.start_kernel(cwd=str(path.parent), env=env)
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=60)
    exec_count = 0
    try:
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            source = "".join(cell.source)
            if not source.strip():
                continue
            exec_count += 1
            cell.outputs = []
            cell.execution_count = exec_count
            msg_id = kc.execute(source, store_history=True)
            while True:
                msg = kc.get_iopub_msg(timeout=timeout)
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                msg_type = msg["header"]["msg_type"]
                content = msg["content"]
                if msg_type == "status" and content["execution_state"] == "idle":
                    break
                if msg_type == "stream":
                    cell.outputs.append(
                        new_output("stream", name=content["name"], text=content["text"])
                    )
                elif msg_type == "display_data":
                    cell.outputs.append(
                        new_output(
                            "display_data",
                            data=content["data"],
                            metadata=content.get("metadata", {}),
                        )
                    )
                elif msg_type == "execute_result":
                    cell.outputs.append(
                        new_output(
                            "execute_result",
                            data=content["data"],
                            metadata=content.get("metadata", {}),
                            execution_count=content["execution_count"],
                        )
                    )
                elif msg_type == "error":
                    cell.outputs.append(
                        new_output(
                            "error",
                            ename=content["ename"],
                            evalue=content["evalue"],
                            traceback=content["traceback"],
                        )
                    )
                    raise RuntimeError(
                        f"Cell {exec_count} in {path.name} failed: "
                        f"{content['ename']}: {content['evalue']}"
                    )
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)

    nbformat.validate(nb)
    nbformat.write(nb, path)
    print(f"Saved executed notebook: {path.name} ({exec_count} code cells)", flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        execute_notebook(Path(arg).resolve())
