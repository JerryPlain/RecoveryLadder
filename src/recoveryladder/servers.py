"""The policy and the correction as servers on this machine, for as long as a script needs them.

LIBERO needs Python 3.8 and the models 3.11, so the simulator's script starts them as separate programs and talks to them over openpi's
websocket protocol. If one of them dies, say out of GPU memory, the script ends too, because it would wait forever.
"""
import contextlib
import os
import socket
import subprocess
import threading
from pathlib import Path

from recoveryladder.runs import REPO


@contextlib.contextmanager
def serving(script, *arguments, log):
    """A client of scripts/<script>, which runs with the models' Python until the end of the block."""
    from openpi_client import websocket_client_policy
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as output:
        server = subprocess.Popen([os.environ["MODELS_PYTHON"], str(REPO / "scripts" / script), "--port", str(port),
                                   *map(str, arguments)], stdout=output, stderr=subprocess.STDOUT)
        finished = threading.Event()

        def watch():
            server.wait()
            if not finished.is_set():
                print(f"{script} ended with code {server.returncode}, see {log}", flush=True)
                os._exit(1)

        threading.Thread(target=watch, daemon=True).start()
        try:
            yield websocket_client_policy.WebsocketClientPolicy("0.0.0.0", port)              # waits until it answers
        finally:
            finished.set()
            server.terminate()
            server.wait(timeout=60)
