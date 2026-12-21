"""One disposable subprocess per synthetic quota dispatch, inside the CI worker."""

import json
from pathlib import Path
from select import select
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4


class ProcessSandbox:
    """Run only the fixed built-in tool worker. No shell or caller-supplied executable."""

    def __init__(self):
        self.active = None
        self.journal = []

    @staticmethod
    def _stop(child):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=2)

    def run(self, ticket, batch, table, delay, charge, probe=None):
        if self.active is not None:
            raise RuntimeError("sandbox lease still held")
        nonce = uuid4().hex
        payload = json.dumps([nonce, batch, table, delay], allow_nan=False).encode()
        if len(payload) > 4096 or type(delay) is not bool:
            raise ValueError("invalid sandbox request")
        worker = Path(__file__).resolve().with_name("cpu_harness.py")
        path = child = None
        self.active = nonce
        try:
            with TemporaryDirectory() as folder:
                path = Path(folder)
                source = path / "input.json"
                source.write_bytes(payload)
                with source.open("rb") as stream, subprocess.Popen(
                    [sys.executable, "-I", "-S", "-B", str(worker)],
                    cwd=folder, env={"LC_ALL": "C"}, stdin=stream,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, close_fds=True,
                ) as child:
                    try:
                        if probe:
                            probe()
                        # Wait for the worker to flush its result before injecting
                        # an interruption during the post-execution hold.
                        if not select([child.stdout], [], [], 5)[0]:
                            raise TimeoutError("missing sandbox response")
                        try:
                            child.wait(timeout=0.1 if delay else 2)
                        except subprocess.TimeoutExpired:
                            if not delay:
                                raise
                            self._stop(child)
                        code = child.returncode
                        if code != (-signal.SIGTERM if delay else 0):
                            raise RuntimeError("unexpected sandbox exit")
                        raw = child.stdout.read(4097)
                    finally:
                        self._stop(child)
            if path.exists() or child.poll() is None or len(raw) > 4096:
                raise RuntimeError("sandbox reclamation failed")
            returned, trace = json.loads(raw)
            if returned != nonce:
                raise RuntimeError("unrelated sandbox receipt")
            self.journal.append([len(self.journal) + 1, ticket[0], ticket[1], charge,
                                 code, len(trace[3]), "reclaimed"])
            return tuple(trace)
        finally:
            if (path is None or not path.exists()) and (child is None or child.poll() is not None):
                self.active = None

    def report(self):
        if self.active is not None:
            raise RuntimeError("sandbox not drained")
        return dict(schema="cpu-process/v1", backend="local-process",
                    active=0, leases=self.journal.copy())
