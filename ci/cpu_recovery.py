"""One synthetic retry authority per expired lease, independent of Ray imports."""

import os
from pathlib import Path
import sqlite3
import subprocess
import sys

CRASH = 73


def transition(path, action, binding):
    if action == "park":
        # A second registration must never overwrite a spent authorization.
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE lease (binding TEXT PRIMARY KEY, state TEXT NOT NULL)")
            db.execute("INSERT INTO lease VALUES (?, 'draining')", (binding,))
        return "parked"

    # A missing journal is an error, never a fresh grant.
    with sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT state FROM lease WHERE binding = ?", (binding,)).fetchone()
        if not row:
            return "foreign"
        state, = row
        if action == "terminal":
            if state in ("paused", "spent"):
                return "duplicate"
            if state != "draining":
                raise ValueError("invalid drain state")
            db.execute("UPDATE lease SET state = 'paused' WHERE binding = ?", (binding,))
            return "closed"
        if action == "resume":
            if state == "draining":
                return "blocked"
            if state == "spent":
                return "spent"
            if state != "paused":
                raise ValueError("invalid resume state")
            db.execute("UPDATE lease SET state = 'spent' WHERE binding = ?", (binding,))
            return "granted"
        raise ValueError("unknown recovery operation")


def controller(path, action, binding):
    """Run each decision in a fresh interpreter. Only 'park' injects a crash."""
    result = subprocess.run(
        [sys.executable, "-I", str(Path(__file__).resolve()), str(path), action],
        input=binding, text=True, capture_output=True, timeout=10,
    )
    if action == "park":
        if result.returncode != CRASH:
            raise RuntimeError("expected interruption after durable pause")
        return result.returncode
    result.check_returncode()
    return result.stdout.strip()


if __name__ == "__main__":
    journal, operation = sys.argv[1:]
    outcome = transition(Path(journal), operation, sys.stdin.read())
    if outcome == "parked":
        os._exit(CRASH)
    print(outcome)
