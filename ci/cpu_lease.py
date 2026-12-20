"""Single-driver lease ledger for the serial, read-only CPU tools."""

import time
from uuid import uuid4


class ToolSlot:
    """Hold capacity until the matching terminal receipt, even after timeout."""

    def __init__(self, executor, clock=time.monotonic_ns):
        self.executor = executor
        self.clock = clock
        self.active = None
        self.events = []
        self._attempts = {}

    def issue(self, task, timeout_ms):
        if self.active is not None:
            raise RuntimeError("previous execution unresolved")
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("invalid deadline")
        if not isinstance(task, str) or not task:
            raise ValueError("missing task")
        attempts = self._attempts.get(task, [])
        if attempts and attempts != ["expired"]:
            raise RuntimeError("task completed or retry budget exhausted")
        ticket = (task, len(attempts) + 1, uuid4().hex)
        self.active = ticket
        self._start = self.clock()
        self._timeout = timeout_ms * 1_000_000
        return ticket

    def remaining(self):
        if self.active is None:
            raise RuntimeError("no lease")
        elapsed = self.clock() - self._start
        if elapsed < 0:
            raise RuntimeError("clock moved backwards")
        return max(0, self._timeout - elapsed) / 1_000_000_000

    def finish(self, ticket, executor, calls, *, wait_expired=False):
        if self.active is None or ticket != self.active or executor != self.executor:
            raise ValueError("unrelated receipt")
        if type(calls) is not int or not 0 < calls <= 384:
            raise ValueError("invalid call count")
        elapsed = self.clock() - self._start
        if elapsed < 0:
            raise RuntimeError('clock moved backwards')
        timely = elapsed < self._timeout and not wait_expired
        status = "returned" if timely else "expired"
        task, attempt, _ = ticket
        self.events.append(
            dict(
                task=task,
                attempt=attempt,
                status=status,
                calls=calls,
                elapsed_ns=elapsed,
                timeout_ns=self._timeout,
                wait_expired=wait_expired,
            )
        )
        self._attempts.setdefault(task, []).append(status)
        self.active = None
        return status
