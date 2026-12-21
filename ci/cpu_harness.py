"""Allowlisted, deterministic tools for the synthetic CPU cluster workload."""

import time
from collections import Counter

VERSION = "table-harness/v1"
TOOLS = (sum, min, max, lambda values: max(values) - min(values))
NAMES = ("sum", "min", "max", "span")


def _valid(row, bounds):
    return (
        type(row) is list
        and len(row) == len(bounds)
        and all(type(x) is int and x in bound for x, bound in zip(row, bounds))
    )


def _check(prompt, command):
    if not _valid(prompt, (range(4), range(4, 8), range(8, 16), (16,))):
        raise ValueError("invalid prompt")
    if not _valid(command, (range(4), range(4))):
        raise ValueError("invalid command")


def table_version(dataset):
    if type(dataset) is not int or not (0 <= dataset <= 8 or 10 <= dataset <= 21):
        raise ValueError("unknown synthetic table")
    return VERSION if dataset == 0 else f"{VERSION}/holdout-{dataset}"


def execute(batch, dataset=0):
    harness = table_version(dataset)
    version, digest, rows, commands = batch
    if not 0 < len(rows) == len(commands) <= 384:
        raise ValueError("invalid batch size")
    events = []
    for slot, (row, command) in enumerate(zip(rows, commands)):
        _check(row, command)
        operation, column = command
        start = dataset * 1000 + 100 * (row[2] - 8) + 10 * column + 1
        result = TOOLS[operation]([start, start + 2, start + 6 + dataset])
        events.append([slot, operation, column, result])
    return harness, version, digest, events


def verify(batch, trace, expected_rows, dataset=0):
    """Recompute every tool result before deriving rewards from the trace."""
    version, digest, rows, commands = batch
    harness, revision, checkpoint, events = trace
    if harness != table_version(dataset) or revision != version or checkpoint != digest:
        raise ValueError("unrelated trajectory")
    if not (
        rows == expected_rows
        and 0 < len(rows) == len(commands) == len(events) <= 384
    ):
        raise ValueError("unexpected prompts or incomplete trajectory")
    rewards = []
    for i, (row, command, event) in enumerate(zip(rows, commands, events)):
        _check(row, command)
        op, column = command
        # Independent closed-form oracle for the three values in each column.
        base = dataset * 1000 + (row[2] - 8) * 100 + column * 10
        result = (3 * base + 11 + dataset, base + 1, base + 7 + dataset, 6 + dataset)[op]
        if (
            type(event) is not list
            or any(type(field) is not int for field in event)
            or event != [i, op, column, result]
        ):
            raise ValueError("tool result or command mismatch")
        rewards.append(int(op == row[0] and column + 4 == row[1]))
    counts = Counter(NAMES[command[0]] for command in commands)
    return rewards, dict(counts)


class ToolHarness:
    """One Ray actor with no model state or access to a generic command runner."""

    def __init__(self, producer):
        from cpu_sandbox import ProcessSandbox

        self.sandbox = ProcessSandbox()
        self.producer = producer
        self.window = None
        self.closed = set()
        self.monitor = None

    def start_monitor(self):
        from cpu_metrics import QuotaMetrics

        if self.monitor or self.closed or self.window:
            raise RuntimeError("monitor requires a fresh trial")
        self.monitor = QuotaMetrics(self.sandbox)

    def monitor_reference(self):
        if self.window is not None or self.monitor.errors:
            raise RuntimeError("no settled reference")
        return self.monitor.frames[-1][1:]

    def peer_listener(self, host):
        if host is not None:
            from ipaddress import IPv4Address
            from ray.util import get_node_ip_address

            addr = IPv4Address(host)
            if not addr.is_private or addr.is_loopback or host != get_node_ip_address():
                raise ValueError("expected the isolated Ray worker address")
        return self.monitor.listen(host)

    def stop_monitor(self):
        monitor, self.monitor = self.monitor, None
        return monitor.finish()

    def open_window(self, table, arm, assignments, hashes):
        if (self.window is not None or (table, arm) in self.closed
                or type(table) is not int or table not in range(18, 22)
                or arm not in ("burst", "alternate")
                or len(hashes) != 8 or sorted(assignments) != ["blue"] * 4 + ["red"] * 4):
            raise ValueError("invalid quota window")
        self.window = table, arm
        self.used = {"red": 0, "blue": 0}
        self.retries = {"red": 0, "blue": 0}
        self.permits = {f"holdout-{table}/{arm}/{tenant}/{group}": tenant
                        for group, tenant in enumerate(assignments)}
        self.hashes = dict(zip(self.permits, hashes))
        self.late = set()
        self.seen = set()

    def close_window(self):
        if self.window is None:
            raise ValueError("inactive window")
        if self.monitor:
            self.monitor.scrape()
        self.closed.add(self.window)
        self.window = None
        return self.used.copy(), self.retries.copy()

    def charge(self, table, ticket, batch):
        from cpu_portfolio import digest

        task, attempt, _ = ticket
        if (not self.window or self.window[0] != table or task not in self.permits
                or type(attempt) is not int or attempt not in (1, 2)):
            raise PermissionError("unassigned quota group")
        if digest(batch) != self.hashes[task]:
            raise PermissionError("unassigned quota inputs")
        tenant = self.permits[task]
        if self.used[tenant] >= 4:
            raise PermissionError("tenant quota exhausted")
        if attempt == 2:
            if task not in self.late or self.retries[tenant]:
                raise PermissionError("retry unavailable")
            self.retries[tenant] += 1
        elif task in self.seen:
            raise PermissionError("duplicate dispatch")
        self.used[tenant] += 1
        self.seen.add(task)
        return self.used[tenant]

    def sandbox_report(self):
        if self.window is not None:
            raise RuntimeError("cannot report during an active window")
        return self.sandbox.report()

    def identity(self):
        import ray

        ctx = ray.get_runtime_context()
        return ctx.get_actor_id(), ctx.get_node_id()

    def invoke(self, request, ticket, delay=False):
        if len(request) == 3:
            producer, batch, dataset = request
            if not ticket[0].startswith(f"holdout-{dataset}/") or not dataset:
                raise ValueError("table outside scheduling trial")
        else:
            producer, batch = request
            dataset = 0
        if producer != self.producer:
            raise ValueError("unexpected rollout actor")
        if self.window is not None or dataset in range(18, 22):
            if len(batch[2]) != 4:
                raise PermissionError("quota dispatch requires four commands")
            charge = self.charge(dataset, ticket, batch)
            probe = None
            if self.monitor:
                pair = (self.window[1], self.permits[ticket[0]])
                self.monitor.debit(pair, ticket[1])
                if sum(self.used.values()) == 1:
                    probe = self.monitor.scrape
            trace = self.sandbox.run(ticket, batch, dataset, delay, charge, probe)
            if self.monitor:
                self.monitor.reclaimed(pair, self.sandbox.journal[-1][4])
            verify(batch, trace, batch[2], dataset)
            if delay:
                self.late.add(ticket[0])
        else:
            trace = execute(batch, dataset)
            if delay:
                time.sleep(0.1)  # Simulate a late response after a completed tool call.
        return self.identity()[0], trace, ticket


def process_worker():
    """Read one bounded synthetic request from the parent process."""
    import json
    import resource
    import sys

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    nonce, batch, table, delay = json.loads(sys.stdin.buffer.read(4096))
    if type(table) is not int or table not in range(18, 22) or len(batch[2]) != 4:
        raise ValueError("outside quota sandbox")
    trace = execute(batch, table)
    print(json.dumps([nonce, trace], allow_nan=False), flush=True)
    if delay:
        time.sleep(30)


if __name__ == "__main__":
    process_worker()
