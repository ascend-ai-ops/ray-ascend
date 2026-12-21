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
    if type(dataset) is not int or not (0 <= dataset <= 8 or 10 <= dataset <= 13):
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
        self.producer = producer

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
        trace = execute(batch, dataset)
        if delay:
            time.sleep(0.1)  # Simulate a late response after a completed tool call.
        return self.identity()[0], trace, ticket
