"""Paired scheduling experiment with a fixed, independent tool-call budget."""

import hashlib
import json
from collections import deque

from cpu_harness import VERSION, verify
from cpu_lease import ToolSlot

POLICIES = ("retry_first", "fresh_first")
GROUP_SIZE = 4
GROUPS = 8
MAX_BATCHES = 9
PROTECTED = 1
# (batch index, attempt number). Hold these schedules fixed for both arms.
FAULTS = {
    "steady": (),
    "transient": ((0, 1), (1, 1)),
    "persistent": ((0, 1), (1, 1), (1, 2)),
}


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def run_window(policy, window, shared, executor, invoke, clock):
    """Run until queue exhaustion or nine batches, including failed attempts."""
    if policy not in POLICIES:
        raise ValueError("unregistered schedule")
    producer, (version, checkpoint, rows, tokens) = shared
    queue = deque((n, 1) for n in range(GROUPS))
    slot = ToolSlot(executor, clock)
    events = []
    while queue and len(events) < MAX_BATCHES:
        group, attempt = queue.popleft()
        cut = slice(group * GROUP_SIZE, (group + 1) * GROUP_SIZE)
        batch = (version, checkpoint, rows[cut], tokens[cut])
        delayed = (group, attempt) in FAULTS[window]
        task = f"{policy}/{window}/{group}"
        status, receipt = invoke(slot, task, (producer, batch), delayed)
        actor, trace, ticket = receipt
        if actor != executor or ticket[:2] != (task, attempt) or slot.active:
            raise ValueError("unconfirmed executor or attempt")
        if len(slot.events) != len(events) + 1:
            raise ValueError("missing or duplicate terminal receipt")
        record = slot.events[-1]
        if (
            record["task"] != task
            or record["attempt"] != attempt
            or record["calls"] != GROUP_SIZE
            or record["status"] != status
            or status != ("expired" if delayed else "returned")
        ):
            raise ValueError("unexpected execution or timeout")
        rewards, _ = verify(batch, trace, rows[cut])
        success = sum(rewards) if status == "returned" else 0
        events.append(
            dict(
                group=group,
                attempt=attempt,
                status=status,
                success=success,
                elapsed_ns=record["elapsed_ns"],
                timeout_ns=record["timeout_ns"],
                wait_expired=record["wait_expired"],
            )
        )
        if status == "expired" and attempt == 1:
            enqueue = queue.appendleft if policy == "retry_first" else queue.append
            enqueue((group, 2))
    completed = sum(e["success"] for e in events)
    return {
        "events": events,
        "calls": len(events) * GROUP_SIZE,
        "expired": sum(e["status"] == "expired" for e in events) * GROUP_SIZE,
        "retried": sum(e["attempt"] == 2 for e in events) * GROUP_SIZE,
        "unattempted": sum(a == 1 for _, a in queue) * GROUP_SIZE,
        "success": completed,
        "unmet": GROUP_SIZE * GROUPS - completed,
        "protected": sum(e["success"] for e in events if e["group"] == PROTECTED),
    }


def compare(shared, executor, invoke, clock):
    """Use one immutable policy output for paired, read-only scheduling trials."""
    producer, (version, checkpoint, rows, tokens) = shared
    if len(rows) != GROUP_SIZE * GROUPS or len(tokens) != len(rows):
        raise ValueError("incomplete workload")
    if len({tuple(r) for r in rows}) != len(rows):
        raise ValueError("duplicate prompts")
    manifest = {
        "schema": "cpu-portfolio/v1",
        "producer": producer,
        "executor": executor,
        "version": version,
        "checkpoint": checkpoint,
        "harness": VERSION,
        "workload": digest(shared),
        "batch_size": GROUP_SIZE,
        "call_limit_per_window": MAX_BATCHES * GROUP_SIZE,
        "protected_group": PROTECTED,
        "timeout_ms": 10000,
        "fault_timeout_ms": 10,
        "stop": "queue_empty_or_batch_limit",
        "guard": "no_protected_regression_per_window",
        "faults": FAULTS,
        "policies": POLICIES,
    }
    frozen = digest(manifest)
    arms = {policy: {} for policy in POLICIES}
    for i, window in enumerate(FAULTS):
        order = reversed(POLICIES) if i % 2 else POLICIES
        for policy in order:
            arms[policy][window] = run_window(
                policy, window, shared, executor, invoke, clock
            )
            if digest(shared) != manifest["workload"] or digest(manifest) != frozen:
                raise ValueError("changed input or comparison rules")
    totals = {}
    for policy, runs in arms.items():
        totals[policy] = {
            key: sum(run[key] for run in runs.values())
            for key in ("calls", "expired", "retried", "success", "unmet", "protected")
        }
    old, candidate = (totals[name] for name in POLICIES)
    if any(
        arms["retry_first"][w]["calls"] != arms["fresh_first"][w]["calls"]
        for w in FAULTS
    ):
        raise ValueError("unequal tool cost")
    regression = any(
        arms["fresh_first"][w]["protected"] < arms["retry_first"][w]["protected"]
        for w in FAULTS
    )
    delta = candidate["success"] - old["success"]
    return {
        "manifest": manifest,
        "manifest_digest": frozen,
        "windows": arms,
        "totals": totals,
        "success_delta": delta,
        "protected_regression": regression,
        "recommendation": "reject" if regression or delta < 0 else "retest",
        "strategy_score": None,
        "auto_promote": False,
    }
