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


def next_component(queue, pairs, events, remaining):
    """Use only the pairing, pending work, and terminal results observed so far."""
    completed = {e["group"] for e in events if e["success"] == GROUP_SIZE}
    pending = {g for g, _ in queue}
    candidates = set()
    for index, pair in enumerate(pairs):
        missing = set(pair) - completed
        if missing and missing <= pending and len(missing) <= remaining:
            if index == 0:
                return next(item for item in queue if item[0] in missing)
            candidates.update(missing)
    # Preserve arrival and immediate-retry order among feasible ordinary jobs.
    # If none can complete, an individual command can still earn tool credit.
    return next((item for item in queue if item[0] in candidates), queue[0])


def run_window(policy, window, shared, executor, invoke, clock, *, case=None):
    """Run until queue exhaustion or nine batches, including failed attempts."""
    allowed = POLICIES if case is None else SCHEDULES
    if case is not None and window == "dependency":
        allowed = ("retry_first", "dependency_first")
    if policy not in allowed:
        raise ValueError("unregistered schedule")
    producer, (version, checkpoint, rows, tokens) = shared
    protected = (PROTECTED,) if case is None else case["protected"]
    faults = FAULTS[window] if case is None else case["faults"]
    dataset = 0 if case is None else case["dataset"]
    groups = range(GROUPS)
    if policy == "protected_first":
        groups = sorted(groups, key=lambda n: n not in protected)
    queue = deque((n, 1) for n in groups)
    slot = ToolSlot(executor, clock)
    events = []
    while queue and len(events) < MAX_BATCHES:
        if policy == "dependency_first":
            group, attempt = next_component(queue, case["services"], events, MAX_BATCHES - len(events))
            queue.remove((group, attempt))
        else:
            group, attempt = queue.popleft()
        cut = slice(group * GROUP_SIZE, (group + 1) * GROUP_SIZE)
        batch = (version, checkpoint, rows[cut], tokens[cut])
        delayed = (group, attempt) in faults
        task = f"{policy}/{window}/{group}"
        request = (producer, batch)
        if dataset:
            task = f"holdout-{dataset}/{task}"
            request = (producer, batch, dataset)
        status, receipt = invoke(slot, task, request, delayed)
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
        rewards, _ = verify(batch, trace, rows[cut], dataset)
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
            immediate = policy in ("retry_first", "dependency_first") or (
                policy == "protected_first" and group in protected
            )
            enqueue = queue.appendleft if immediate else queue.append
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
        "protected": sum(e["success"] for e in events if e["group"] in protected),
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

# Evaluation-only tables have disjoint operands, with the same model vocabulary.
SCHEDULES = ("retry_first", "protected_first")
SEED = "priority-20261220-v1"


def scenario(dataset):
    def ranked(label, count):
        return sorted(range(count), key=lambda i: digest([SEED, dataset, label, i]))

    a, b = ranked("faults", GROUPS)[:2]
    return {
        "dataset": dataset,
        "protected": ranked("priority", GROUPS)[:2],
        "faults": [(a, 1), (b, 1), (a, 2)],
        "order": ranked("arrivals", GROUP_SIZE * GROUPS),
    }


def evaluate_priority(shared, executor, invoke, clock):
    """Freeze all eight cases before scheduling. The queue sees no future faults."""
    producer, (version, checkpoint, rows, tokens) = shared
    if len(rows) != GROUP_SIZE * GROUPS or len(tokens) != len(rows):
        raise ValueError("incomplete priority workload")
    if len({tuple(r) for r in rows}) != len(rows):
        raise ValueError("duplicate priority prompts")
    cases = [scenario(dataset) for dataset in range(1, 9)]
    manifest = {
        "schema": "cpu-priority/v1", "seed": SEED, "cases": cases,
        "producer": producer, "executor": executor, "version": version,
        "checkpoint": checkpoint, "harness": VERSION, "workload": digest(shared),
        "policies": SCHEDULES, "batch_size": GROUP_SIZE, "retry_limit": 1,
        "timeout_ms": 10000, "fault_timeout_ms": 10,
        "call_limit_per_window": MAX_BATCHES * GROUP_SIZE,
        "stop": "queue_empty_or_batch_limit",
        "guard": "each_protected_group_and_each_window_total",
    }
    frozen = digest(manifest)
    metrics = ("calls", "expired", "retried", "unattempted", "success", "unmet", "protected")
    totals = {name: dict.fromkeys(metrics, 0) for name in SCHEDULES}
    windows = []
    regressions = []
    for case in cases:
        dataset = case["dataset"]
        indices = case["order"]
        work = producer, (version, checkpoint, [rows[i] for i in indices],
                          [tokens[i] for i in indices])
        order = SCHEDULES if dataset % 2 else reversed(SCHEDULES)
        runs = {}
        for policy in order:
            runs[policy] = run_window(policy, "eval", work, executor, invoke, clock, case=case)
            if digest(shared) != manifest["workload"] or digest(manifest) != frozen:
                raise ValueError("priority workload changed")
            for key in metrics:
                totals[policy][key] += runs[policy][key]
        old, new = (runs[p] for p in SCHEDULES)
        if old["calls"] != new["calls"]:
            raise ValueError("unequal priority costs")

        def completed(run, group):
            return sum(e["success"] for e in run["events"] if e["group"] == group)

        if new["success"] < old["success"] or any(
            completed(new, g) < completed(old, g) for g in case["protected"]
        ):
            regressions.append(dataset)
        windows.append({
            name: [[e["group"], e["attempt"], e["success"], e["elapsed_ns"],
                    e["wait_expired"]] for e in run["events"]]
            for name, run in runs.items()
        })
    return {
        "manifest": manifest, "manifest_digest": frozen, "windows": windows,
        "totals": totals, "regressions": regressions,
        "recommendation": "reject" if regressions else "retest",
        "strategy_score": None, "auto_promote": False,
    }


SERVICE_SEED = "paired-services-20261221-v1"


def service_case(dataset):
    def rank(label, n):
        return sorted(range(n), key=lambda i: digest([SERVICE_SEED, dataset, label, i]))

    groups = rank("components", GROUPS)
    pairs = [groups[i:i + 2] for i in range(0, GROUPS, 2)]
    slow = rank("delays", GROUPS)[:2 + (dataset - 10) % 4]
    return dict(dataset=dataset, services=pairs, protected=pairs[0],
                faults=[(g, 1) for g in slow] + [(slow[0], 2)], order=rank("rows", 32))


def service_score(events, pairs):
    """A service requires both complete batches, without partial credit."""
    done = {e["group"] for e in events if e["success"] == GROUP_SIZE}
    return [int(set(pair) <= done) for pair in pairs]


def evaluate_services(shared, executor, invoke, clock, *, dependency=False):
    producer, (version, checkpoint, rows, tokens) = shared
    if len(rows) != 32 or len(tokens) != 32 or len({tuple(r) for r in rows}) != 32:
        raise ValueError("invalid service inputs")
    tables = range(13, 18) if dependency else range(10, 14)
    arms = ("retry_first", "dependency_first") if dependency else SCHEDULES
    label = "dependency" if dependency else "service"
    cases = [service_case(i) for i in tables]
    manifest = dict(schema=f"cpu-{label}/v1", seed=SERVICE_SEED, cases=cases,
                    workload=digest(shared), producer=producer, executor=executor,
                    version=version, checkpoint=checkpoint, harness=VERSION, policies=arms,
                    call_limit=36, retry_limit=1, timeout_ms=10000, fault_timeout_ms=10,
                    stop="queue_empty_or_batch_limit", guard="first_pair_and_total_per_window")
    frozen = digest(manifest)
    keys = ("calls", "expired", "retried", "unattempted", "success", "unmet")
    totals = {p: dict.fromkeys(keys + ("services", "protected_services", "incomplete"), 0)
              for p in arms}
    windows, losses = [], []
    for case in cases:
        table = case["dataset"]
        order = case["order"]
        work = producer, (version, checkpoint, [rows[i] for i in order], [tokens[i] for i in order])
        window, scores = {}, {}
        for policy in (arms if table % 2 == 0 else reversed(arms)):
            result = run_window(policy, label, work, executor, invoke, clock, case=case)
            if (digest(manifest) != frozen or digest(shared) != manifest["workload"]
                    or result["calls"] != manifest["call_limit"]):
                raise ValueError("changed service inputs or budget")
            scores[policy] = service_score(result["events"], case["services"])
            cost = totals[policy]
            for key in keys:
                cost[key] += result[key]
            cost["services"] += sum(scores[policy])
            cost["protected_services"] += scores[policy][0]
            cost["incomplete"] += len(case["services"]) - sum(scores[policy])
            window[policy] = [[e["group"], e["attempt"], e["success"], e["elapsed_ns"],
                               e["wait_expired"]] for e in result["events"]]
        old, new = (scores[p] for p in arms)
        if sum(new) < sum(old) or new[0] < old[0]:
            losses.append(table)
        windows.append(window)
    return dict(manifest=manifest, manifest_digest=frozen, windows=windows, totals=totals,
                regressions=losses, recommendation="reject" if losses else "retest",
                strategy_score=None, auto_promote=False)
