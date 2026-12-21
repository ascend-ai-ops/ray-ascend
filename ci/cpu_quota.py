"""Paired application quotas on a shared serial tool actor."""

from collections import deque

from cpu_harness import verify
from cpu_lease import ToolSlot
from cpu_portfolio import digest, next_component, service_case, service_score

ARMS = ("burst", "alternate")
TENANTS = ("red", "blue")
FIELDS = ("calls", "expired", "retried", "unattempted", "success", "services",
          "protected", "bypasses", "peer_ns")


def assignments(pairs):
    return [TENANTS[next(i for i, p in enumerate(pairs) if group in p) % 2]
            for group in range(8)]


def dispatch(case, policy, shared, executor, invoke, clock):
    producer, (version, checkpoint, rows, commands) = shared
    table = case["dataset"]
    peers = TENANTS if table % 2 == 0 else TENANTS[::-1]
    order = list(peers) * 4 if policy == "alternate" else [t for t in peers for _ in range(4)]
    owners = assignments(case["services"])
    pending = {t: deque((g, 1) for g in range(8) if owners[g] == t) for t in peers}
    histories = {t: [] for t in peers}
    metrics = {t: dict.fromkeys(FIELDS + ("peak_gap",), 0) for t in peers}
    gaps = dict.fromkeys(peers, 0)
    slot = ToolSlot(executor, clock)
    events = []
    for tenant in order:
        group_pairs = case["services"][TENANTS.index(tenant)::2]
        queue, history = pending[tenant], histories[tenant]
        group, attempt = next_component(queue, group_pairs, history, 4 - len(history))
        queue.remove((group, attempt))
        indices = case["order"][4 * group:4 * group + 4]
        batch = version, checkpoint, [rows[i] for i in indices], [commands[i] for i in indices]
        delayed = (group, attempt) in case["faults"]
        task = f"holdout-{table}/{policy}/{tenant}/{group}"
        status, (actor, trace, ticket) = invoke(slot, task, (producer, batch, table), delayed)
        record = slot.events[-1]
        if (actor != executor or slot.active or ticket[:2] != (task, attempt)
                or len(slot.events) != len(events) + 1 or record["calls"] != 4
                or record["task"] != task or record["attempt"] != attempt
                or record["status"] != status or status != ("expired" if delayed else "returned")):
            raise ValueError("quota lease mismatch")
        rewards, _ = verify(batch, trace, batch[2], table)
        success = 0 if delayed else sum(rewards)
        history.append(dict(group=group, success=success))
        cost = metrics[tenant]
        cost["calls"] += 4
        cost["retried"] += 4 * (attempt == 2)
        cost["expired"] += 4 * delayed
        cost["success"] += success
        if delayed and attempt == 1 and not cost["retried"] and all(a == 1 for _, a in queue):
            queue.appendleft((group, 2))
        gaps[tenant] = 0
        other = peers[1 - peers.index(tenant)]
        if len(histories[other]) < 4:
            gaps[other] += 1
            peer = metrics[other]
            peer["peak_gap"] = max(peer["peak_gap"], gaps[other])
            peer["bypasses"] += 1
            peer["peer_ns"] += record["elapsed_ns"]
        events.append([group, attempt, success, record["elapsed_ns"], record["wait_expired"]])
    for i, tenant in enumerate(TENANTS):
        result = service_score(histories[tenant], case["services"][i::2])
        metrics[tenant].update(services=sum(result), protected=result[0],
                               unattempted=4 * sum(a == 1 for _, a in pending[tenant]))
    return events, metrics


def compare_quota(shared, executor, invoke, clock, open_window, close_window):
    cases = [service_case(t) for t in range(18, 22)]
    plan = dict(schema="cpu-quota/v1", workload=digest(shared), executor=executor,
                arms=ARMS, cases=cases, dispatches=4, retry_per_tenant=1, group_size=4,
                guard="tenant_services_and_protected_no_loss_and_peak_gap_at_most_one")
    frozen = digest(plan)
    totals = {arm: {t: dict.fromkeys(FIELDS + ("peak_gap",), 0) for t in TENANTS} for arm in ARMS}
    windows, losses = [], []
    for case in cases:
        table = case["dataset"]
        runs, window = {}, {}
        for arm in (ARMS if table % 2 == 0 else reversed(ARMS)):
            v, h, rows, cmds = shared[1]
            hashes = []
            for g in range(8):
                ix = case["order"][4*g:4*g+4]
                hashes.append(digest((v, h, [rows[i] for i in ix], [cmds[i] for i in ix])))
            open_window(table, arm, assignments(case["services"]), hashes)
            try:
                events, costs = dispatch(case, arm, shared, executor, invoke, clock)
            finally:
                used, retries = close_window()
            if digest(plan) != frozen or digest(shared) != plan["workload"]:
                raise ValueError("quota inputs changed")
            for tenant in TENANTS:
                total, cost = totals[arm][tenant], costs[tenant]
                if used[tenant] != 4 or cost["calls"] != 16 or retries[tenant] * 4 != cost["retried"]:
                    raise ValueError("disputed actor charges")
                for key in FIELDS:
                    total[key] += cost[key]
                total["peak_gap"] = max(total["peak_gap"], cost["peak_gap"])
            window[arm] = dict(events=events, used=used, retries=retries)
            runs[arm] = costs
        for tenant in TENANTS:
            old, new = (runs[arm][tenant] for arm in ARMS)
            if new["peak_gap"] > 1 or any(new[k] < old[k] for k in ("services", "protected")):
                losses.append([table, tenant])
        windows.append(window)
    return dict(manifest=plan, manifest_digest=frozen, windows=windows, totals=totals,
                losses=losses, recommendation="reject" if losses else "retest",
                strategy_score=None, auto_promote=False)
