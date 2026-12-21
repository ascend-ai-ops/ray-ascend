"""Two tenant-bound actors on a shared CPU node. Only synthetic, pure tools."""

import time
from uuid import uuid4

from cpu_harness import execute, verify
from cpu_lease import ToolSlot
from cpu_portfolio import digest

TENANTS = ("red", "blue")
TABLES = {"red": 1, "blue": 2}
SLOW_MS = 750
FAST_MS = 40


def grants(shared, tenant):
    producer, (version, checkpoint, rows, tokens) = shared
    if tenant not in TENANTS or len(rows) != 32 or len(tokens) != 32:
        raise ValueError("invalid tenant workload")
    result = {}
    for group in range(4):
        offset = 16 * TENANTS.index(tenant) + group * 4
        part = slice(offset, offset + 4)
        batch = version, checkpoint, rows[part], tokens[part]
        task = f"{tenant}/{group}"
        slow = group == 2 * TENANTS.index(tenant)
        for attempt in range(1, 3 if slow else 2):
            delay = SLOW_MS if slow and attempt == 1 else FAST_MS
            result[task, attempt] = (uuid4().hex, producer, TABLES[tenant], batch, delay)
    return result


class ScopedTools:
    """Receive only one tenant's approved work and one-use attempt keys."""

    def __init__(self, ledger):
        self.ledger = ledger
        self.pending = list(ledger)

    def identity(self):
        import ray

        ctx = ray.get_runtime_context()
        return ctx.get_actor_id(), ctx.get_node_id()

    def invoke(self, ticket, key):
        if (type(ticket) is not tuple or len(ticket) != 3
                or type(ticket[1]) is not int or not isinstance(ticket[2], str)
                or not ticket[2]):
            return None
        item = ticket[:2]
        if not self.pending or self.pending[0] != item or self.ledger[item][0] != key:
            return None
        self.pending.pop(0)
        _, _, table, batch, delay = self.ledger[item]
        start = time.monotonic_ns()
        trace = execute(batch, table)
        time.sleep(delay / 1000)
        return self.identity()[0], ticket, trace, start, time.monotonic_ns()


def accept(slot, ledger, receipt):
    actor, ticket, trace, start, end = receipt
    if ticket != slot.active or actor != slot.executor:
        raise ValueError("foreign receipt")
    _, _, table, batch, delay = ledger[ticket[:2]]
    rewards, _ = verify(batch, trace, batch[2], table)
    if end - start < delay * 1_000_000:
        raise ValueError("missing duration")
    status = slot.finish(ticket, actor, len(rewards))
    if status != ("expired" if delay == SLOW_MS else "returned"):
        raise ValueError("unexpected tenant timeout")
    return dict(slot.events[-1], start=start, end=end, delay_ms=delay,
                success=sum(rewards) if status == "returned" else 0)


def exercise(ray, actors, slots, ledgers):
    events = {t: [] for t in TENANTS}

    def launch(tenant, group, timeout=10000):
        ticket = slots[tenant].issue(f"{tenant}/{group}", timeout)
        key = ledgers[tenant][ticket[:2]][0]
        return actors[tenant].invoke.remote(ticket, key)

    def receive(tenant, ref):
        receipt = ray.get(ref, timeout=15)
        event = accept(slots[tenant], ledgers[tenant], receipt)
        events[tenant].append(event)
        return receipt

    for wave, slow in enumerate(TENANTS):
        fast = TENANTS[1 - wave]
        group = 2 * wave
        # Use the right task name with the other tenant's key.
        probe = (f"{slow}/{group}", 1, "denied")
        foreign = ledgers[fast][f"{fast}/{group}", 1][0]
        if ray.get(actors[slow].invoke.remote(probe, foreign), timeout=10) is not None:
            raise ValueError("cross-tenant key accepted")
        late = launch(slow, group, 10)
        # Let the expired call run without blocking the peer until it drains.
        ready, _ = ray.wait([late], timeout=0.1)
        if ready or slots[slow].remaining() != 0:
            raise ValueError("expected an outstanding expired lease")
        other = receive(fast, launch(fast, group))
        try:
            accept(slots[slow], ledgers[slow], other)
        except ValueError as error:
            if str(error) != "foreign receipt":
                raise
        else:
            raise ValueError("cross-tenant receipt accepted")
        receive(fast, launch(fast, group + 1))
        original = receive(slow, late)
        start, end = original[-2:]
        if not all(start <= e["start"] < e["end"] <= end for e in events[fast][-2:]):
            raise ValueError("peer did not finish both groups during slow call")
        replay_key = ledgers[slow][original[1][:2]][0]
        if ray.get(actors[slow].invoke.remote(original[1], replay_key), timeout=10) is not None:
            raise ValueError("expired key reused")
        receive(slow, launch(slow, group))
        receive(slow, launch(slow, group + 1))
    return events


def run(shared, node):
    import ray

    kind = ray.remote(num_cpus=0, resources={"harness": 0.5},
                      max_restarts=0, max_task_retries=0)(ScopedTools)
    actors = {}
    ledgers = {t: grants(shared, t) for t in TENANTS}
    try:
        for t in TENANTS:
            actors[t] = kind.remote(ledgers[t])
        ids = {t: ray.get(a.identity.remote(), timeout=45) for t, a in actors.items()}
        if len({v[0] for v in ids.values()}) != 2 or any(v[1] != node for v in ids.values()):
            raise ValueError("unexpected tenant placement")
        slots = {t: ToolSlot(ids[t][0]) for t in TENANTS}
        events = exercise(ray, actors, slots, ledgers)
        if any(slot.active is not None for slot in slots.values()):
            raise RuntimeError("unresolved tenant lease")
    finally:
        for actor in actors.values():
            ray.kill(actor, no_restart=True)
    deadline = time.monotonic() + 20
    while ray.available_resources().get("harness", 0) < 1:
        if time.monotonic() >= deadline:
            raise RuntimeError("tenant capacity still reserved")
        time.sleep(0.2)
    return {
        "schema": "cpu-tenants/v1", "workload": digest(shared), "node": node,
        "actors": {t: ids[t][0] for t in TENANTS}, "events": events,
        "cross_key_denials": 2, "cross_receipt_denials": 2, "replay_denials": 2,
        "capacity_returned": True, "calls": sum(e["calls"] for es in events.values() for e in es),
    }
