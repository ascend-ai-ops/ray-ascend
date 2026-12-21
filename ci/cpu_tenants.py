"""Two tenant-bound actors on a shared CPU node. Only synthetic, pure tools."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from cpu_harness import execute, verify
from cpu_lease import ToolSlot
from cpu_portfolio import digest
from cpu_recovery import controller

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


class Admission:
    """Driver-local tenant control. Actors receive no management handles."""

    def __init__(self, slot):
        self.slot = slot
        self.epoch = 0
        self.paused = False
        self.audit = []

    @property
    def state(self):
        if not self.paused:
            return "open"
        return "draining" if self.slot.active is not None else "paused"

    def record(self, result):
        self.audit.append([self.epoch, self.state, result, len(self.slot.events)])
        return result

    def command(self, epoch, action):
        if type(epoch) is not int or epoch < 1 or action not in ("pause", "resume"):
            raise ValueError("invalid control message")
        if epoch < self.epoch:
            return self.record("stale")
        if epoch == self.epoch:
            return self.record("duplicate" if self.paused == (action == "pause") else "conflict")
        if epoch != self.epoch + 1:
            return self.record("gap")
        if action == "resume" and self.state != "paused":
            return self.record("blocked")
        if action == "pause" and self.paused:
            return self.record("blocked")
        self.epoch = epoch
        self.paused = action == "pause"
        return self.record(action)

    def issue(self, task, timeout):
        if self.paused:
            self.record("refused")
            raise PermissionError("tenant intake paused")
        return self.slot.issue(task, timeout)


def verify_refusal(gate, task):
    before = gate.slot.active
    try:
        gate.issue(task, 10000)
    except PermissionError:
        if gate.slot.active != before:
            raise RuntimeError("refusal changed live lease")
    else:
        raise RuntimeError("paused tenant admitted work")


class ReceiptHolder:
    """One volatile receipt, in a separate actor process."""

    def __init__(self, reader):
        self.reader = reader
        self.binding = None
        self.result = None
        self.sealed = False

    def arm(self, reader, writer, executor, ticket):
        if reader != self.reader or self.binding is not None or reader == writer:
            return False
        self.binding = (writer, executor, ticket)
        return True

    def put(self, writer, receipt):
        if self.sealed or self.result is not None or self.binding is None:
            return False
        if (writer, receipt[0], receipt[1]) != self.binding:
            return False
        self.result = receipt
        return True

    def seal(self, reader, executor, ticket):
        if reader != self.reader or not self.binding or self.binding[1:] != (executor, ticket):
            return None
        self.sealed = True
        return self.result


class ScopedTools:
    """Receive only one tenant's approved work and one-use attempt keys."""

    def __init__(self, ledger, recovery_key):
        if not isinstance(recovery_key, str) or not recovery_key:
            raise ValueError("missing recovery authority")
        self.ledger = ledger
        self.pending = list(ledger)
        self.recovery_key = recovery_key
        self.fences = {}
        self.starts = {}
        self.results = {}

    @staticmethod
    def valid(ticket):
        return (type(ticket) is tuple and len(ticket) == 3 and type(ticket[0]) is str
                and type(ticket[1]) is int and type(ticket[2]) is str and bool(ticket[2]))

    def reconcile(self, ticket, recovery_key):
        """Serial actor mailbox orders this check against late deliveries."""
        unknown = ("unknown", None, None)
        if (recovery_key != self.recovery_key or not self.valid(ticket)
                or ticket[1] != 2):
            return unknown
        item = ticket[:2]
        if ticket in self.results:
            return "completed", self.results[ticket], self.starts[item]
        if item in self.starts or not self.pending or self.pending[0] != item:
            return unknown
        # Rotate authority before saying 'not executed'. Repeat queries for
        # the same ticket recover the same replacement, never another grant.
        if item not in self.fences:
            self.fences[item] = (ticket, uuid4().hex)
        owner, replacement = self.fences[item]
        if ticket != owner:
            return unknown
        return "fenced", replacement, 0

    def identity(self):
        import ray

        ctx = ray.get_runtime_context()
        return ctx.get_actor_id(), ctx.get_node_id()

    def save_then_exit(self, ticket, key, holder, writer):
        import ray

        receipt = self.invoke(ticket, key)
        if receipt is None or not ray.get(holder.put.remote(writer, receipt), timeout=5):
            raise RuntimeError("missing handoff acknowledgement")
        # Terminate this synthetic executor before the driver sees a reply.
        ray.actor.exit_actor()

    def invoke(self, ticket, key):
        if not self.valid(ticket):
            return None
        item = ticket[:2]
        if not self.pending or self.pending[0] != item:
            return None
        if item in self.fences:
            if self.fences[item] != (ticket, key):
                return None
        elif self.ledger[item][0] != key:
            return None
        self.pending.pop(0)
        self.starts[item] = self.starts.get(item, 0) + 1
        _, _, table, batch, delay = self.ledger[item]
        start = time.monotonic_ns()
        trace = execute(batch, table)
        time.sleep(delay / 1000)
        receipt = self.identity()[0], ticket, trace, start, time.monotonic_ns()
        if ticket[1] == 2:
            self.results[ticket] = receipt
        return receipt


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
    return dict(slot.events[-1], executor=actor, start=start, end=end, delay_ms=delay,
                success=sum(rewards) if status == "returned" else 0)


def authorize_retry(tenant, gate, receive_late, peer):
    """Keep the trusted driver alive while the retry authority restarts."""
    slot = gate.slot
    if gate.state != "draining" or gate.epoch != 1 or slot.active[1] != 1:
        raise RuntimeError("missing paused first attempt")
    task = slot.active[0]
    binding = digest([tenant, gate.epoch, slot.executor, slot.active])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "lease.db"
        code = controller(path, "park", binding)
        early = controller(path, "resume", binding)
        foreign = controller(path, "terminal", digest([tenant, gate.epoch, *peer[:2]]))
        if early != "blocked" or foreign != "foreign":
            raise RuntimeError("unverified recovery")

        receipt = receive_late()  # accept() verifies identity, ticket, trace and deadline
        if gate.state != "paused" or slot.events[-1]["status"] != "expired":
            raise RuntimeError("expected terminal expiration")
        closed = controller(path, "terminal", digest([tenant, gate.epoch, *receipt[:2]]))
        if closed != "closed":
            raise RuntimeError("unmatched terminal receipt")
        with ThreadPoolExecutor(max_workers=2) as pool:
            claims = sorted(pool.map(lambda _: controller(path, "resume", binding), range(2)))
        replay = controller(path, "terminal", binding)
        final = controller(path, "resume", binding)
        if claims != ["granted", "spent"] or replay != "duplicate" or final != "spent":
            raise RuntimeError("retry authority failed")
    return receipt, dict(task=task, exit_code=code, before=early, peer=foreign,
                         terminal=closed, claims=claims, replay=replay, final=final)


def recover_delivery(ray, actor, ticket, key, authority, foreign, drop_request):
    """Inject a lost request or result without minting another lease."""
    def lookup(token):
        return ray.get(actor.reconcile.remote(ticket, token), timeout=10)

    if not drop_request:
        ref = actor.invoke.remote(ticket, key)
        ready, _ = ray.wait([ref], timeout=10)
        if not ready:
            raise RuntimeError("retry not settled")
        # Deliberately discard the reference without reading the reply.
        del ref, ready
    denied = lookup(foreign)
    if denied != ("unknown", None, None):
        raise RuntimeError("foreign recovery access")
    state, value, before = lookup(authority)
    if state == "fenced":
        if not drop_request or before != 0 or not value or value == key:
            raise RuntimeError("unsafe retry fence")
        if lookup(authority) != (state, value, before):
            raise RuntimeError("replacement key changed on repeated query")
        stale = ray.get(actor.invoke.remote(ticket, key), timeout=10)
        if stale is not None:
            raise RuntimeError("delayed request crossed fence")
        receipt = ray.get(actor.invoke.remote(ticket, value), timeout=10)
    elif state == "completed":
        if drop_request or before != 1:
            raise RuntimeError("unexpected execution")
        receipt = value
        if ray.get(actor.invoke.remote(ticket, key), timeout=10) is not None:
            raise RuntimeError("duplicate execution")
    else:
        raise RuntimeError("unresolved retry delivery")
    status, cached, starts = lookup(authority)
    if status != "completed" or starts != 1 or receipt is None or digest(cached) != digest(receipt):
        raise RuntimeError("missing unique terminal result")
    audit = dict(task=ticket[0], attempt=ticket[1], fault="request" if drop_request else "reply",
                 foreign=denied[0], observed=state, starts=[before, starts], terminal=status,
                 old_key="denied")
    return receipt, audit


def handoff(ray, kind, node, actors, ledgers, authorities, gate):
    """Lose red's executor after group 1 and give only future groups to its successor."""
    original = actors["red"]
    slot = gate.slot
    ledger = ledgers["red"]
    previous = slot.executor
    reader, writer = uuid4().hex, uuid4().hex
    store = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(ReceiptHolder)
    holder = store.remote(reader)
    try:
        ticket = gate.issue("red/1", 10000)
        if not ray.get(holder.arm.remote(reader, writer, previous, ticket), timeout=10):
            raise RuntimeError("cannot arm receipt holder")
        key = ledger[ticket[:2]][0]
        try:
            ray.get(original.save_then_exit.remote(ticket, key, holder, writer), timeout=10)
        except ray.exceptions.RayActorError:
            pass
        else:
            raise RuntimeError("expected executor loss")
        if ray.get(holder.seal.remote(writer, previous, ticket), timeout=5) is not None:
            raise RuntimeError("writer obtained recovery rights")
        receipt = ray.get(holder.seal.remote(reader, previous, ticket), timeout=5)
        if receipt is None:
            raise RuntimeError("outcome unknown, keep lease blocked")
        if ray.get(holder.put.remote(writer, receipt), timeout=5):
            raise RuntimeError("retired writer accepted")
        event = accept(slot, ledger, receipt)
    finally:
        ray.kill(holder, no_restart=True)

    if slot.active is not None or event["status"] != "returned":
        raise RuntimeError("unresolved handoff")
    remaining = [("red/2", 1), ("red/3", 1)]
    fresh = {k: (uuid4().hex, *ledger[k][1:]) for k in remaining}
    old_key = ledger[remaining[0]][0]
    authorities["red"] = uuid4().hex
    successor = actors["red"] = kind.remote(fresh, authorities["red"])
    current, placement = ray.get(successor.identity.remote(), timeout=30)
    if current == previous or placement != node:
        raise RuntimeError("invalid successor")
    for probe, token in ((ticket, key), (("red/2", 1, "stale"), old_key)):
        if ray.get(successor.invoke.remote(probe, token), timeout=5) is not None:
            raise RuntimeError("stale execution accepted")
    ledger.update(fresh)
    slot.executor = current
    return event, dict(schema="cpu-handoff/v1", task=ticket[0], previous=previous,
                       current=current, node=placement, lost_reply=True,
                       sealed=True, writer_denied=True, denied_attempts=2)


def exercise(ray, actors, slots, ledgers, authorities, kind, node):
    transfer = None
    delivery = {}
    events = {t: [] for t in TENANTS}
    recovery = {}
    gates = {t: Admission(slots[t]) for t in TENANTS}

    def launch(tenant, group, timeout=10000):
        ticket = gates[tenant].issue(f"{tenant}/{group}", timeout)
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
        gate = gates[slow]
        requests = [(1, "pause"), (1, "pause"), (2, "resume")]
        if [gate.command(*msg) for msg in requests] != ["pause", "duplicate", "blocked"]:
            raise RuntimeError("unsafe drain transition")
        verify_refusal(gate, f"{slow}/{group + 1}")
        other = receive(fast, launch(fast, group))
        try:
            accept(slots[slow], ledgers[slow], other)
        except ValueError as error:
            if str(error) != "foreign receipt":
                raise
        else:
            raise ValueError("cross-tenant receipt accepted")
        receive(fast, launch(fast, group + 1))
        original, recovery[slow] = authorize_retry(slow, gate, lambda: receive(slow, late), other)
        start, end = original[-2:]
        if not all(start <= e["start"] < e["end"] <= end for e in events[fast][-2:]):
            raise ValueError("peer did not finish both groups during slow call")
        if gate.state != "paused":
            raise RuntimeError("pause lost after draining")
        verify_refusal(gate, f"{slow}/{group}")
        replay_key = ledgers[slow][original[1][:2]][0]
        if ray.get(actors[slow].invoke.remote(original[1], replay_key), timeout=10) is not None:
            raise ValueError("expired key reused")
        requests = [(2, "resume"), (2, "resume"), (1, "pause")]
        if [gate.command(*msg) for msg in requests] != ["resume", "duplicate", "stale"]:
            raise RuntimeError("unsafe resume transition")
        ticket = gate.issue(f"{slow}/{group}", 10000)
        key = ledgers[slow][ticket[:2]][0]
        receipt, delivery[slow] = recover_delivery(
            ray, actors[slow], ticket, key, authorities[slow], authorities[fast], wave == 0,
        )
        events[slow].append(accept(slots[slow], ledgers[slow], receipt))
        if wave == 0:
            event, transfer = handoff(ray, kind, node, actors, ledgers, authorities, gate)
            events[slow].append(event)
        else:
            receive(slow, launch(slow, group + 1))
    return events, {t: gates[t].audit for t in TENANTS}, recovery, delivery, transfer


def run(shared, node):
    import ray

    kind = ray.remote(num_cpus=0, resources={"harness": 0.5},
                      max_restarts=0, max_task_retries=0)(ScopedTools)
    actors = {}
    authorities = {t: uuid4().hex for t in TENANTS}
    ledgers = {t: grants(shared, t) for t in TENANTS}
    try:
        for t in TENANTS:
            actors[t] = kind.remote(ledgers[t], authorities[t])
        ids = {t: ray.get(a.identity.remote(), timeout=45) for t, a in actors.items()}
        if len({v[0] for v in ids.values()}) != 2 or any(v[1] != node for v in ids.values()):
            raise ValueError("unexpected tenant placement")
        slots = {t: ToolSlot(ids[t][0]) for t in TENANTS}
        events, audit, recovery, delivery, transfer = exercise(
            ray, actors, slots, ledgers, authorities, kind, node,
        )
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
        "handoff": transfer,
        "delivery": {"schema": "cpu-delivery/v1", "audit": delivery},
        "recovery": {"schema": "cpu-restart/v1", "audit": recovery},
        "admission": {"schema": "cpu-drain/v1", "audit": audit},
        "schema": "cpu-tenants/v1", "workload": digest(shared), "node": node,
        "actors": {t: ids[t][0] for t in TENANTS}, "events": events,
        "cross_key_denials": 2, "cross_receipt_denials": 2, "replay_denials": 2,
        "capacity_returned": True, "calls": sum(e["calls"] for es in events.values() for e in es),
    }
