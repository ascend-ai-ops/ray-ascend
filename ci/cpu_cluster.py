"""Two-node CPU policy training, inference and on-policy RL smoke test."""

import hashlib
import json
import os
import time
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import ray
import torch
from torch import nn

import cpu_batching
import cpu_load
import cpu_runtime
from cpu_control import DirectControl, UpdateReceipt, WeightChannel, freeze_training, restore_training
from cpu_harness import VERSION, ToolHarness, verify
from cpu_lease import ToolSlot
from cpu_portfolio import compare, evaluate_priority, evaluate_services
from cpu_peer import monitored_windows
from cpu_quota import compare_quota
from cpu_sequence import COPIES, LOGP_TOLERANCE, STEPS, SequencePolicy, prompts
from cpu_shadow import review
from cpu_tenants import ReceiptHolder, run as run_tenants
from cpu_trajectory import SCHEMA, pack, receipt_digest
from ray_ascend.actor_survey import ActorSurvey
from ray_ascend.capabilities import snapshot
from ray_ascend.workload_fit import Contract, advise, allocation_for, scope
from ray_ascend.site_plan import (
    Goal,
    Grant,
    plan,
    ray_inventory,
    scheduler_inventory,
)


def digest(model):
    weights = model.weight.detach().contiguous().numpy().tobytes()
    return hashlib.sha256(weights).hexdigest()


def examples(seed, count):
    return torch.randn(count, 2, generator=torch.Generator().manual_seed(seed))


def reward_rule(context):
    return (context.sum(dim=1) > 0).long()


class Policy:
    def __init__(self):
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.model = nn.Linear(2, 2, bias=False)
        nn.init.zeros_(self.model.weight)
        self.version = 0
        self.sequence = SequencePolicy()

    def identity(self):
        return ray.get_runtime_context().get_actor_id()

    def info(self, role, request):
        return {
            "actor": self.identity(),
            "request": request,
            "role": role,
            "node": ray.get_runtime_context().get_node_id(),
            "container": os.environ["HOSTNAME"],
            "probe": snapshot(),
        }


@ray.remote(num_cpus=1, resources={"learner": 1}, max_restarts=0)
class Learner(Policy):
    def sequence_train(self):
        self.updates = UpdateReceipt()
        self.control = DirectControl(self.sequence)
        return self.control.train(self.sequence)

    def compare_direct(self, request, response, behavior, observed):
        authority = self.rollout_id, self.harness_id, self.ticket, self.receipt_hash
        self.control.step(self.sequence, request, response, behavior, authority, observed)
        return self.identity()

    def commit_then_exit(self, packet, request, response, behavior, holder, writer):
        result = self.sequence_update(packet)
        if not isinstance(result, tuple) or result[0] != "updated":
            raise RuntimeError("update was not applied")
        owner = self.compare_direct(request, response, behavior, result[:4])
        blob = freeze_training(self.sequence, self.control, self.updates)
        record = (owner, self.ticket, blob, hashlib.sha256(blob).hexdigest(),
                  result, self.updates.state)
        if not ray.get(holder.put.remote(writer, record), timeout=10):
            raise RuntimeError("checkpoint was not deposited")
        # No training acknowledgement or model publication reaches the driver.
        ray.actor.exit_actor()

    def publication(self):
        return self.identity(), self.sequence.checkpoint()

    def resume(self, blob, checksum, authority, expected):
        if self.sequence.version or hasattr(self, "control"):
            raise ValueError("resume requires a fresh learner")
        self.sequence, self.control, self.updates = restore_training(
            blob, checksum, authority, expected,
        )
        self.rollout_id, self.harness_id, self.ticket, self.receipt_hash = authority
        return self.identity(), ray.get_runtime_context().get_node_id()

    def control_report(self):
        return self.control.report(self.sequence)

    def sequence_checkpoint(self):
        return self.sequence.checkpoint()

    def bind_harness(self, harness_id):
        self.harness_id = harness_id

    def bind_ticket(self, ticket, receipt_hash):
        self.ticket = ticket
        self.receipt_hash = receipt_hash

    def sequence_update(self, packet):
        authority = self.rollout_id, self.harness_id, self.ticket, self.receipt_hash
        return self.updates.apply(self.sequence, packet, authority)

    def update_receipt(self, packet_hash, ticket, receipt_hash):
        if (ticket, receipt_hash) != (self.ticket, self.receipt_hash):
            return None
        authority = self.rollout_id, self.harness_id, ticket, receipt_hash
        return self.updates.lookup(self.sequence, authority, packet_hash)

    def supervised(self):
        # Warm start on a proxy for the eventual reward, using only feature 1.
        x = examples(11, 512)
        labels = (x[:, 0] > 0).long()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.4)
        losses = []
        for _ in range(12):
            loss = nn.functional.cross_entropy(self.model(x), labels)
            losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.version += 1
        return losses[0], losses[-1]

    def checkpoint(self):
        return self.version, self.model.weight.detach().tolist(), digest(self.model)

    def enroll(self, actor_id):
        self.rollout_id = actor_id

    def update(self, batch):
        producer, version, fingerprint, rows, actions, rewards = batch
        if producer != self.rollout_id:
            return "retired"
        if version != self.version or fingerprint != digest(self.model):
            return "stale"
        x = torch.tensor(rows)
        action = torch.tensor(actions)
        reward = torch.tensor(rewards, dtype=torch.float32)
        assert torch.equal(reward, (action == reward_rule(x)).float())
        distribution = torch.distributions.Categorical(logits=self.model(x))
        loss = -(distribution.log_prob(action) * (reward - 0.5)).mean()
        assert torch.isfinite(loss)
        self.model.zero_grad()
        loss.backward()
        with torch.no_grad():
            self.model.weight.add_(self.model.weight.grad, alpha=-0.8)
        self.version += 1
        return "updated"


@ray.remote(num_cpus=1, resources={"rollout": 1}, max_restarts=0)
class Rollout(Policy):
    def rotate(self, old, new, version, weights):
        if not hasattr(self, "channel"):
            self.channel = WeightChannel(self.sequence)
        return self.channel.rotate(old, new, version, weights)

    def sequence_load(self, publication):
        return self.channel.install(*publication)

    @ray.method(num_returns=2)
    def sequence_sample(self):
        batch, behavior = self.sequence.sample()
        return (self.identity(), batch), behavior

    @ray.method(num_returns=2)
    def export_trajectory(self, request, response, behavior):
        if request[0] != self.identity():
            raise ValueError("foreign rollout")
        payload = pack(request, response, behavior)
        return payload, (len(payload), request[1][0], hashlib.sha256(payload).hexdigest())

    def runtime_probe(self, serial):
        return cpu_runtime.decode(
            self.sequence, self.identity(), ray.get_runtime_context().get_node_id(), serial
        )

    def load_probe(self):
        return cpu_load.measure(
            self.sequence, self.identity(), ray.get_runtime_context().get_node_id()
        )

    def batch_probe(self):
        return cpu_batching.measure(
            self.sequence, self.identity(), ray.get_runtime_context().get_node_id()
        )

    def held_commands(self):
        batch, _ = self.sequence.sample(held_out=True)
        return self.identity(), batch

    def sequence_status(self):
        version, weights, _ = self.sequence.checkpoint()
        return dict(version=version, digest=weights)

    def sequence_eval(self):
        return self.sequence.evaluate()

    def load(self, checkpoint):
        assert checkpoint[0] == self.version + 1
        return self._install(checkpoint)

    def restore(self, checkpoint):
        assert self.version == 0 and checkpoint[0] > 0
        return self._install(checkpoint)

    @torch.no_grad()
    def _install(self, checkpoint):
        version, weights, fingerprint = checkpoint
        self.model.weight.copy_(torch.tensor(weights))
        assert digest(self.model) == fingerprint
        self.version = version
        return fingerprint

    @torch.no_grad()
    def sample(self):
        x = examples(100 + self.version, 512)
        torch.manual_seed(10000 + self.version)
        actions = torch.distributions.Categorical(logits=self.model(x)).sample()
        rewards = (actions == reward_rule(x)).long()
        return (
            self.identity(),
            self.version,
            digest(self.model),
            x.tolist(),
            actions.tolist(),
            rewards.tolist(),
        )

    @torch.no_grad()
    def evaluate(self):
        x = examples(9001, 2048)
        logits = self.model(x)
        target = reward_rule(x)
        return {
            "version": self.version,
            "digest": digest(self.model),
            "accuracy": (logits.argmax(1) == target).float().mean().item(),
            "expected_reward": logits.softmax(1)[range(len(x)), target].mean().item(),
        }


def survey(learner, rollout, retired=None):
    actors = {"learner": learner, "rollout": rollout}
    ids = ray.get([actor.identity.remote() for actor in actors.values()], timeout=90)
    current = ActorSurvey(dict(zip(actors, ids)), timeout_ms=10000)
    workers = ray.get(
        [a.info.remote(role, current.request(role)) for role, a in actors.items()],
        timeout=10,
    )
    if retired is not None:
        assert retired["actor"] != workers[1]["actor"]
        try:
            current.summarize([workers[0], retired])
        except ValueError as error:
            assert str(error) == "wrong actor or observation round"
        else:
            raise AssertionError("retired worker evidence reused")
    summary = current.summarize(workers)
    assert summary["selected_backend"] is None
    assert len({w["container"] for w in workers}) == 2
    assert len({w["node"] for w in workers}) == 2
    ray.get(learner.enroll.remote(ids[1]))
    return workers, summary


def verify_sequence(learners, rollout, workers):
    learner = learners[-1]
    actor = ray.remote(num_cpus=0, resources={"harness": 1}, max_restarts=0)(
        ToolHarness
    )
    harness = actor.remote(workers[1]["actor"])
    try:
        identity, node = ray.get(harness.identity.remote(), timeout=45)
        assert identity not in {w["actor"] for w in workers}
        assert node == workers[1]["node"]
        ray.get(learner.bind_harness.remote(identity))
        slot = ToolSlot(identity)
        result = train_sequence(learners, rollout, harness, slot)
        assert result["peer_monitor"]["observer"] == workers[0]["node"]
        assert result["peer_monitor"]["node"] == workers[1]["node"]
        learner = learners[-1]
        assert result['resume']['node'] == workers[0]['node']
        assert slot.active is None
        assert ray.available_resources().get("harness", 0) == 0
        returned = [e for e in slot.events if e["status"] == "returned"]
        assert [e["task"] for e in returned] == [
            *(f"train-{i}" for i in range(STEPS)),
            "held",
        ]
        assert slot.events[0]["status"] == "expired"
        result["harness"].update(actor=identity, node=node, version=VERSION)
    finally:
        ray.kill(harness, no_restart=True)
    # Only the rollout node advertises this logical resource in the test.
    deadline = time.monotonic() + 20
    while ray.available_resources().get("harness", 0) < 1:
        if time.monotonic() >= deadline:
            raise RuntimeError("tool capacity still reserved")
        time.sleep(0.2)
    result["harness"]["logical_slot_returned"] = True
    shared = ray.get(rollout.held_commands.remote())
    tenants = run_tenants(shared, node)
    assert tenants["workload"] == result["portfolio"]["manifest"]["workload"]
    assert tenants["calls"] == 40 and identity not in tenants["actors"].values()
    assert ray.get(learner.sequence_checkpoint.remote())[:2] == shared[1][:2]
    result["tenants"] = tenants
    report = ray.get(rollout.batch_probe.remote(), timeout=30)
    result["batching"] = cpu_batching.verify(report, workers[1], result["portfolio"]["manifest"])
    trial = ray.get(rollout.load_probe.remote(), timeout=30)
    result["load_trial"] = cpu_load.verify(trial, workers[1], result["portfolio"]["manifest"])
    result["runtime"] = cpu_runtime.verify(
        cpu_runtime.measure(rollout), workers[0], workers[1], result["portfolio"]["manifest"]
    )
    return result


def tool_attempt(slot, harness, task, batch, delay):
    ticket = slot.issue(task, 10 if delay else 10000)
    ref = harness.invoke.remote(batch, ticket, delay)
    wait_expired = False
    try:
        receipt = ray.get(ref, timeout=slot.remaining())
    except ray.exceptions.GetTimeoutError:
        wait_expired = True
        receipt = ray.get(ref, timeout=15)
    executor, trace, returned_ticket = receipt
    status = slot.finish(
        returned_ticket, executor, len(trace[3]), wait_expired=wait_expired
    )
    return status, ref, receipt


def leased_call(slot, harness, task, batch, *, inject_timeout=False):
    # Only pure synthetic tools may be retried. Always drain the original
    # invocation first, preserving the lease if completion is unknown.
    late = None
    for attempt in (1, 2):
        delay = inject_timeout and attempt == 1
        status, ref, receipt = tool_attempt(slot, harness, task, batch, delay)
        ticket = receipt[2]
        if status == "returned":
            return ref, late, ticket
        late = ref
    raise TimeoutError("no timely tool response")


def reconcile_update(learner, packet, packet_hash, ticket, receipt_hash, version, replace=None):
    """Reconcile the live or restored learner against independently exported metadata."""
    def lookup(key):
        return ray.get(learner.update_receipt.remote(key, ticket, receipt_hash), timeout=10)

    if lookup(packet_hash) is not None:
        raise RuntimeError("premature update receipt")
    if replace is not None:
        learner = replace()
    else:
        ref = learner.sequence_update.remote(packet)
        ready, _ = ray.wait([ref], timeout=15)
        if not ready:
            raise RuntimeError("unknown learner outcome")
        del ready, ref  # Drop the result without ray.get.
    other = ("0" if packet_hash[0] != "0" else "1") + packet_hash[1:]
    if lookup(other) is not None:
        raise RuntimeError("unrelated update receipt")
    recovered = lookup(packet_hash)
    if recovered is None:
        raise RuntimeError("unconfirmed update, stop before sync")
    result, (after, weights, adam) = recovered
    if after != version + 1 or result[-1] != packet_hash:
        raise RuntimeError("update receipt mismatch")
    # Inject a duplicate delivery after confirmation, never on an unknown outcome.
    duplicate = ray.get(learner.sequence_update.remote(packet), timeout=10)
    if duplicate != "stale" or lookup(packet_hash) != recovered:
        raise RuntimeError("duplicate changed committed state")
    audit = dict(task=ticket[0], attempt=ticket[1], packet=packet_hash, version=after,
                 weights=weights, adam=adam, duplicate=duplicate, unrelated="denied")
    return result, audit


def replace_learner(learners, rollout, packet, packet_hash, authority, batch, response, behavior):
    """Recover a deposited update after the learner exits before acknowledging it."""
    old = learners[-1]
    previous = ray.get(old.identity.remote())
    reader, writer = os.urandom(16).hex(), os.urandom(16).hex()
    holder = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(ReceiptHolder).remote(reader)
    ticket = authority[2]
    try:
        if not ray.get(holder.arm.remote(reader, writer, previous, ticket), timeout=15):
            raise RuntimeError("checkpoint holder not ready")
        try:
            ray.get(old.commit_then_exit.remote(
                packet, batch, response, behavior, holder, writer,
            ), timeout=25)
        except ray.exceptions.RayActorError:
            pass
        else:
            raise RuntimeError("expected learner loss")
        record = ray.get(holder.seal.remote(reader, previous, ticket), timeout=10)
        if not record or record[:2] != (previous, ticket):
            raise RuntimeError("no committed checkpoint, stop before publication")
        _, _, blob, checksum, outcome, state = record
        if outcome[-1] != packet_hash or state[0] != 9:
            raise RuntimeError("checkpoint does not match exported batch")
    finally:
        ray.kill(holder, no_restart=True)
    expected = outcome, state
    new = Learner.remote()
    learners.append(new)
    current, node = ray.get(new.resume.remote(blob, checksum, authority, expected), timeout=60)
    if current == previous:
        raise RuntimeError("old learner still active")
    retrieved = ray.get(new.update_receipt.remote(packet_hash, *authority[2:]), timeout=10)
    if retrieved != expected:
        raise RuntimeError("restored learner did not preserve the committed update")
    source_version, source_hash = ray.get(batch)[1][:2]
    if not ray.get(rollout.rotate.remote(previous, current, source_version, source_hash)):
        raise RuntimeError("sampler moved before confirmation")
    return dict(schema="cpu-learner-resume/v1", previous=previous, current=current,
                node=node, version=state[0], weights=state[1], adam=state[2],
                packet=packet_hash, receipt_matched=True)


def train_sequence(learners, rollout, harness, slot):
    learner = learners[-1]
    owners = []
    resume = None
    initial = ray.get(rollout.sequence_eval.remote())
    start, end = ray.get(learner.sequence_train.remote())
    assert end < start
    publisher = ray.get(learner.identity.remote())
    assert ray.get(rollout.rotate.remote(None, publisher, initial["version"], initial["digest"]))
    ray.get(rollout.sequence_load.remote(learner.publication.remote()))
    warm = ray.get(rollout.sequence_eval.remote())
    assert warm["version"] == 1
    assert warm["exact_matches"] > initial["exact_matches"]
    calls = Counter()
    rewarded = 0
    errors = []
    transfers = []
    receipts = []
    for step in range(STEPS):
        batch, behavior = rollout.sequence_sample.remote()
        response, late, ticket = leased_call(
            slot, harness, f"train-{step}", batch, inject_timeout=step == 0
        )
        expected_receipt = receipt_digest(ray.get(response))
        ray.get(learner.bind_ticket.remote(ticket, expected_receipt))

        def export(receipt, probabilities):
            return rollout.export_trajectory.remote(batch, receipt, probabilities)

        packet, metadata = export(response, behavior)
        length, model_version, batch_digest = ray.get(metadata)
        assert model_version == step + 1
        if step == 0:
            assert late is not None and ticket[1] == 2
            before = ray.get(learner.sequence_checkpoint.remote())[:2]
            verdict = ray.get(
                learner.sequence_update.remote(export(late, behavior)[0])
            )
            assert verdict == "wrong_attempt"
            assert ray.get(learner.sequence_checkpoint.remote())[:2] == before
            forged = deepcopy(ray.get(response))
            forged[1][3][0][3] += 1
            invalid = ray.get(
                learner.sequence_update.remote(export(forged, behavior)[0])
            )
            assert invalid == "invalid"
            assert ray.get(learner.sequence_checkpoint.remote())[:2] == before
            bad_logp = deepcopy(ray.get(behavior))
            bad_logp["token_logp"][0][0] -= 0.25
            rejected = ray.get(
                learner.sequence_update.remote(export(response, bad_logp)[0])
            )
            assert rejected == "invalid_behavior"
            assert ray.get(learner.sequence_checkpoint.remote())[:2] == before
        def recover():
            nonlocal resume
            authority = ray.get(batch)[0], slot.executor, ticket, expected_receipt
            resume = replace_learner(
                learners, rollout, packet, batch_digest, authority, batch, response, behavior,
            )
            return learners[-1]

        if step in (0, 7, 15):
            outcome, audit = reconcile_update(
                learner, packet, batch_digest, ticket, expected_receipt, model_version,
                recover if step == 7 else None,
            )
            receipts.append(audit)
        else:
            outcome = ray.get(learner.sequence_update.remote(packet))
        result, counts, successes, error, imported_digest = outcome
        assert result == "updated"
        assert imported_digest == batch_digest
        # Use the original objects. Never derive the reference from the wire payload.
        if step == 7:
            learner = learners[-1]
            resume["duplicate"] = audit["duplicate"]
            owner = resume["previous"]  # The old actor compared before deposit.
        else:
            owner = ray.get(learner.compare_direct.remote(
                batch, response, behavior, (result, counts, successes, error)
            ))
        owners.append(owner)
        transfers.append({
            "task": ticket[0], "attempt": ticket[1], "version": model_version,
            "bytes": length, "sha256": imported_digest,
        })
        errors.append(error)
        calls.update(counts)
        rewarded += successes
        if step == 0:
            before = ray.get(learner.sequence_checkpoint.remote())[:2]
            replay = ray.get(
                learner.sequence_update.remote(packet)
            )
            assert replay == "stale"
            assert ray.get(learner.sequence_checkpoint.remote())[:2] == before
        publication = learner.publication.remote()
        if step == 7:
            sender, weights = ray.get(publication)
            assert sender == resume["current"] and weights[:2] == (9, resume["weights"])
            retired = ray.get(rollout.sequence_load.remote((resume["previous"], weights)))
            assert retired == "retired"
            prior = ray.get(rollout.sequence_status.remote())
            assert prior["version"] == 8 and prior["digest"] == ray.get(batch)[1][1]
        synced = ray.get(rollout.sequence_load.remote(publication))
        if step == 7:
            repeated = ray.get(rollout.sequence_load.remote(publication))
            after = ray.get(rollout.sequence_status.remote())
            assert repeated == "stale" and after["version"] == 9
            assert synced == after["digest"] == resume["weights"]
            boundary = dict(schema="cpu-publication/v1", fault="exit_before_ack",
                            before=prior["digest"], after=synced, retired=retired,
                            repeated=repeated, sender=sender, version=after["version"])
    final = ray.get(rollout.sequence_eval.remote())
    assert owners == [resume["previous"]] * 8 + [resume["current"]] * 8
    resume["owners"] = owners
    control = ray.get(learner.control_report.remote())
    assert control["held_out"] == final
    assert control["checkpoints"][0]["direct"] == initial["digest"]
    assert control["checkpoints"][1]["direct"] == warm["digest"]
    assert final["version"] == STEPS + 1 and final["digest"] == synced
    assert len({row["digest"] for row in (initial, warm, final)}) == 3
    assert final["exact_matches"] >= warm["exact_matches"]
    assert final["expected_reward"] > warm["expected_reward"]
    producer, held = ray.get(rollout.held_commands.remote())
    evaluation, _, ticket = leased_call(slot, harness, "held", (producer, held))
    executor, trace, returned = ray.get(evaluation)
    assert returned == ticket
    assert executor == ray.get(harness.identity.remote())[0]
    assert held[:2] == (final["version"], final["digest"])
    rewards, held_calls = verify(held, trace, prompts(True).tolist())
    assert sum(rewards) == final["exact_matches"]

    def invoke(trial_slot, task, request, delay):
        status, _, receipt = tool_attempt(trial_slot, harness, task, request, delay)
        return status, receipt

    portfolio = compare((producer, held), executor, invoke, time.monotonic_ns)
    services = evaluate_services((producer, held), executor, invoke, time.monotonic_ns)
    dependencies = evaluate_services(
        (producer, held), executor, invoke, time.monotonic_ns, dependency=True,
    )
    def trial(start, finish):
        return compare_quota((producer, held), executor, invoke, time.monotonic_ns, start, finish)

    quota, telemetry, peer = monitored_windows(harness, executor, trial)
    frames = telemetry["frames"]
    assert len(frames) == 17 and [row[1] for row in frames] == [0] + [1, 0] * 8
    assert sum(row[0] for row in frames[-1][2]) == 256
    sandbox = ray.get(harness.sandbox_report.remote(), timeout=10)
    assert sandbox["active"] == 0 and len(sandbox["leases"]) == 64
    assert sum(row[5] for row in sandbox["leases"]) == 256
    priority = evaluate_priority((producer, held), executor, invoke, time.monotonic_ns)
    assert ray.get(learner.sequence_checkpoint.remote())[:2] == held[:2]
    assert sum(calls.values()) == STEPS * COPIES * len(prompts(False))
    return {
        "schema": "cpu-sequence/v1",
        "portfolio": portfolio,
        "priority": priority,
        "services": services,
        "dependencies": dependencies,
        "quota": quota,
        "sandbox": sandbox,
        "telemetry": telemetry,
        "peer_monitor": peer,
        "direct_control": control,
        "publication": boundary,
        "resume": resume,
        "acknowledgements": {"schema": "cpu-update-ack/v1", "records": receipts},
        "transport": {"schema": SCHEMA, "batches": transfers},
        "behavior": {
            "schema": "cpu-behavior/v1",
            "updated_batches": len(errors),
            "checked_tokens": 2 * sum(calls.values()),
            "max_absolute_error": max(errors),
            "tolerance": LOGP_TOLERANCE,
            "changed_logp_rejected": True,
        },
        "harness": {
            "train_calls": dict(calls),
            "train_successes": rewarded,
            "held_calls": held_calls,
            "held_successes": sum(rewards),
            "tampered_result_rejected": True,
            "late_attempt_rejected": True,
            "leases": slot.events,
        },
        "initial": initial,
        "supervised": warm,
        "reinforced": final,
        "smoothed_cross_entropy": [start, end],
        "train_prompts": len(prompts(False)),
        "held_out": len(prompts(True)),
        "rl_sequences": STEPS * COPIES * len(prompts(False)),
        "tokens_per_sequence": 2,
        "stale_batch_rejected": True,
    }


def inspect_site():
    # The entire disposable cluster is in scope for the CI tenant only.
    deadline = time.monotonic() + 30
    while True:
        observed = time.time_ns() // 1_000_000
        live = ray_inventory("ci", observed, ray.nodes())
        if len(live.nodes) >= 2:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("second node unavailable")
        time.sleep(0.5)
    fixture = scheduler_inventory(
        "ci",
        observed,
        [
            dict(id="a", status="ready", millicores=1000, services=["train"]),
            dict(id="b", status="ready", millicores=1000, services=["serve", "tools"]),
        ],
    )
    goal = Goal("ci", "synthetic")
    now = time.time_ns() // 1_000_000
    checks = {}
    for snapshot in (live, fixture):
        visible_nodes = frozenset(n.key for n in snapshot.nodes)
        grant = Grant(goal.site, goal.tenant, visible_nodes, observed + 60000)
        cases = {
            "normal": (grant, goal, now),
            "shortfall": (grant, replace(goal, learner_cpu=2), now),
            "expired": (grant, goal, observed + goal.max_age_ms),
            "other_tenant": (grant, replace(goal, tenant="other"), now),
            "redundancy": (grant, replace(goal, separate_domains=True), now),
        }
        outcomes = {k: plan(snapshot, *args) for k, args in cases.items()}
        assert all(not v["execution_authorized"] for v in outcomes.values())
        assert all(not v["placement"] for k, v in outcomes.items() if k != "normal")
        # These counts are fixtures. Only the Ray inventory is measured here.
        contract = Contract("ci-v1", 1800, 100, 180, 20_000_000, 30_000)
        bundle = allocation_for(snapshot, goal, outcomes["normal"]["placement"])
        row = dict(scope=scope(contract, bundle), observed_ms=observed, steps=100,
                   batches=180, timely=180, p95_ns=20_000_000)
        fit = {
            name: advise(snapshot, grant, goal, now, contract, sample)
            for name, sample in (
                ("ok", row), ("late", dict(row, timely=179)), ("low", dict(row, steps=99)),
                ("missing", None), ("changed", dict(row, scope="old")),
            )
        }
        fit["revoked"] = advise(snapshot, replace(grant, expires_ms=now), goal, now, contract, row)
        assert fit["ok"]["placement"] == outcomes["normal"]["placement"]
        assert all(not item["execution_authorized"] for item in fit.values())
        assert {k: v["reason"] for k, v in fit.items()} == {
            "ok": "joint_fit", "late": "service_shortfall", "low": "training_shortfall",
            "missing": "missing_or_invalid", "changed": "different_scope", "revoked": "unauthorized",
        }
        assert not any(item["placement"] for k, item in fit.items() if k != "ok")
        checks[snapshot.source] = {
            "workload_fixture": fit,
            "decisions": {k: v["reason"] for k, v in outcomes.items()},
            "placement": outcomes["normal"]["placement"],
        }

    decisions = checks["ray"]["decisions"]
    assert decisions == checks["scheduler-fixture"]["decisions"]
    assert decisions == {
        "normal": "capacity_candidate",
        "shortfall": "missing_bundle",
        "expired": "expired_or_future",
        "other_tenant": "unauthorized",
        "redundancy": "unknown_domain",
    }
    return {
        "schema": "site-capacity/v1",
        "observed_ms": observed,
        "checked_ms": now,
        "max_age_ms": goal.max_age_ms,
        "execution_authorized": False,
        "checks": checks,
        "nodes": [
            {"node": n.key, "logical_cpu": n.cpu, "roles": sorted(n.capabilities)}
            for n in live.nodes
        ],
    }


def run():
    if not __debug__:
        raise RuntimeError("CPU verification requires assertions")
    ray.init(address="auto")
    capacity = inspect_site()
    learner = Learner.remote()
    learners = [learner]
    rollout = Rollout.remote()
    try:
        workers, original = survey(learner, rollout)
        placement = capacity["checks"]["ray"]["placement"]
        assert all(placement[w["role"]] == w["node"] for w in workers)
        initial = ray.get(rollout.evaluate.remote())
        start, end = ray.get(learner.supervised.remote())
        assert end < start
        ray.get(rollout.load.remote(learner.checkpoint.remote()))
        warm = ray.get(rollout.evaluate.remote())
        assert warm["accuracy"] > initial["accuracy"]
        for step in range(24):
            if step == 12:
                # Replace our own synthetic sampler at a model-version boundary.
                checkpoint = ray.get(learner.checkpoint.remote())
                orphan = ray.get(rollout.sample.remote())
                retired = workers[1]
                assert orphan[:3] == (retired["actor"], checkpoint[0], checkpoint[2])
                ray.kill(rollout, no_restart=True)
                rollout = Rollout.remote()
                workers, fresh = survey(learner, rollout, retired)
                assert fresh["actors"]["learner"] == original["actors"]["learner"]
                restored = ray.get(rollout.restore.remote(checkpoint))
                assert restored == checkpoint[2]
                rejection = ray.get(learner.update.remote(orphan))
                assert rejection == "retired"
                assert ray.get(learner.checkpoint.remote()) == checkpoint
                recovery = {
                    "version": checkpoint[0],
                    "learner_digest": checkpoint[2],
                    "restored_digest": restored,
                    "retired_report_rejected": True,
                    "retired_batch_rejected": True,
                }
            batch = rollout.sample.remote()
            result = ray.get(learner.update.remote(batch))
            assert result == "updated"
            if step == 0:
                before = ray.get(learner.checkpoint.remote())
                replay = ray.get(learner.update.remote(batch))
                assert replay == "stale"
                assert ray.get(learner.checkpoint.remote()) == before
            ray.get(rollout.load.remote(learner.checkpoint.remote()))
        final = ray.get(rollout.evaluate.remote())
        assert final["version"] == 25
        assert final["digest"] == ray.get(learner.checkpoint.remote())[2]
        assert len({x["digest"] for x in (initial, warm, final)}) == 3
        assert final["accuracy"] > warm["accuracy"]
        assert final["expected_reward"] > warm["expected_reward"]
        report = {
            "schema": "cpu-bandit/v1",
            "sequence": verify_sequence(learners, rollout, workers),
            "ray": ray.__version__,
            "torch": torch.__version__,
            "workers": workers,
            "surveys": [original, fresh],
            "recovery": recovery,
            "supervised_cross_entropy": [start, end],
            "initial": initial,
            "supervised": warm,
            "reinforced": final,
            "held_out": 2048,
            "rl_samples": 24 * 512,
            "discarded_rollout_samples": len(orphan[3]),
            "stale_batch_rejected": True,
        }
        assert all(placement[w["role"]] == w["node"] for w in workers)
        assert placement["harness"] == report["sequence"]["harness"]["node"]
        report["site"] = capacity
        report["shadow"] = review(report["sequence"])
        print("CPU_REPORT " + json.dumps(report, allow_nan=False), flush=True)
    finally:
        ray.kill(rollout)
        ray.kill(learners[-1])
        ray.shutdown()


if __name__ == "__main__":
    run()
