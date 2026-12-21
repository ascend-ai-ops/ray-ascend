"""Same-learner control for JSON transport. No extra tool invocations."""

from copy import deepcopy
import hashlib
from io import BytesIO

import torch

from cpu_sequence import STEPS, SequencePolicy, fingerprint
from cpu_trajectory import consume, encode, receipt_digest


def adam_digest(policy):
    """Include parameter groups and every moment, associated by parameter ID."""
    state = policy.optimizer.state_dict()
    h = hashlib.sha256(encode(state["param_groups"]))
    for number, fields in sorted(state["state"].items()):
        for key, value in sorted(fields.items()):
            if not torch.is_tensor(value):
                raise TypeError("expected CPU Adam tensors")
            raw = value.detach().contiguous().numpy()
            h.update(encode([number, key, raw.dtype.str, raw.shape, raw.nbytes]))
            h.update(raw.tobytes())
    return h.hexdigest()


class UpdateReceipt:
    """Latest successful update in a serial learner. Never retry an unknown outcome."""

    def __init__(self):
        self.binding = None
        self.result = None
        self.state = None

    @staticmethod
    def snapshot(policy):
        return policy.version, fingerprint(policy.model), adam_digest(policy)

    def apply(self, policy, packet, authority):
        before = policy.version
        result = consume(policy, packet, *authority)
        if not isinstance(result, tuple) or result[0] != "updated":
            return result
        if policy.version != before + 1:
            raise RuntimeError("unexpected update count")
        packet_hash = hashlib.sha256(packet).hexdigest()
        self.state = self.snapshot(policy)
        self.binding = authority, packet_hash
        self.result = (*result, packet_hash)
        return deepcopy(self.result)

    def lookup(self, policy, authority, packet_hash):
        if not self.binding or self.binding != (authority, packet_hash):
            return None
        if self.snapshot(policy) != self.state:
            raise RuntimeError("model or optimizer changed after update")
        return deepcopy(self.result), self.state


class DirectControl:
    """Train an independent model on the original Ray objects before each sync."""

    def __init__(self, wire):
        self.direct = SequencePolicy()
        self.records = []
        self._compare(wire)

    def _compare(self, wire):
        version = len(self.records)
        if self.direct.version != version or wire.version != version:
            raise ValueError("nonconsecutive versions")
        direct_hash = fingerprint(self.direct.model)
        wire_hash = fingerprint(wire.model)
        if direct_hash != wire_hash:
            raise ValueError(f"weight divergence at version {version}")
        optimizer = None
        if version:
            optimizer = adam_digest(self.direct)
            if optimizer != adam_digest(wire):
                raise ValueError(f"optimizer divergence at version {version}")
        self.records.append({
            "version": version, "direct": direct_hash, "wire": wire_hash,
            "adam": optimizer,
        })

    def train(self, wire):
        expected = self.direct.supervised()
        observed = wire.supervised()
        if expected != observed:
            raise ValueError("supervised loss divergence")
        self._compare(wire)
        return observed

    def step(self, wire, request, response, behavior, authority, observed):
        rollout, batch = request
        executor, trace, ticket = response
        if (rollout, executor, ticket, receipt_digest(response)) != authority:
            raise ValueError("unrelated direct receipt")
        if wire.version != self.direct.version + 1 or self.direct.version < 1:
            raise ValueError("wire step missing or already compared")
        expected = self.direct.update(batch, trace, behavior)
        if expected != observed or not isinstance(expected, tuple) or expected[0] != "updated":
            raise ValueError("training result divergence")
        self._compare(wire)

    def report(self, wire):
        if len(self.records) != STEPS + 2:
            raise ValueError("incomplete direct control")
        direct = self.direct.evaluate()
        if wire.evaluate() != direct or self.records[-1]["direct"] != direct["digest"]:
            raise ValueError("held-out divergence")
        return {
            "schema": "cpu-direct-control/v1",
            "checkpoints": self.records,
            "held_out": direct,
            "extra_tool_calls": 0,
            "cpu_threads": torch.get_num_threads(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        }


def freeze_training(wire, control, updates):
    """Driver-held CPU checkpoint. Do not persist live execution credentials."""
    state = updates.snapshot(wire)
    if state != updates.state or state != updates.snapshot(control.direct):
        raise ValueError("unpaired training state")
    if len(control.records) != wire.version + 1 or updates.binding is None:
        raise ValueError("unconfirmed training step")
    authority, packet = updates.binding
    status, counts, successes, error, key = updates.result
    payload = dict(version=wire.version, records=control.records, packet=packet,
                   authority=receipt_digest(authority),
                   result=(status, dict(counts), successes, error, key))
    for name, policy in (("wire", wire), ("direct", control.direct)):
        payload[name] = (policy.model.state_dict(), policy.optimizer.state_dict())
    buffer = BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def restore_training(blob, expected_hash, authority, expected):
    """Build fresh objects and verify them before installing any state."""
    if type(blob) is not bytes or not 0 < len(blob) <= 8_000_000:
        raise ValueError("checkpoint size")
    if hashlib.sha256(blob).hexdigest() != expected_hash:
        raise ValueError("checkpoint digest")
    data = torch.load(BytesIO(blob), weights_only=True, map_location="cpu")
    result, state = expected
    version, weights, adam = state
    if (data["version"] != version or data["packet"] != result[-1]
            or data["result"] != result or data["authority"] != receipt_digest(authority)
            or len(data["records"]) != version + 1 or not 2 <= version <= STEPS
            or data["records"][-1] != dict(version=version, wire=weights, direct=weights, adam=adam)):
        raise ValueError("checkpoint context")
    wire = SequencePolicy()
    control = DirectControl(wire)
    for name, policy in (("wire", wire), ("direct", control.direct)):
        model, optimizer = data[name]
        policy.model.load_state_dict(model, strict=True)
        policy.optimizer = torch.optim.Adam(policy.model.parameters(), lr=0.002)
        policy.optimizer.load_state_dict(optimizer)
        policy.version = version
        if UpdateReceipt.snapshot(policy) != state:
            raise ValueError("checkpoint state")
    control.records = data["records"]
    updates = UpdateReceipt()
    updates.binding = authority, data["packet"]
    updates.result, updates.state = data["result"], state
    return wire, control, updates


class WeightChannel:
    """Single sampler, trusted driver, monotonically increasing model versions."""

    def __init__(self, policy):
        self.policy = policy
        self.publisher = None
        self.retired = set()

    def rotate(self, old, new, version, weights):
        if (old != self.publisher or type(new) is not str or not new or new == old
                or new in self.retired or type(version) is not int
                or version != self.policy.version or weights != fingerprint(self.policy.model)):
            return False
        if old is not None:
            self.retired.add(old)
        self.publisher = new
        return True

    def install(self, sender, checkpoint):
        if self.publisher is None or sender != self.publisher:
            return "retired"
        if type(checkpoint[0]) is not int:
            raise ValueError("invalid publication version")
        if checkpoint[0] <= self.policy.version:
            return "stale"
        return self.policy.install(checkpoint)
