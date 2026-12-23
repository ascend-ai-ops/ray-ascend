"""Read-only placement advice. Times must belong to one observer's clock."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from ray_ascend.site_plan import plan


@dataclass(frozen=True)
class Contract:
    workload: str  # Versioned model, queue, runtime, topology and traffic envelope.
    window_ms: int
    minimum_steps: int
    batches: int
    deadline_ns: int
    max_age_ms: int

    def __post_init__(self):
        numbers = (self.window_ms, self.minimum_steps, self.batches, self.deadline_ns, self.max_age_ms)
        if (type(self.workload) is not str or not self.workload.strip()
                or any(type(n) is not int or n < 1 for n in numbers)):
            raise ValueError("invalid workload contract")


def scope(contract, allocation):
    """Bind evidence to the complete resource and service description."""
    raw = json.dumps([asdict(contract), allocation], sort_keys=True, allow_nan=False,
                     separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def forecast(contract, allocation, sample, now_ms):
    def result(reason):
        return dict(reason=reason, candidate=reason == "joint_fit", execution_authorized=False)

    fields = {"scope", "observed_ms", "steps", "batches", "timely", "p95_ns"}
    if type(sample) is not dict or set(sample) != fields:
        return result("missing_or_invalid")
    if sample["scope"] != scope(contract, allocation):
        return result("different_scope")
    numbers = [now_ms, *(sample[k] for k in fields - {"scope"})]
    if any(type(v) is not int or v < 0 for v in numbers):
        return result("missing_or_invalid")
    if not 0 <= now_ms - sample["observed_ms"] < contract.max_age_ms:
        return result("expired_or_future")
    if (sample["batches"] != contract.batches or sample["timely"] > sample["batches"]
            or not sample["p95_ns"]):
        return result("incomplete_load")
    if sample["steps"] < contract.minimum_steps:
        return result("training_shortfall")
    if sample["timely"] != contract.batches or sample["p95_ns"] > contract.deadline_ns:
        return result("service_shortfall")
    return result("joint_fit")


def allocation_for(inventory, goal, placement):
    nodes = {n.key: n for n in inventory.nodes}
    return dict(source=inventory.source, goal=asdict(goal), placement=placement, resources={
        key: [nodes[key].cpu, sorted(nodes[key].capabilities), nodes[key].fault_domain]
        for key in set(placement.values())
    })


def advise(inventory, grant, goal, now_ms, contract, sample):
    """Recheck the current grant even when the last service measurement passed."""
    proposal = plan(inventory, grant, goal, now_ms)
    if not proposal["placement"]:
        return proposal
    allocation = allocation_for(inventory, goal, proposal["placement"])
    verdict = forecast(contract, allocation, sample, now_ms)
    return dict(reason=verdict["reason"], execution_authorized=False,
                placement=proposal["placement"] if verdict["candidate"] else {})
