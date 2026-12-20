"""Portable read-only capacity planning for a learner and a rollout service.

The rollout bundle also requires a co-located tool executor. No Ray import,
placement API, resource reservation or device inference is needed here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    key: str
    cpu: float
    capabilities: frozenset[str]
    fault_domain: str | None = None

    def __post_init__(self):
        if not _name(self.key) or (
            self.fault_domain is not None and not _name(self.fault_domain)
        ):
            raise ValueError("invalid node or domain")
        if type(self.capabilities) is not frozenset or not all(
            _name(s) for s in self.capabilities
        ):
            raise ValueError("invalid capabilities")
        _amount(self.cpu)


@dataclass(frozen=True)
class Inventory:
    site: str
    source: str
    observed_ms: int
    nodes: tuple[Node, ...]


@dataclass(frozen=True)
class Grant:
    site: str
    tenant: str
    nodes: frozenset[str]
    expires_ms: int


@dataclass(frozen=True)
class Goal:
    site: str
    tenant: str
    learner_cpu: int = 1
    rollout_cpu: int = 1
    separate_domains: bool = False
    max_age_ms: int = 30000


def _name(value):
    return type(value) is str and bool(value.strip())


def _amount(value):
    if type(value) not in (float, int) or not 0 <= value <= 2**53:
        raise ValueError("invalid resource quantity")
    return float(value)


def ray_inventory(site, observed_ms, records):
    """Read logical totals for live nodes. Node IDs imply no physical topology."""
    nodes = []
    for record in records:
        if record["Alive"] is False:
            continue
        if record["Alive"] is not True:
            raise ValueError("unknown liveness")
        resources = record["Resources"]
        labels = [
            role
            for role in ("learner", "rollout", "harness")
            if _amount(resources.get(role, 0)) >= 1
        ]
        nodes.append(Node(record["NodeID"], resources.get("CPU", 0), frozenset(labels)))
    return Inventory(site, "ray", observed_ms, tuple(nodes))


def scheduler_inventory(site, observed_ms, machines):
    """Map an independent scheduler fixture with millicores and named services."""
    labels = {"train": "learner", "serve": "rollout", "tools": "harness"}
    nodes = []
    for item in machines:
        if item["status"] == "offline":
            continue
        if item["status"] != "ready" or type(item["services"]) is not list:
            raise ValueError("invalid scheduler entry")
        roles = [labels[r] for r in item["services"] if r in labels]
        nodes.append(
            Node(
                item["id"],
                _amount(item["millicores"]) / 1000,
                frozenset(roles),
                item.get("domain"),
            )
        )
    return Inventory(site, "scheduler-fixture", observed_ms, tuple(nodes))


def plan(inventory: Inventory, grant: Grant, goal: Goal, now_ms: int) -> dict:
    """Return a static placement candidate or an explicit reason to withhold it."""

    def result(reason, **placement):
        return {
            "reason": reason,
            "placement": placement,
            "execution_authorized": False,
        }

    times = (inventory.observed_ms, grant.expires_ms, now_ms, goal.max_age_ms)
    if any(type(t) is not int or t < 0 for t in times):
        return result("invalid_time")
    if (
        not _name(goal.site)
        or not _name(goal.tenant)
        or inventory.site != goal.site
        or grant.site != goal.site
        or grant.tenant != goal.tenant
        or type(grant.nodes) is not frozenset
        or not grant.nodes
        or not all(_name(k) for k in grant.nodes)
        or now_ms >= grant.expires_ms
    ):
        return result("unauthorized")
    if not 0 <= now_ms - inventory.observed_ms < goal.max_age_ms:
        return result("expired_or_future")
    cpus = (goal.learner_cpu, goal.rollout_cpu)
    if any(type(c) is not int or c < 1 for c in cpus):
        return result("invalid_goal")
    if type(goal.separate_domains) is not bool:
        return result("invalid_goal")

    nodes = {}
    for node in inventory.nodes:
        if node.key not in grant.nodes:
            continue
        if node.key in nodes:
            return result("duplicate_identity")
        nodes[node.key] = node
    if not nodes:
        return result("no_visible_nodes")

    def eligible(labels, cpu):
        return [
            nodes[k]
            for k in sorted(nodes)
            if labels <= nodes[k].capabilities and nodes[k].cpu >= cpu
        ]

    learners = eligible({"learner"}, goal.learner_cpu)
    rollouts = eligible({"rollout", "harness"}, goal.rollout_cpu)
    if not learners or not rollouts:
        return result("missing_bundle")
    reason = "distinct_nodes_required"
    for left in learners:
        for right in rollouts:
            if left.key == right.key:
                continue
            if goal.separate_domains:
                if left.fault_domain is None or right.fault_domain is None:
                    reason = "unknown_domain"
                    continue
                if left.fault_domain == right.fault_domain:
                    if reason != "unknown_domain":
                        reason = "shared_domain"
                    continue
            return result(
                "capacity_candidate",
                learner=left.key,
                rollout=right.key,
                harness=right.key,
            )
    return result(reason)
