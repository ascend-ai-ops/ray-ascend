from dataclasses import replace
import unittest

from ray_ascend.site_plan import Goal, Grant, plan, ray_inventory
from ray_ascend.workload_fit import Contract, advise, allocation_for, scope


class WorkloadFit(unittest.TestCase):
    def setUp(self):
        self.inv = ray_inventory("ci", 100, [
            dict(NodeID="L", Alive=True, Resources=dict(CPU=1, learner=1)),
            dict(NodeID="R", Alive=True, Resources=dict(CPU=1, rollout=1, harness=1)),
        ])
        self.contract = Contract("decoder-v1", 1800, 100, 180, 20_000_000, 10)
        self.goal = Goal("ci", "team")
        self.grant = Grant("ci", "team", frozenset({"L", "R"}), 125)
        placement = plan(self.inv, self.grant, self.goal, 102)["placement"]
        allocation = allocation_for(self.inv, self.goal, placement)
        self.sample = dict(scope=scope(self.contract, allocation), observed_ms=101,
                           steps=100, batches=180, timely=180, p95_ns=20_000_000)

    def check(self, reason, *, now=102, **changes):
        r = advise(self.inv, self.grant, self.goal, now, self.contract, dict(self.sample, **changes))
        self.assertFalse(r["execution_authorized"])
        self.assertEqual(bool(r["placement"]), reason == "joint_fit")
        self.assertEqual(r["reason"], reason)

    def test_limits(self):
        self.check("joint_fit", now=110)
        self.check("expired_or_future", now=111)
        self.check("expired_or_future", now=100)
        self.check("unauthorized", now=125)
        self.check("training_shortfall", steps=99)
        self.check("service_shortfall", timely=179)
        self.check("service_shortfall", p95_ns=20_000_001)
        self.check("incomplete_load", batches=0, timely=0)
        self.check("missing_or_invalid", steps=True)
        self.check("missing_or_invalid", p95_ns=float("nan"))

    def test_scope_and_revocation(self):
        old = self.contract
        for attrs in (dict(workload="new"), dict(minimum_steps=99), dict(deadline_ns=42)):
            self.contract = replace(old, **attrs)
            self.check("different_scope")
        self.contract = old
        a, b = self.inv.nodes
        self.inv = replace(self.inv, nodes=(a, replace(b, cpu=2)))
        self.check("different_scope")
        self.grant = replace(self.grant, nodes=frozenset({"L"}))
        self.check("missing_bundle")
