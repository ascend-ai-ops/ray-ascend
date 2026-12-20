"""Capacity and scope contracts across two inventory representations."""

import unittest
from dataclasses import replace

from ray_ascend.site_plan import (
    Goal,
    Grant,
    plan,
    ray_inventory,
    scheduler_inventory,
)


class SiteTests(unittest.TestCase):
    def setUp(self):
        self.goal = Goal("site", "A", max_age_ms=20)
        self.grant = Grant("site", "A", frozenset({"a", "b"}), 150)
        self.ray = [
            {"NodeID": "a", "Alive": True, "Resources": {"CPU": 1, "learner": 1}},
            {
                "NodeID": "b",
                "Alive": True,
                "Resources": {"CPU": 2, "rollout": 1, "harness": 1},
            },
        ]
        self.other = [
            dict(id="b", status="ready", millicores=2000, services=["serve", "tools"]),
            dict(id="a", status="ready", millicores=1000, services=["train"]),
        ]

    def compare(self, expected, **kwargs):
        live = ray_inventory("site", 100, self.ray)
        simulated = scheduler_inventory("site", 100, self.other)
        grant = kwargs.get("grant", self.grant)
        goal = kwargs.get("goal", self.goal)
        args = (grant, goal, kwargs.get("now", 105))
        answer = plan(live, *args)
        self.assertEqual(answer, plan(simulated, *args))
        self.assertIs(answer["execution_authorized"], False)
        self.assertEqual(answer["reason"], expected)
        if expected != "capacity_candidate":
            self.assertEqual(answer["placement"], {})
        return answer

    def test_same_goal_and_partial_capacity(self):
        goal = replace(self.goal, rollout_cpu=2)
        result = self.compare("capacity_candidate", goal=goal)
        self.assertEqual(
            result["placement"], {"learner": "a", "rollout": "b", "harness": "b"}
        )
        self.other[0]["millicores"] = 1999
        self.ray[1]["Resources"]["CPU"] = 1.999
        self.compare("missing_bundle", goal=goal)

    def test_tenant_and_grant(self):
        self.compare("unauthorized", grant=replace(self.grant, tenant="B"))
        self.compare("unauthorized", goal=replace(self.goal, site="other"))
        self.compare("unauthorized", grant=replace(self.grant, expires_ms=105))
        self.compare("missing_bundle", grant=replace(self.grant, nodes=frozenset("a")))

    def test_expiration(self):
        self.compare("capacity_candidate", now=119)
        self.compare("expired_or_future", now=120)
        self.compare("expired_or_future", now=99)

    def test_duplicate_dead_and_partial_capabilities(self):
        self.ray += [self.ray[0]]
        self.other += [self.other[1]]
        self.compare("duplicate_identity")
        self.ray.pop()
        self.other.pop()
        self.ray[1]["Resources"]["harness"] = 0.5
        self.other[0]["services"] = ["serve"]
        self.compare("missing_bundle")
        self.ray[0]["Alive"] = self.ray[1]["Alive"] = False
        self.other[0]["status"] = self.other[1]["status"] = "offline"
        self.compare("no_visible_nodes")

    def test_domains_need_positive_evidence(self):
        goal = replace(self.goal, separate_domains=True)
        self.compare("unknown_domain", goal=goal)
        cases = [("rack1", "shared_domain"), ("rack2", "capacity_candidate")]
        for name, expected in cases:
            self.other[0]["domain"] = "rack1"
            self.other[1]["domain"] = name
            site = scheduler_inventory("site", 100, self.other)
            self.assertEqual(plan(site, self.grant, goal, 105)["reason"], expected)

    def test_single_node_and_non_greedy_search(self):
        self.ray[0]["Resources"].update(rollout=1, harness=1)
        self.other[1]["services"] += ["serve", "tools"]
        self.ray[1]["Alive"] = False
        self.other[0]["status"] = "offline"
        self.compare("distinct_nodes_required")
        self.ray[1].update(Alive=True, Resources={"CPU": 1, "learner": 1})
        self.other[0].update(status="ready", services=["train"])
        answer = self.compare("capacity_candidate")
        self.assertEqual(answer["placement"]["learner"], "b")

    def test_invalid_numbers(self):
        for invalid in (True, -1, float("nan"), float("inf"), "1"):
            self.ray[0]["Resources"]["CPU"] = invalid
            with self.assertRaises(ValueError):
                ray_inventory("site", 100, self.ray)
            self.other[0]["millicores"] = invalid
            with self.assertRaises(ValueError):
                scheduler_inventory("site", 100, self.other)
