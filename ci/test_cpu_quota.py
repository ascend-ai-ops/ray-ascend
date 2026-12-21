import unittest
from unittest.mock import patch

from cpu_harness import ToolHarness
from cpu_quota import compare_quota, digest
from test_cpu_portfolio import workload


class QuotaTests(unittest.TestCase):
    def setUp(self):
        self.actor = ToolHarness("worker")
        self.actor.identity = lambda: ("h", "node")

    def test_actor_binding_retry_and_reset(self):
        batch = workload()[1]
        args = (18, "burst", ["red"] * 4 + ["blue"] * 4, [digest(batch)] * 8)
        self.actor.open_window(*args)
        task = "holdout-18/burst/red/"
        charge = self.actor.charge
        with self.assertRaises(PermissionError):
            charge(18, (task+"4", 1, "x"), False, batch)
        with self.assertRaises(PermissionError):
            charge(18, (task+"1", 1, "x"), False, None)
        charge(18, (task+"0", 1, "x"), True, batch)
        charge(18, (task+"0", 2, "x"), False, batch)
        charge(18, (task+"1", 1, "x"), True, batch)
        with self.assertRaises(PermissionError):
            charge(18, (task+"1", 2, "x"), False, batch)
        charge(18, (task+"2", 1, "x"), False, batch)
        with self.assertRaises(PermissionError):
            charge(18, (task+"3", 1, "x"), False, batch)
        self.assertEqual(self.actor.close_window(), (dict(red=4, blue=0), dict(red=1, blue=0)))
        with self.assertRaises(ValueError):
            self.actor.open_window(*args)

    def test_both_policies_with_actor_accounting(self):
        now = [0]

        def invoke(slot, task, request, delayed):
            ticket = slot.issue(task, 10 if delayed else 10000)
            receipt = self.actor.invoke(request, ticket, delayed)
            now[0] += 100_000_000 if delayed else 1_000_000
            return slot.finish(ticket, "h", 4), receipt

        with patch("cpu_harness.time.sleep"):
            report = compare_quota(workload(), "h", invoke, lambda: now[0],
                                   self.actor.open_window, self.actor.close_window)
        self.assertEqual(len(self.actor.closed), 8)
        for tenant in ("red", "blue"):
            for name, peak in (("burst", 4), ("alternate", 1)):
                cost = report["totals"][name][tenant]
                self.assertEqual(cost["calls"], 64)
                self.assertEqual(cost["peak_gap"], peak)
                self.assertLessEqual(cost["retried"], 16)
        self.assertFalse(report["auto_promote"])
        self.assertIsNone(report["strategy_score"])
        self.assertEqual(report["losses"], [])
        self.assertEqual(report["recommendation"], "retest")
