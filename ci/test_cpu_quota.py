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
        _, (version, model, rows, commands) = workload()
        batch = version, model, rows[:4], commands[:4]
        args = (18, "burst", ["red"] * 4 + ["blue"] * 4, [digest(batch)] * 8)
        self.actor.open_window(*args)
        task = "holdout-18/burst/red/"
        def charge(table, ticket, delay, data):
            self.actor.invoke(("worker", data, table), ticket, delay)
        with self.assertRaises(PermissionError):
            charge(18, (task+"4", 1, "x"), False, batch)
        with self.assertRaises(PermissionError):
            charge(18, (task+"1", 1, "x"), False, (version, "other", rows[:4], commands[:4]))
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

    def test_failed_worker_does_not_refund_or_enable_retry(self):
        _, (version, model, rows, commands) = workload()
        batch = version, model, rows[:4], commands[:4]
        self.actor.open_window(18, "burst", ["red"] * 4 + ["blue"] * 4, [digest(batch)] * 8)
        request = "worker", batch, 18
        task = "holdout-18/burst/red/0"
        with patch("cpu_sandbox.subprocess.Popen", side_effect=OSError("spawn failure")):
            with self.assertRaises(OSError):
                self.actor.invoke(request, (task, 1, "a"), True)
        self.assertIsNone(self.actor.sandbox.active)
        with self.assertRaises(PermissionError):
            self.actor.invoke(request, (task, 2, "b"), False)
        used, retries = self.actor.close_window()
        self.assertEqual((used["red"], retries["red"]), (1, 0))

    def test_malformed_worker_result_reclaims_process(self):
        _, (version, model, rows, commands) = workload()
        bad = version, model, rows[:4], [[99, 0]] * 4
        with self.assertRaisesRegex(RuntimeError, "unexpected sandbox exit"):
            self.actor.sandbox.run(("test", 1, "a"), bad, 18, False, 1)
        self.assertEqual(self.actor.sandbox.report()["leases"], [])

    def test_both_policies_with_actor_accounting(self):
        now = [0]

        def invoke(slot, task, request, delayed):
            ticket = slot.issue(task, 10 if delayed else 10000)
            receipt = self.actor.invoke(request, ticket, delayed)
            now[0] += 100_000_000 if delayed else 1_000_000
            return slot.finish(ticket, "h", 4), receipt

        self.actor.start_monitor()
        try:
            report = compare_quota(workload(), "h", invoke, lambda: now[0],
                                   self.actor.open_window, self.actor.close_window)
        finally:
            evidence = self.actor.stop_monitor()
        frames = evidence["frames"]
        self.assertEqual([f[1] for f in frames], [0] + [1, 0] * 8)
        self.assertEqual(frames[0][2], [[0] * 4] * 4)
        self.assertEqual(frames[-1][2], [[64, 12, 16, 8], [64, 16, 16, 5]] * 2)
        self.assertTrue(all(a[0] < b[0] for a, b in zip(frames, frames[1:])))
        leases = self.actor.sandbox_report()["leases"]
        self.assertEqual(len(leases), 64)
        self.assertEqual(sum(row[4] == -15 for row in leases), 26)
        self.assertTrue(all(row[-1] == "reclaimed" for row in leases))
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

    def test_metrics_loss_invalidates_evidence_and_closes_listener(self):
        self.actor.start_monitor()
        observer = self.actor.monitor
        with patch("cpu_metrics.HTTPConnection.request", side_effect=TimeoutError):
            observer.scrape()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.actor.stop_monitor()
        self.assertFalse(observer.thread.is_alive())
        self.assertEqual(observer.server.fileno(), -1)

    def test_metrics_reject_incomplete_or_duplicate_sample(self):
        from cpu_metrics import decode

        sample = "ascend_ops_quota_active_leases 0\n"
        for invalid in (sample, sample * 2):
            with self.assertRaises(ValueError):
                decode(invalid)
        for value in ("NaN", "+Inf", "1.5", "-1", "257"):
            with self.assertRaisesRegex(ValueError, "invalid quota sample"):
                decode(f"ascend_ops_quota_active_leases {value}\n")
