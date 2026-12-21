import unittest
from unittest.mock import patch

from cpu_harness import execute, verify
from cpu_portfolio import compare, digest, evaluate_priority, run_window
from cpu_portfolio import evaluate_services, next_component, service_score


def workload():
    rows = [[n // 8, 4 + n % 4, 8 + n % 8, 16] for n in range(32)]
    tokens = [[op, dest - 4] for op, dest, _, _ in rows]
    return "worker", (17, "fixed", rows, tokens)


def invoke(slot, task, request, delayed):
    ticket = slot.issue(task, 10 if delayed else 10000)
    trace = execute(request[1], *request[2:])
    status = slot.finish(ticket, "h", len(trace[3]), wait_expired=delayed)
    return status, ("h", trace, ticket)


class PortfolioTests(unittest.TestCase):
    def test_equal_calls_but_lost_priority(self):
        result = compare(workload(), "h", invoke, lambda: 0)
        self.assertEqual(digest(result["manifest"]), result["manifest_digest"])
        old = result["totals"]["retry_first"]
        new = result["totals"]["fresh_first"]
        self.assertEqual(old["calls"], new["calls"])
        self.assertEqual((old["calls"], old["success"], new["success"]), (104, 84, 88))
        self.assertEqual((old["protected"], new["protected"]), (8, 4))
        self.assertEqual((old["expired"], new["expired"]), (20, 16))
        self.assertEqual((old["retried"], new["retried"]), (16, 8))
        self.assertTrue(result["protected_regression"])
        self.assertEqual(result["recommendation"], "reject")
        self.assertIsNone(result["strategy_score"])
        self.assertFalse(result["auto_promote"])

    def test_missing_or_changed_workload(self):
        request = workload()
        request[1][3].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare(request, "h", invoke, lambda: 0)
        request = workload()
        request[1][2][0] = request[1][2][1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare(request, "h", invoke, lambda: 0)

    def test_stop_on_unplanned_expiration(self):
        def late(slot, task, request, delayed):
            return invoke(slot, task, request, True)

        with self.assertRaisesRegex(ValueError, "unexpected execution"):
            compare(workload(), "h", late, lambda: 0)

    def test_unknown_receipt_blocks_comparison(self):
        def wrong(slot, task, request, delayed):
            status, (_, trace, ticket) = invoke(slot, task, request, delayed)
            return status, ("other", trace, ticket)

        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            compare(workload(), "h", wrong, lambda: 0)

    def test_new_tables_isolated(self):
        _, batch = workload()
        trace = execute(batch, 4)
        self.assertEqual(sum(verify(batch, trace, batch[2], 4)[0]), 32)
        for table in (0, 3, 9, True):
            with self.assertRaises(ValueError):
                verify(batch, trace, batch[2], table)
        with self.assertRaises(ValueError):
            execute(batch, 9)

    def test_protected_schedule(self):
        result = evaluate_priority(workload(), "h", invoke, lambda: 0)
        self.assertEqual(digest(result["manifest"]), result["manifest_digest"])
        self.assertEqual(len(result["windows"]), 8)
        for case, window in zip(result["manifest"]["cases"], result["windows"]):
            for events in window.values():
                self.assertEqual(len(events), 9)
                self.assertEqual(len({tuple(row[:2]) for row in events}), 9)
            first = [event[0] for event in window["protected_first"] if event[1] == 1]
            self.assertEqual(first[:2], sorted(case["protected"]))
        self.assertEqual(result["totals"]["protected_first"]["calls"], 288)
        self.assertIsNone(result["strategy_score"])
        self.assertFalse(result["auto_promote"])

    def test_wrong_table_rejected(self):
        def crossed(slot, task, request, delayed):
            return invoke(slot, task, request[:2], delayed)

        with self.assertRaisesRegex(ValueError, "unrelated"):
            evaluate_priority(workload(), "h", crossed, lambda: 0)

    def test_one_protected_loss_vetoes_aggregate(self):
        def lost(policy, *args, **kwargs):
            run = run_window(policy, *args, **kwargs)
            if policy == "protected_first":
                for event in run["events"]:
                    if event["group"] in kwargs["case"]["protected"]:
                        event["success"] = 0
            return run

        with patch("cpu_portfolio.run_window", lost):
            trial = evaluate_priority(workload(), "h", invoke, lambda: 0)
        self.assertEqual(trial["recommendation"], "reject")
        self.assertTrue(trial["regressions"])


class ServiceTests(unittest.TestCase):
    def test_pair_requires_all_eight_commands(self):
        events = [dict(group=0, success=4), dict(group=1, success=3),
                  dict(group=2, success=4), dict(group=3, success=4)]
        self.assertEqual(service_score(events, [[0, 1], [2, 3]]), [0, 1])

    def test_frozen_pairs_and_costs(self):
        result = evaluate_services(workload(), "h", invoke, lambda: 0)
        manifest = result["manifest"]
        self.assertEqual(digest(manifest), result["manifest_digest"])
        for table, case in enumerate(manifest["cases"], 10):
            self.assertEqual(case["dataset"], table)
            self.assertEqual(sorted(sum(case["services"], [])), list(range(8)))
            self.assertEqual(case["protected"], case["services"][0])
            self.assertEqual(len(case["faults"]), table - 7)
        self.assertEqual(result["regressions"], [13])
        self.assertEqual(result["recommendation"], "reject")
        for arm in result["totals"].values():
            self.assertEqual(arm["calls"], 144)
            self.assertEqual(arm["services"] + arm["incomplete"], 16)
            self.assertEqual(arm["success"] + arm["unmet"], 128)
        self.assertIsNone(result["strategy_score"])
        self.assertFalse(result["auto_promote"])

    def test_table_or_task_substitution(self):
        def substitute(slot, task, request, delayed):
            return invoke(slot, task, (*request[:2], 8), delayed)

        with self.assertRaisesRegex(ValueError, "unrelated"):
            evaluate_services(workload(), "h", substitute, lambda: 0)
        with self.assertRaises(ValueError):
            execute(workload()[1], 22)


class DependencyTests(unittest.TestCase):
    def test_lost_partner_defers_work(self):
        pairs = [[2, 7], [3, 0], [6, 1], [5, 4]]
        queue = [(7, 1), (0, 1), (1, 1), (3, 1), (4, 1), (5, 1), (6, 1)]
        self.assertEqual(next_component(queue, pairs, [], 7), (0, 1))
        self.assertEqual(next_component([(2, 2), *queue], pairs, [], 8), (2, 2))
        self.assertEqual(next_component(queue, pairs, [dict(group=2, success=4)], 7), (7, 1))

    def test_one_slot_left_completes_an_open_pair(self):
        pairs = [[0, 1], [2, 3], [4, 5], [6, 7]]
        queue = [(0, 1), (1, 1), (3, 2)]
        self.assertEqual(next_component(queue, pairs, [dict(group=2, success=4)], 1), (3, 2))
        self.assertEqual(next_component(queue, pairs, [], 1), (0, 1))

    def test_old_counterexample_and_fresh_tables(self):
        result = evaluate_services(workload(), "h", invoke, lambda: 0, dependency=True)
        manifest = result["manifest"]
        self.assertEqual([c["dataset"] for c in manifest["cases"]], [13, 14, 15, 16, 17])
        self.assertEqual(digest(manifest), result["manifest_digest"])
        first = result["windows"][0]["dependency_first"]
        self.assertEqual([e[0] for e in first], [2, 2, 0, 0, 1, 3, 4, 5, 5])
        for metrics in result["totals"].values():
            self.assertEqual(metrics["calls"], 180)
            self.assertEqual(metrics["services"] + metrics["incomplete"], 20)
        self.assertIsNone(result["strategy_score"])
        self.assertFalse(result["auto_promote"])
