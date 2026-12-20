import unittest

from cpu_harness import execute
from cpu_portfolio import compare, digest


def workload():
    rows = [[n // 8, 4 + n % 4, 8 + n % 8, 16] for n in range(32)]
    tokens = [[op, dest - 4] for op, dest, _, _ in rows]
    return "worker", (17, "fixed", rows, tokens)


def invoke(slot, task, request, delayed):
    ticket = slot.issue(task, 10 if delayed else 10000)
    trace = execute(request[1])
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
