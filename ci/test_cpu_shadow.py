import unittest

from cpu_shadow import review


def sample():
    return {
        "supervised": dict(
            version=1, digest="a", expected_reward=0.6, exact_matches=32
        ),
        "reinforced": dict(
            version=17, digest="b", expected_reward=0.9, exact_matches=32
        ),
        "held_out": 32,
        "rl_sequences": 6144,
        "stale_batch_rejected": True,
        "behavior": dict(
            changed_logp_rejected=True,
            checked_tokens=12288,
            updated_batches=16,
            max_absolute_error=0.0,
        ),
        "harness": {
            "logical_slot_returned": True,
            "tampered_result_rejected": True,
            "late_attempt_rejected": True,
            "held_successes": 32,
            "leases": [dict(task="train-0", calls=384, status="expired")] + [
                dict(task=f"train-{i}", calls=384, status="returned") for i in range(16)
            ] + [dict(task="held", calls=32, status="returned")],
        },
    }


class ShadowTests(unittest.TestCase):
    def test_local_gain_is_not_promoted_or_credited_to_strategy(self):
        report = review(sample())
        self.assertEqual(report["campaign"]["decision"], "retest")
        self.assertEqual(report["strategy"]["decision"], "pending")
        self.assertIsNone(report["strategy"]["score"])
        self.assertFalse(report["auto_promote"])

    def test_local_gain_with_held_regression(self):
        seq = sample()
        seq["reinforced"]["exact_matches"] = 31
        seq["harness"]["held_successes"] = 31
        self.assertEqual(review(seq)["campaign"]["decision"], "reject")

    def test_missing_expense_and_excess_retries(self):
        seq = sample()
        events = seq["harness"]["leases"]
        events.pop()
        self.assertEqual(review(seq)["campaign"]["decision"], "pending")
        seq = sample()
        seq["harness"]["leases"] += [
            dict(task="train-0", calls=384, status="expired") for _ in range(2)
        ]
        self.assertEqual(review(seq)["strategy"]["decision"], "block")

    def test_missing_timeout_and_policy_evidence(self):
        seq = sample()
        seq["harness"]["leases"].pop(0)
        self.assertEqual(review(seq)["campaign"]["decision"], "pending")
        seq = sample()
        seq["behavior"]["checked_tokens"] -= 2
        self.assertEqual(review(seq)["campaign"]["decision"], "pending")

    def test_no_cleanup_means_block(self):
        seq = sample()
        seq["harness"]["logical_slot_returned"] = False
        self.assertEqual(review(seq)["campaign"]["decision"], "block")
