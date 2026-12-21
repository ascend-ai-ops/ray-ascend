"""Evidence checks can run offline. The Docker build also exercises the decoder."""

import unittest

from cpu_batching import measure, verify
from cpu_portfolio import digest


class BatchingTests(unittest.TestCase):
    def setUp(self):
        self.worker = dict(actor="r", node="w", role="rollout")
        self.manifest = dict(producer="r", version=17, checkpoint="v17", workload="held")
        self.rows = [[n, 32 // n, 64 // n, 123, "held"] for n in (4, 16, 4, 16, 16, 4)]

    def check(self, rows, **overrides):
        report = ("r", "w", 17, "v17", rows)
        return verify(report, self.worker, dict(self.manifest, **overrides))

    def test_counts_exclude_warmups(self):
        evidence = self.check(self.rows)
        timed = evidence["samples"][evidence["warmup_passes"]:]
        self.assertEqual([n for n, *_ in timed], [4, 16, 16, 4])
        self.assertEqual(sum(s[1] for s in timed), 20)
        self.assertEqual(sum(s[2] for s in timed), 40)
        self.assertIs(evidence["auto_promote"], False)
        self.assertEqual(evidence["decision"], "retest")

    def test_corrupt_sample_or_reordered_pair(self):
        for index, value in enumerate((4, 3, 8, False, "different-commands")):
            rows = [row[:] for row in self.rows]
            rows[1][index] = value
            with self.assertRaises(ValueError):
                self.check(rows)
        for rows in (self.rows[:-1], self.rows + self.rows[:1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                self.check(rows)

    def test_stale_rollout_or_model(self):
        for mismatch in (dict(producer="old"), dict(version=16), dict(checkpoint="other")):
            with self.assertRaises(ValueError):
                self.check(self.rows, **mismatch)
        self.worker["node"] = "head"
        with self.assertRaises(ValueError):
            self.check(self.rows)


class DecoderTests(unittest.TestCase):
    def test_real_decoder_matches_full_batch_without_updating(self):
        from cpu_sequence import SequencePolicy

        policy = SequencePolicy()
        batch, _ = policy.sample(held_out=True)
        worker = dict(role="rollout", actor="r", node="w")
        manifest = dict(producer="r", version=batch[0], checkpoint=batch[1],
                        workload=digest(("r", batch)))
        probe = measure(policy, "r", "w")
        self.assertEqual(verify(probe, worker, manifest)["workload"], manifest["workload"])
        self.assertEqual(policy.checkpoint()[:2], batch[:2])
        self.assertEqual(policy.sample(held_out=True)[0], batch)
        reordered = (*batch[:2], batch[2][::-1], batch[3][::-1])
        with self.assertRaises(ValueError):
            verify(probe, worker, dict(manifest, workload=digest(("r", reordered))))
