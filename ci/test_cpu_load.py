import unittest
import cpu_load as load


class LoadTest(unittest.TestCase):
    def setUp(self):
        self.rows = [[k, "same", [(i*10, i*10+3, i*10+8)
                                  for i in range(32//min(k[-2:]))]] for k in load.plan()]

    def check(self):
        return load.verify(("a", "n", 3, "ck", self.rows),
                           dict(actor="a", node="n", role="rollout"),
                           dict(producer="a", version=3, checkpoint="ck", workload="same"))

    def test_trace(self):
        result = self.check()
        self.assertEqual(len(result["windows"]), 54)
        self.assertEqual(result["windows"][0]["p95_ns"], [70, 73, 78])
        self.assertFalse(result["auto_promote"])

    def test_unpaired(self):
        self.rows[0][1] = "changed"
        with self.assertRaises(ValueError):
            self.check()
        self.rows.pop(0)
        with self.assertRaises(ValueError):
            self.check()

    def test_overlap_and_invalid_clock(self):
        for row in [(7, 10, 11), (9, 12, 12), (True, 5, 8)]:
            self.rows[0][2][1] = row
            with self.assertRaises(ValueError):
                self.check()

    def test_order(self):
        self.rows.reverse()
        with self.assertRaises(ValueError):
            self.check()

    def test_live_decoder(self):
        from cpu_sequence import SequencePolicy
        policy = SequencePolicy()
        batch, _ = policy.sample(held_out=True)
        manifest = dict(producer="a", version=batch[0], checkpoint=batch[1],
                        workload=load.digest(("a", batch)))
        report = load.measure(policy, "a", "n")
        data = load.verify(report, dict(actor="a", node="n", role="rollout"), manifest)
        self.assertEqual(len(data["windows"]), 54)
