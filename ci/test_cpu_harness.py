import unittest

from cpu_harness import ToolHarness, execute, verify


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[op, 5, 10, 16] for op in range(4)]
        self.batch = (1, "m1", self.rows, [[op, 1] for op in range(4)])

    def test_reference_values(self):
        trace = execute(self.batch)
        self.assertEqual([row[3] for row in trace[3]], [641, 211, 217, 6])
        rewards, counts = verify(self.batch, trace, self.rows)
        self.assertEqual(rewards, [1] * 4)
        self.assertEqual(counts, {"sum": 1, "min": 1, "max": 1, "span": 1})

    def test_equal_result_on_wrong_column_earns_no_reward(self):
        self.batch[3][3][1] = 2
        rewards, _ = verify(self.batch, execute(self.batch), self.rows)
        self.assertEqual(rewards, [1, 1, 1, 0])

    def test_no_negative_or_boolean_indices(self):
        for op in (-1, True, 4, "sum"):
            self.batch[3][0][0] = op
            with self.assertRaises(ValueError):
                execute(self.batch)

    def test_scope_and_completeness(self):
        harness = ToolHarness("current")
        with self.assertRaises(ValueError):
            harness.invoke(("retired", self.batch), ("test", 1, "id"))
        name, version, digest, events = execute(self.batch)
        for bad in (
            ("other", version, digest, events),
            (name, 2, digest, events),
            (name, version, "other", events),
            (name, version, digest, events[:-1]),
            (name, version, digest, events[::-1]),
            (name, version, digest, [events[0], *events[:-1]]),
        ):
            with self.assertRaises(ValueError):
                verify(self.batch, bad, self.rows)
        with self.assertRaises(ValueError):
            verify(self.batch, execute(self.batch), self.rows[::-1])
