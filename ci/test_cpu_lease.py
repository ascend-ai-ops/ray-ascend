import unittest

from cpu_lease import ToolSlot


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.now = 100
        self.slot = ToolSlot("actor", lambda: self.now)

    def test_timeout_does_not_free_capacity(self):
        ticket = self.slot.issue("step", 1)
        self.now += 1_000_000
        self.assertEqual(self.slot.remaining(), 0)
        with self.assertRaises(RuntimeError):
            self.slot.issue("other", 1)
        self.assertEqual(self.slot.finish(ticket, "actor", 4), "expired")
        retry = self.slot.issue("step", 1)
        self.assertNotEqual(retry[2], ticket[2])
        with self.assertRaises(ValueError):
            self.slot.finish(ticket, "actor", 4)
        self.assertEqual(self.slot.active, retry)
        self.assertEqual(self.slot.finish(retry, "actor", 4), "returned")
        self.assertEqual(len(self.slot.events), 2)

    def test_no_duplicate_completion(self):
        ticket = self.slot.issue("step", 10)
        with self.assertRaises(ValueError):
            self.slot.finish(ticket, "retired", 5)
        self.slot.finish(ticket, "actor", 5)
        with self.assertRaises(ValueError):
            self.slot.finish(ticket, "actor", 5)
        with self.assertRaises(RuntimeError):
            self.slot.issue("step", 10)
        self.assertEqual(len(self.slot.events), 1)

    def test_retry_limit(self):
        for attempt in (1, 2):
            ticket = self.slot.issue("batch", 1)
            self.assertEqual(ticket[1], attempt)
            self.now += 2_000_000
            self.assertEqual(self.slot.finish(ticket, "actor", 1), "expired")
        with self.assertRaises(RuntimeError):
            self.slot.issue("batch", 1)

    def test_rpc_timeout_is_final_even_if_clock_has_time_left(self):
        ticket = self.slot.issue("step", 10)
        decision = self.slot.finish(ticket, "actor", 1, wait_expired=True)
        self.assertEqual(decision, "expired")
        self.assertEqual(self.slot.issue("step", 10)[1], 2)

    def test_invalid_clock_and_deadlines(self):
        for bad in (0, True, -1, float("nan")):
            with self.assertRaises(ValueError):
                self.slot.issue("step", bad)
        ticket = self.slot.issue("step", 1)
        self.now -= 1
        with self.assertRaises(RuntimeError):
            self.slot.finish(ticket, "actor", 4)
        self.assertEqual(self.slot.active, ticket)
        self.assertEqual(self.slot.events, [])
