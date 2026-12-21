"""Loopback tests for the two-container admission protocol."""
import unittest
from types import SimpleNamespace

from cpu_metrics import QuotaMetrics
from cpu_peer import PeerGate


class TestPeer(unittest.TestCase):
    def setUp(self):
        self.metrics = QuotaMetrics(SimpleNamespace(active=None))
        self.addCleanup(self.metrics.finish)
        self.port = self.metrics.listen("127.0.0.1")
        self.reference = self.metrics.frames[0][1:]

    def test_recovery_and_single_use(self):
        gate = PeerGate("127.0.0.1")
        gate.observe(self.port, self.reference)
        self.metrics.listen(None)
        gate.observe(self.port, self.reference)
        gate.expect_hold()
        port = self.metrics.listen("127.0.0.1")
        gate.observe(port, self.reference)
        gate.expect_hold()
        gate.observe(port, self.reference)
        gate.admit()
        gate.expect_hold()
        self.assertEqual(gate.decisions, ["allow", "hold", "hold", "allow"])
        self.assertEqual(gate.windows, 1)
        with self.assertRaises(ValueError):
            gate.observe(port, self.reference)

    def test_stale_and_mismatched_observations(self):
        now = [0]
        gate = PeerGate("127.0.0.1", lambda: now[0])
        gate.observe(self.port, self.reference)
        now[0] += gate.MAX_AGE_NS
        gate.expect_hold()
        gate.observe(self.port, self.reference)
        with self.assertRaises(ValueError):
            gate.observe(self.port, [1, self.reference[1]])
        gate.expect_hold()
        self.assertEqual(gate.windows, 0)
