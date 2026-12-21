import hashlib
import unittest

import torch

from cpu_control import DirectControl, UpdateReceipt
from cpu_harness import execute
from cpu_sequence import STEPS, SequencePolicy
from cpu_trajectory import consume, pack, receipt_digest


class DirectTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.wire = SequencePolicy()
        self.control = DirectControl(self.wire)
        self.control.train(self.wire)

    def advance(self):
        batch, behavior = self.wire.sample()
        ticket = (f"train-{self.wire.version - 1}", 1, "lease")
        request = ("producer", batch)
        response = ("executor", execute(batch), ticket)
        authority = (request[0], response[0], ticket, receipt_digest(response))
        result = consume(self.wire, pack(request, response, behavior), *authority)
        return self.wire, request, response, behavior, authority, result

    def test_complete(self):
        for _ in range(STEPS):
            args = self.advance()
            self.control.step(*args)
        report = self.control.report(self.wire)
        self.assertEqual(report["held_out"]["exact_matches"], 32)
        self.assertEqual(len(report["checkpoints"]), 18)
        with self.assertRaisesRegex(ValueError, "already compared"):
            self.control.step(*args)

    def test_digest_drift(self):
        args = self.advance()
        with torch.no_grad():
            next(self.wire.model.parameters())[0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "weight divergence"):
            self.control.step(*args)

    def test_hidden_optimizer_drift(self):
        args = self.advance()
        state = next(iter(self.wire.optimizer.state.values()))
        state["exp_avg"].zero_()
        with self.assertRaisesRegex(ValueError, "optimizer divergence"):
            self.control.step(*args)

    def test_receipt_and_completeness(self):
        args = self.advance()
        with self.assertRaisesRegex(ValueError, "unrelated"):
            self.control.step(*args[:4], (), args[-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.control.report(self.wire)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.policy = SequencePolicy()
        self.policy.supervised()
        self.updates = UpdateReceipt()

    def packet(self):
        batch, behavior = self.policy.sample()
        ticket = (f"train-{self.policy.version - 1}", 1, "lease")
        response = "executor", execute(batch), ticket
        packet = pack(("producer", batch), response, behavior)
        authority = "producer", "executor", ticket, receipt_digest(response)
        return packet, authority

    def test_missing_wrong_and_superseded(self):
        packet, auth = self.packet()
        key = hashlib.sha256(packet).hexdigest()
        lookup = lambda: self.updates.lookup(self.policy, auth, key)
        self.assertIsNone(lookup())
        self.assertEqual(self.updates.apply(self.policy, b"invalid", auth), "invalid")
        self.assertIsNone(lookup())
        original = self.updates.apply(self.policy, packet, auth)
        self.assertEqual(lookup()[0], original)
        self.assertEqual(lookup()[1][0], 2)
        original[1].clear()
        self.assertTrue(lookup()[0][1])
        for i, bad in enumerate(("retired", "foreign", ("train-0", 1, "other"), "changed")):
            wrong = auth[:i] + (bad,) + auth[i + 1:]
            self.assertIsNone(self.updates.lookup(self.policy, wrong, key))
        self.assertIsNone(self.updates.lookup(self.policy, auth, key[::-1]))
        prior = lookup()
        self.assertEqual(self.updates.apply(self.policy, packet, auth), "stale")
        self.assertEqual(lookup(), prior)
        self.assertEqual(self.updates.apply(self.policy, *self.packet())[0], "updated")
        self.assertIsNone(lookup())

    def test_optimizer_drift_blocks_receipt(self):
        packet, auth = self.packet()
        result = self.updates.apply(self.policy, packet, auth)
        state = next(iter(self.policy.optimizer.state.values()))
        state["exp_avg"].add_(1)
        with self.assertRaisesRegex(RuntimeError, "optimizer changed"):
            self.updates.lookup(self.policy, auth, result[-1])
