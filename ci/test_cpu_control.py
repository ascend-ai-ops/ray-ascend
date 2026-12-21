import hashlib
import unittest

import torch

from cpu_control import DirectControl, UpdateReceipt, WeightChannel, freeze_training, restore_training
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


class ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.wire = SequencePolicy()
        self.control = DirectControl(self.wire)
        self.updates = UpdateReceipt()
        self.control.train(self.wire)
        for _ in range(8):
            request, response, behavior, auth, payload = self.sample()
            self.advance(self.wire, self.control, self.updates, request, response, behavior, auth, payload)
        self.auth = auth
        self.packet = payload
        self.expected = self.updates.lookup(self.wire, auth, hashlib.sha256(payload).hexdigest())
        self.blob = freeze_training(self.wire, self.control, self.updates)
        self.checksum = hashlib.sha256(self.blob).hexdigest()

    def sample(self):
        batch, behavior = self.wire.sample()
        ticket = (f"train-{self.wire.version - 1}", 1, "lease")
        request = "producer", batch
        response = "executor", execute(batch), ticket
        auth = "producer", "executor", ticket, receipt_digest(response)
        return request, response, behavior, auth, pack(request, response, behavior)

    @staticmethod
    def advance(wire, control, updates, request, response, behavior, auth, packet):
        result = updates.apply(wire, packet, auth)
        control.step(wire, request, response, behavior, auth, result[:4])

    def test_resume_matches_uninterrupted_training(self):
        recovered = restore_training(self.blob, self.checksum, self.auth, self.expected)
        wire, control, updates = recovered
        self.assertEqual(updates.apply(wire, self.packet, self.auth), "stale")
        self.assertEqual(updates.lookup(wire, self.auth, self.expected[0][-1]), self.expected)
        for _ in range(8):
            inputs = self.sample()
            self.advance(self.wire, self.control, self.updates, *inputs)
            self.advance(*recovered, *inputs)
            self.assertEqual(self.updates.state, updates.state)
        self.assertEqual(self.control.report(self.wire), control.report(wire))

    def test_wrong_context_corruption_or_unpaired_state(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            restore_training(self.blob[:-1], self.checksum, self.auth, self.expected)
        with self.assertRaisesRegex(ValueError, "context"):
            restore_training(self.blob, self.checksum, ("retired", *self.auth[1:]), self.expected)
        with self.assertRaisesRegex(ValueError, "context"):
            restore_training(self.blob, self.checksum, self.auth, (self.expected[0], (8, "x", "y")))
        next(iter(self.control.direct.optimizer.state.values()))["exp_avg"].add_(1)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            freeze_training(self.wire, self.control, self.updates)


class PublicationTests(unittest.TestCase):
    def test_fence_and_version(self):
        policy = SequencePolicy()
        channel = WeightChannel(policy)
        version, weights, _ = policy.checkpoint()
        producer = SequencePolicy()
        torch.set_num_threads(1)
        producer.supervised()
        first = producer.checkpoint()
        self.assertEqual(channel.install(None, first), "retired")
        self.assertTrue(channel.rotate(None, "old", version, weights))
        self.assertFalse(channel.rotate("old", "new", version, "wrong"))
        self.assertFalse(channel.rotate("old", "new", 1, weights))
        self.assertTrue(channel.rotate("old", "new", version, weights))
        self.assertFalse(channel.rotate("new", "old", version, weights))
        self.assertEqual(channel.install("old", first), "retired")
        with self.assertRaises(ValueError):
            channel.install("new", (True, *first[1:]))
        with self.assertRaises(ValueError):
            channel.install("new", (2, *first[1:]))
        with self.assertRaises(ValueError):
            channel.install("new", (1, "wrong", first[2]))
        self.assertEqual(policy.checkpoint()[:2], (version, weights))
        self.assertEqual(channel.install("new", first), first[1])
        self.assertEqual(channel.install("new", first), "stale")
        self.assertEqual(policy.checkpoint()[:2], first[:2])
