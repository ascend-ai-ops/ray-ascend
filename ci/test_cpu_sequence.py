"""CPU decoder and on-policy data contract checks inside the test image."""

import unittest

import torch

from cpu_harness import execute
from cpu_sequence import Decoder, SequencePolicy, fingerprint, prompts, target


class SequenceTests(unittest.TestCase):
    def test_split(self):
        train, test = prompts(False), prompts(True)
        self.assertEqual((len(train), len(test)), (96, 32))
        rows = torch.cat((train, test))
        self.assertEqual(len(torch.unique(rows, dim=0)), 128)
        self.assertEqual(len(torch.unique(target(test), dim=0)), 16)

    def test_no_future_token_leak(self):
        model = Decoder()
        rows = prompts(True)
        a = model(torch.cat((rows, torch.zeros_like(rows[:, :1])), 1))
        b = model(torch.cat((rows, torch.ones_like(rows[:, :1])), 1))
        torch.testing.assert_close(a[:, :-1], b[:, :-1])
        torch.testing.assert_close(a[:, -2], model(rows)[:, -1])

    def test_rejected_checkpoint_does_not_mutate_policy(self):
        policy = SequencePolicy()
        version, digest, state = policy.checkpoint()
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            policy.install((version, digest, state))
        state["output.bias"][0] += 1
        with self.assertRaisesRegex(ValueError, "damaged"):
            policy.install((version + 1, digest, state))
        self.assertEqual(policy.version, version)
        self.assertEqual(fingerprint(policy.model), digest)

    def test_forged_observation(self):
        policy = SequencePolicy()
        batch = policy.sample()
        trace = execute(batch)
        trace[3][0][3] += 1
        self.assertEqual(policy.update(batch, trace), "invalid")
        self.assertEqual(fingerprint(policy.model), batch[1])
