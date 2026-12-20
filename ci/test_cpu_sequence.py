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
        batch, behavior = policy.sample()
        trace = execute(batch)
        trace[3][0][3] += 1
        self.assertEqual(policy.update(batch, trace, behavior), "invalid")
        self.assertEqual(fingerprint(policy.model), batch[1])

    def test_policy_evidence_is_required(self):
        policy = SequencePolicy()
        batch, behavior = policy.sample()
        trace = execute(batch)
        logp = behavior["token_logp"]
        for bad in (
            None,
            dict(behavior, version=1),
            dict(behavior, checkpoint="wrong"),
            dict(behavior, token_logp=logp[:-1]),
            dict(behavior, token_logp=[[float("nan"), 0.0], *logp[1:]]),
            dict(behavior, token_logp=[[0.0, 0.0], *logp[1:]]),
        ):
            verdict = policy.update(batch, trace, bad)
            self.assertEqual(verdict, "invalid_behavior")
            self.assertEqual(policy.checkpoint()[:2], batch[:2])

    def test_generation_matches_independent_prefix_scoring(self):
        policy = SequencePolicy()
        batch, behavior = policy.sample()
        expected = policy.model.log_probs(
            torch.tensor(batch[2]), torch.tensor(batch[3])
        )
        torch.testing.assert_close(expected, torch.tensor(behavior["token_logp"]))
        self.assertIsNone(policy.sample(held_out=True)[1])
