"""Compare both logits and exact commands with the reference causal decoder."""
import unittest

import torch
from cpu_last_query import LastQuery
from cpu_sequence import SequencePolicy, fingerprint, prompts


class LastQueryTests(unittest.TestCase):
    @torch.no_grad()
    def test_every_prompt_before_and_after_learning(self):
        policy = SequencePolicy()
        for trained in (False, True):
            if trained:
                with torch.enable_grad():
                    policy.supervised()
            model = policy.model.eval()
            before = fingerprint(model)
            fast = LastQuery(model).eval()
            rows = torch.cat((prompts(False), prompts(True)))
            for x in (rows, rows.flip(0), rows[:1], rows[-16:]):
                a = model(x)[:, -1:]
                b = model(torch.cat((x, a.argmax(-1)), 1))[:, -1:]
                expected = torch.cat((a, b), 1)
                torch.testing.assert_close(fast.logits(x), expected, rtol=1e-5, atol=2e-5)
                self.assertTrue(torch.equal(fast(x), expected.argmax(-1)))
            self.assertEqual(fingerprint(model), before)
            policy.model.train()

    def test_reject_misuse(self):
        model = SequencePolicy().model.train()
        self.assertRaises(ValueError, LastQuery, model)
        fast = LastQuery(model.eval()).eval()
        self.assertRaises(ValueError, fast, prompts(True)[:, :3])
        self.assertRaises(RuntimeError, fast.train(), prompts(True))
