import json
import unittest

import torch

from cpu_harness import execute
from cpu_sequence import SequencePolicy
from cpu_trajectory import LIMIT, consume, encode, pack, receipt_digest


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.policy = SequencePolicy()
        cls.policy.supervised()
        batch, behavior = cls.policy.sample()
        cls.ticket = ("train-0", 2, "abc")
        response = "tools", execute(batch), cls.ticket
        cls.expected = receipt_digest(response)
        cls.packet = pack(("sample", batch), response, behavior)

    def reject(self, payload, why="invalid", digest=None):
        before = self.policy.checkpoint()[:2]
        result = consume(self.policy, payload, "sample", "tools",
                         self.ticket, digest or self.expected)
        self.assertEqual(result, why)
        self.assertEqual(self.policy.checkpoint()[:2], before)

    def test_invalid_wire(self):
        for payload in [None, b"{}", self.packet[:-1], b" " * (LIMIT + 1),
                        b'{"task":"x",' + self.packet[1:], b"[" * 2000]:
            self.reject(payload)

    def test_scope(self):
        for key, value, why in [
            ("attempt", 1, "wrong_attempt"), ("lease", "bad", "wrong_attempt"),
            ("executor", "stale", "retired"), ("rollout", "gone", "retired"),
            ("reward", 1, "invalid"), ("model", True, "invalid"),
            ("schema", "future", "invalid")
        ]:
            item = json.loads(self.packet)
            item[key] = value
            self.reject(encode(item), why)

    def test_untrusted_trace(self):
        item = json.loads(self.packet)
        self.reject(self.packet, digest="wrong")
        item["receipt"][3][0][3] += 7
        # Even if the transport digest matches, the tool oracle must reject it.
        digest = receipt_digest(("tools", item["receipt"], self.ticket))
        self.reject(encode(item), digest=digest)

    def test_prompt_and_behavior(self):
        item = json.loads(self.packet)
        item["prompts"][0][2] += 1
        self.reject(encode(item))
        item = json.loads(self.packet)
        item["behavior"]["token_logp"][1][0] -= 0.25
        self.reject(encode(item), "invalid_behavior")

    def test_round_trip(self):
        policy = SequencePolicy()
        policy.supervised()
        args = policy, self.packet, "sample", "tools", self.ticket, self.expected
        self.assertEqual(consume(*args)[0], "updated")
        checkpoint = policy.checkpoint()[:2]
        self.assertEqual(consume(*args), "stale")
        self.assertEqual(policy.checkpoint()[:2], checkpoint)
