import unittest

import torch

from cpu_attention_table import AttentionTable
from cpu_last_query import LastQuery
from cpu_sequence import SequencePolicy, fingerprint, prompts


class TableTests(unittest.TestCase):
    def test_logits_commands_and_snapshot(self):
        torch.set_num_threads(1)
        policy = SequencePolicy()
        rows = torch.cat((prompts(True), prompts(False)))
        extra = torch.randint(0, 17, (513, 4), generator=torch.Generator().manual_seed(137))
        for trained in (False, True):
            if trained:
                policy.model.train()
                policy.supervised()
            original = policy.model.eval()
            with torch.no_grad():
                table = AttentionTable(original)
                ref = LastQuery(original).eval()
                self.assertEqual(table.source, fingerprint(original))
                self.assertEqual(sum(b.numel()*b.element_size() for b in table.buffers()), 259760)
                for x in (rows, rows.flip(0), extra, rows[2:3]):
                    torch.testing.assert_close(table.logits(x), ref.logits(x), rtol=1e-5, atol=2e-5)
                    self.assertTrue(torch.equal(table(x), ref(x)))
                if not trained:
                    old, saved = table, table.logits(rows)
                else:
                    self.assertNotEqual(old.source, table.source)
                    self.assertTrue(torch.equal(saved, old.logits(rows)))

    def test_misuse(self):
        decoder = SequencePolicy().model.train()
        self.assertRaises(ValueError, AttentionTable, decoder)
        m = AttentionTable(decoder.eval())
        self.assertRaises(ValueError, m, prompts(True).float())
        self.assertRaises(ValueError, m, torch.full((2, 4), 17))
        self.assertRaises(ValueError, m, torch.full((1, 4), -1))
        self.assertRaises(RuntimeError, m.train(), prompts(False))
        with torch.no_grad():
            decoder.block.self_attn.in_proj_weight.mul_(1000)
        self.assertRaisesRegex(ValueError, "exponent range", AttentionTable, decoder)
