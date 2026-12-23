"""Inference-only two-token path for cpu_sequence.Decoder, a single post-norm block."""
import torch
from torch import nn
from torch.nn import functional as F


class LastQuery(nn.Module):
    """Reuse prompt K/V within a single invocation, never across requests or weights."""

    def __init__(self, decoder):
        super().__init__()
        from cpu_sequence import Decoder

        if type(decoder) is not Decoder or decoder.training or decoder.block.norm_first:
            raise ValueError("requires the evaluation-mode CPU Harness decoder")
        self.decoder = decoder

    def _step(self, x, previous=None):
        layer = self.decoder.block
        attn = layer.self_attn
        width = attn.embed_dim
        heads = attn.num_heads
        dim = width // heads
        weights, bias = attn.in_proj_weight, attn.in_proj_bias
        last = x[:, -1:]
        q = F.linear(last, weights[:width], bias[:width])
        k, v = F.linear(x, weights[width:], bias[width:]).chunk(2, dim=-1)
        if previous is not None:
            k = torch.cat((previous[0], k), dim=1)
            v = torch.cat((previous[1], v), dim=1)

        def split(t):
            return t.reshape(t.size(0), -1, heads, dim).transpose(1, 2)

        # Only the newest query is read. All keys here precede or equal it.
        scores = (split(q) @ split(k).transpose(-2, -1)) * (dim ** -0.5)
        context = scores.softmax(dim=-1) @ split(v)
        y = layer.norm1(last + attn.out_proj(context.reshape(x.size(0), 1, width)))
        z = layer.norm2(y + layer.linear2(layer.activation(layer.linear1(y))))
        return self.decoder.output(z), (k, v)

    def logits(self, rows):
        if self.training or self.decoder.training:
            raise RuntimeError("last-query path is inference only")
        if not torch.jit.is_tracing() and (rows.ndim != 2 or rows.shape[1] != 4):
            raise ValueError("expected four prompt tokens")
        positions = self.decoder.positions.weight
        x = self.decoder.tokens(rows) + positions[:4]
        first, cache = self._step(x)
        token = first.argmax(dim=-1)
        x = self.decoder.tokens(token) + positions[4:5]
        second, _ = self._step(x, cache)
        return torch.cat((first, second), dim=1)

    def forward(self, rows):
        return self.logits(rows).argmax(dim=-1)
