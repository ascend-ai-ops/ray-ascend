"""Compile first-layer, per-token attention contributions for the tiny CPU decoder."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from cpu_sequence import Decoder, fingerprint


class AttentionTable(nn.Module):
    """A frozen snapshot. No prompt, previous reply or tool result is stored."""

    @torch.no_grad()
    def __init__(self, decoder):
        super().__init__()
        if type(decoder) is not Decoder or any(m.training for m in decoder.modules()):
            raise ValueError("expected the evaluation-mode Harness decoder")
        layer = decoder.block
        attn = layer.self_attn
        if (layer.norm_first or attn.num_heads != 4 or attn.embed_dim != 32
                or decoder.tokens.weight.shape != (17, 32)
                or decoder.positions.weight.shape != (5, 32)
                or any(p.dtype != torch.float32 or p.device.type != "cpu"
                       or not torch.isfinite(p).all() for p in decoder.parameters())):
            raise ValueError("unsupported weights")
        self.source = fingerprint(decoder)
        # For this single layer, keys and values depend only on position and token.
        x = (decoder.positions.weight[:, None] + decoder.tokens.weight).reshape(85, 32)
        q, k, v = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
        # Query types: position 3 (all 17 tokens), then position 4 (four possible actions).
        scores = torch.einsum("qhd,khd->qkh", q[51:72].reshape(21, 4, 8),
                              k.reshape(85, 4, 8)) * (8 ** -0.5)
        shifted = scores - scores.amax(dim=1, keepdim=True)
        if not torch.isfinite(shifted).all() or shifted.min() < -60:
            raise ValueError("unsafe exponent range")
        weights = shifted.exp().unsqueeze(-1)
        # A fixed shift per query and head cancels when dividing the two sums.
        terms = torch.cat((weights * v.reshape(1, 85, 4, 8), weights), dim=-1)
        self.register_buffer("terms", terms.reshape(21 * 85, 4, 9).contiguous())
        self.register_buffer("residual", x[51:72].clone())
        self.register_buffer("offsets", torch.arange(4) * 17)
        for name in ("norm1", "norm2", "linear1", "linear2"):
            setattr(self, name, deepcopy(getattr(layer, name)))
        self.out_proj = deepcopy(attn.out_proj)
        self.output = deepcopy(decoder.output)
        self.activation = layer.activation
        self.requires_grad_(False)
        self.eval()

    def _step(self, query, indices):
        sums = self.terms[query[:, None] * 85 + indices].sum(dim=1)
        context = (sums[:, :, :8] / sums[:, :, 8:]).reshape(-1, 32)
        y = self.norm1(self.residual[query] + self.out_proj(context))
        z = self.norm2(y + self.linear2(self.activation(self.linear1(y))))
        return self.output(z)

    def logits(self, rows):
        if self.training:
            raise RuntimeError("inference only")
        if not torch.jit.is_tracing() and (
            rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype != torch.long
            or (rows < 0).any() or (rows >= 17).any()
        ):
            raise ValueError("expected four valid token indices")
        indices = rows + self.offsets
        first = self._step(rows[:, 3], indices)
        token = first.argmax(-1)
        second = self._step(17 + token, torch.cat((indices, 68 + token[:, None]), dim=1))
        return torch.stack((first, second), dim=1)

    def forward(self, rows):
        return self.logits(rows).argmax(-1)
