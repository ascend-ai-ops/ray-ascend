"""CPU-only causal policy for a synthetic two-token Harness command."""

import hashlib
import math
from itertools import product

import torch
from torch import nn

from cpu_harness import verify

STEPS = 16
COPIES = 4
LOGP_TOLERANCE = 1e-5


def behavior_error(batch, behavior, computed):
    """Compare selected-token likelihoods at the same policy and prefix."""
    if not isinstance(behavior, dict):
        return None
    if (
        behavior.get("schema") != "cpu-behavior/v1"
        or type(behavior.get("version")) is not int
        or behavior["version"] != batch[0]
        or behavior.get("checkpoint") != batch[1]
    ):
        return None
    values = behavior.get("token_logp")
    if type(values) is not list or len(values) != len(batch[2]):
        return None
    for row in values:
        if type(row) is not list or len(row) != 2:
            return None
        if any(type(x) is not float or not math.isfinite(x) or x > 0 for x in row):
            return None
    observed = torch.tensor(values, dtype=torch.float64)
    delta = (computed.detach().double() - observed).abs().max().item()
    return delta if math.isfinite(delta) and delta <= LOGP_TOLERANCE else None


def prompts(held_out):
    # Four tools, four destinations, eight context tokens. Split combinations,
    # keeping every individual token represented on both sides.
    return torch.tensor(
        [
            [tool, dest + 4, context + 8, 16]
            for tool, dest, context in product(range(4), range(4), range(8))
            if ((tool + dest + context) % 4 == 0) == held_out
        ]
    )


def target(rows):
    return torch.stack((rows[:, 0], rows[:, 1] - 4), dim=1)


def score(rows, actions):
    # Greedy command accuracy, tracked separately from tool execution.
    return (target(rows) == actions).all(dim=1).float()


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(17, 32)
        self.positions = nn.Embedding(5, 32)
        self.block = nn.TransformerEncoderLayer(
            32, 4, dim_feedforward=64, dropout=0.0, batch_first=True
        )
        self.output = nn.Linear(32, 4)

    def forward(self, tokens):
        size = tokens.size(1)
        x = self.tokens(tokens) + self.positions(torch.arange(size))
        mask = torch.ones(size, size, dtype=torch.bool).triu(1)
        return self.output(self.block(x, src_mask=mask))

    def log_probs(self, rows, actions):
        prefix = torch.cat((rows, actions[:, :1]), dim=1)
        logits = self(prefix)[:, -2:]
        return logits.log_softmax(-1).gather(2, actions.unsqueeze(2)).squeeze(2)

    @torch.no_grad()
    def generate(self, rows, greedy=False, record=False):
        sequence = rows
        selected = []
        for _ in range(2):
            logits = self(sequence)[:, -1]
            if greedy:
                token = logits.argmax(-1, keepdim=True)
            else:
                token = torch.multinomial(logits.softmax(-1), num_samples=1)
            if record:
                selected.append(logits.log_softmax(-1).gather(1, token))
            sequence = torch.cat((sequence, token), dim=1)
        actions = sequence[:, -2:]
        if record:
            return actions, torch.cat(selected, dim=1)
        return actions


def fingerprint(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


class SequencePolicy:
    def __init__(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1729)
            self.model = Decoder()
        self.version = 0
        self.optimizer = None

    def checkpoint(self):
        state = {k: v.numpy().copy() for k, v in self.model.state_dict().items()}
        return self.version, fingerprint(self.model), state

    def install(self, checkpoint):
        version, expected, state = checkpoint
        if version != self.version + 1:
            raise ValueError("out-of-order policy")
        candidate = Decoder()
        candidate.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
        if fingerprint(candidate) != expected:
            raise ValueError("damaged checkpoint")
        self.model = candidate
        self.version = version
        return expected

    def supervised(self):
        assert self.version == 0
        rows = prompts(False)
        actions = target(rows)
        inputs = torch.cat((rows, actions[:, :1]), dim=1)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.008)
        losses = []
        for _ in range(60):
            logits = self.model(inputs)[:, -2:]
            loss = nn.functional.cross_entropy(
                logits.flatten(0, 1), actions.flatten(), label_smoothing=0.35
            )
            losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.version = 1
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.002)
        return losses[0], losses[-1]

    def sample(self, held_out=False):
        rows = prompts(True) if held_out else prompts(False).repeat(COPIES, 1)
        torch.manual_seed(90000 + self.version)
        actions, logp = self.model.generate(rows, greedy=held_out, record=True)
        digest = fingerprint(self.model)
        batch = self.version, digest, rows.tolist(), actions.tolist()
        if held_out:
            return batch, None
        return batch, {
            "schema": "cpu-behavior/v1",
            "version": self.version,
            "checkpoint": digest,
            "token_logp": logp.tolist(),
        }

    def update(self, batch, trace, behavior):
        version, digest, _, tokens = batch
        if version != self.version or digest != fingerprint(self.model):
            return "stale"
        rows = prompts(False).repeat(COPIES, 1)
        try:
            rewards, counts = verify(batch, trace, rows.tolist())
        except (TypeError, ValueError):
            return "invalid"
        actions = torch.tensor(tokens)
        reward = torch.tensor(rewards, dtype=torch.float32)
        computed = self.model.log_probs(rows, actions)
        error = behavior_error(batch, behavior, computed)
        if error is None:
            return "invalid_behavior"
        log_prob = computed.sum(1)
        loss = -((reward - 0.5) * log_prob).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.version += 1
        return "updated", counts, sum(rewards), error

    @torch.no_grad()
    def evaluate(self):
        rows = prompts(True)
        greedy = self.model.generate(rows, greedy=True)
        # The sole rewarding sequence's joint probability is the exact
        # expected reward, even when greedy decoding already gets full credit.
        joint = self.model.log_probs(rows, target(rows)).sum(1).exp()
        return {
            "version": self.version,
            "digest": fingerprint(self.model),
            "exact_matches": int(score(rows, greedy).sum()),
            "expected_reward": joint.mean().item(),
        }
