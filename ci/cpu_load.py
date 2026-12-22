"""Closed bursts inside one rollout actor. No Ray/network time or live traffic."""
from itertools import permutations
from time import perf_counter_ns

from cpu_portfolio import digest

WINDOWS = (("steady", 8), ("peak", 32), ("return", 8))
ARMS = {"fixed4": (4, 4, 4), "fixed16": (16, 16, 16), "switch": (4, 16, 4)}
COUNT = 32


def plan():
    # Each arm occupies each position twice, including after a load transition.
    for rep, order in enumerate(permutations(ARMS)):
        for arm in order:
            for i, (phase, burst) in enumerate(WINDOWS):
                yield rep, arm, phase, burst, ARMS[arm][i]


def measure(policy, actor, node):
    import torch
    from cpu_sequence import fingerprint, prompts

    model, rows = policy.model, prompts(True)
    version, checkpoint = policy.version, fingerprint(model)
    samples = []
    first = []

    def probe(module, inputs):
        # At second forward entry the first greedy token is already appended.
        if inputs[0].shape[1] == 5:
            first.append(perf_counter_ns())

    hook = model.register_forward_pre_hook(probe)
    try:
        for key in plan():
            burst, width = key[-2:]
            parts, timings = [], []
            for group in rows.split(burst):
                chunks = group.split(width)
                arrival = perf_counter_ns()
                for chunk in chunks:
                    first.clear()
                    start = perf_counter_ns()
                    tokens = model.generate(chunk, greedy=True)
                    end = perf_counter_ns()
                    token_time, = first
                    timings.append((start-arrival, token_time-arrival, end-arrival))
                    parts.append(tokens)
            if version != policy.version or fingerprint(model) != checkpoint:
                raise ValueError("rollout changed")
            workload = digest((actor, (version, checkpoint, rows.tolist(),
                                       torch.cat(parts).tolist())))
            samples.append((key, workload, timings))
    finally:
        hook.remove()
    return actor, node, version, checkpoint, samples


def verify(report, worker, manifest):
    actor, node, version, checkpoint, samples = report
    if not (actor == worker["actor"] == manifest["producer"]
            and node == worker["node"] and worker["role"] == "rollout"
            and type(version) is int and version == manifest["version"]
            and checkpoint == manifest["checkpoint"] and len(samples) == len(list(plan()))):
        raise ValueError("invalid actor, model or trial size")
    evidence = []
    for expected, (key, workload, timings) in zip(plan(), samples):
        rep, arm, phase, burst, width = expected
        size = min(width, burst)
        if (tuple(key) != expected or workload != manifest["workload"]
                or len(timings) * size != COUNT):
            raise ValueError("unpaired workload")
        previous = 0
        for i, (wait, first, end) in enumerate(timings):
            if i % (burst // size) == 0:
                previous = 0
            if not (all(type(t) is int for t in (wait, first, end))
                    and previous <= wait < first < end):
                raise ValueError("invalid burst clock")
            previous = end
        # Equal-sized chunks, so nearest rank across chunks equals request P95.
        rank = (95 * len(timings) - 1) // 100
        p95 = [sorted(col)[rank] for col in zip(*timings)]
        evidence.append(dict(rep=rep, arm=arm, phase=phase, burst=burst, width=width,
                             p95_ns=p95, chunks_ns=timings))
    return dict(schema="cpu-load/v1", workload=manifest["workload"], checkpoint=checkpoint,
                columns=["queue", "first_token_ready_proxy", "complete"],
                windows=evidence, requests_per_window=COUNT, decision="retest",
                auto_promote=False)
