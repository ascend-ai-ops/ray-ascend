"""One trained rollout, two microbatch sizes, no tool calls or policy updates."""

from time import perf_counter_ns

from cpu_portfolio import digest

WARMUP = (4, 16)
MEASURED = (4, 16, 16, 4)
REQUESTS = 32


def measure(policy, actor, node):
    """Measure greedy decoding inside the CPU actor, excluding Ray transport."""
    import torch

    from cpu_sequence import fingerprint, prompts

    model = policy.model
    version, checkpoint = policy.version, fingerprint(model)
    rows = prompts(True)
    reports = []
    shapes = []

    def observe(module, inputs):
        shapes.append(tuple(inputs[0].shape))

    hook = model.register_forward_pre_hook(observe)
    try:
        for width in WARMUP + MEASURED:
            shapes.clear()
            # This includes splitting, forward hooks, two-token greedy generation
            # and concatenation, not hashing, checkpoint reads or tool execution.
            start = perf_counter_ns()
            parts = [model.generate(chunk, greedy=True) for chunk in rows.split(width)]
            tokens = torch.cat(parts, dim=0)
            elapsed = perf_counter_ns() - start
            if shapes != [(width, 4), (width, 5)] * (REQUESTS // width):
                raise ValueError("unexpected decoder calls")
            if policy.version != version or fingerprint(model) != checkpoint:
                raise ValueError("model changed during probe")
            # Match the existing full-batch portfolio digest, including prompt order.
            identity = digest((actor, (version, checkpoint, rows.tolist(), tokens.tolist())))
            reports.append((width, len(parts), len(shapes), elapsed, identity))
    finally:
        hook.remove()
    return actor, node, version, checkpoint, reports


def verify(report, worker, manifest):
    """Check both arms against the driver's earlier full-batch held-out reference."""
    actor, node, version, checkpoint, rows = report
    if not (actor == worker["actor"] == manifest["producer"]
            and node == worker["node"] and worker["role"] == "rollout"
            and type(version) is int and version == manifest["version"]
            and checkpoint == manifest["checkpoint"]):
        raise ValueError("wrong rollout or checkpoint")
    order = WARMUP + MEASURED
    if len(rows) != len(order):
        raise ValueError("incomplete batch trial")
    samples = []
    for expected, (width, calls, forwards, elapsed, workload) in zip(order, rows):
        if not (all(type(n) is int and n > 0 for n in (width, calls, forwards, elapsed))
                and width == expected and calls * width == REQUESTS
                and forwards == calls * 2 and workload == manifest["workload"]):
            raise ValueError("unmatched decoder sample")
        samples.append([width, calls, forwards, elapsed])
    return dict(schema="cpu-batching/v1", actor=actor, node=node, version=version,
                checkpoint=checkpoint, workload=manifest["workload"],
                requests_per_pass=REQUESTS, warmup_passes=len(WARMUP),
                columns=["batch_size", "generate_calls", "forward_calls", "actor_wall_ns"],
                samples=samples, tool_calls=0, decision="retest", auto_promote=False)
