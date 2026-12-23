"""Driver and actor measurements. Compare clocks only within a single process."""
from pathlib import Path
from time import monotonic_ns

FIELDS = ("begin_ns", "usage_usec", "periods", "throttled", "throttled_usec",
          "thread_run_ns", "thread_wait_ns", "switches", "end_ns")
GROUP = Path("/sys/fs/cgroup")


def point():
    """Timing of the read is part of the evidence. Counters are not atomic."""
    start = monotonic_ns()
    values = dict(line.split() for line in (GROUP / "cpu.stat").read_text().splitlines())
    task = list(map(int, Path("/proc/thread-self/schedstat").read_text().split()))
    return [start, int(values["usage_usec"]), int(values["nr_periods"]),
            int(values["nr_throttled"]), int(values["throttled_usec"]), *task, monotonic_ns()]


def delta(a, b):
    if not (len(a) == len(b) == len(FIELDS)
            and all(type(v) is int and v >= 0 for v in (*a, *b))
            and 0 < a[0] <= a[-1] <= b[0] <= b[-1]
            and all(x <= y for x, y in zip(a, b))):
        raise ValueError("invalid runtime counters")
    return dict(zip(FIELDS[1:-1], (y-x for x, y in zip(a[1:-1], b[1:-1]))))


def decode(policy, actor, node, serial):
    from cpu_portfolio import digest
    from cpu_sequence import fingerprint, prompts

    batch = prompts(True)
    before = point()
    begin = monotonic_ns()
    tokens = policy.model.generate(batch, greedy=True)
    end = monotonic_ns()
    after = point()
    workload = digest((actor, (policy.version, fingerprint(policy.model),
                               batch.tolist(), tokens.tolist())))
    return dict(actor=actor, node=node, serial=serial, workload=workload,
                before=before, begin=begin, end=end, after=after,
                quota=(GROUP / "cpu.max").read_text().strip())


WIDTHS = (1, 4, 8, 8, 4, 1)


def measure(rollout):
    import ray

    results = []
    for width in WIDTHS:
        pending = []
        for _ in range(width):
            number = len(results) + len(pending)
            before = point()
            start = monotonic_ns()
            ref = rollout.runtime_probe.remote(number)
            sent = monotonic_ns()
            pending.append((ref, dict(before=before, start=start, sent=sent)))
        for ref, row in pending:
            reply = ray.get(ref, timeout=30)
            row.update(received=monotonic_ns(), after=point(), response=reply)
            results.append(row)
    return dict(driver=ray.get_runtime_context().get_node_id(), columns=list(FIELDS),
                quota=(GROUP / "cpu.max").read_text().strip(), samples=results)


def verify(report, driver, worker, manifest):
    if (report["driver"] != driver["node"] or worker["node"] == driver["node"]
            or report["quota"] != "100000 100000" or report["columns"] != list(FIELDS)
            or len(report["samples"]) != sum(WIDTHS)):
        raise ValueError("runtime placement")
    cursor = received = actor_end = 0
    rows = report["samples"]
    for width in WIDTHS:
        last_send = received
        for i in range(cursor, cursor + width):
            r = rows[i]
            w = r["response"]
            if not (w["actor"] == worker["actor"] == manifest["producer"]
                    and w["node"] == worker["node"] and w["serial"] == i
                    and w["workload"] == manifest["workload"] and w["quota"] == report["quota"]):
                raise ValueError("unexpected runtime reply")
            delta(r["before"], r["after"])
            delta(w["before"], w["after"])
            if not (last_send < r["before"][0] <= r["before"][-1] <= r["start"]
                    < r["sent"] <= rows[cursor+width-1]["sent"] <= r["received"] <= r["after"][0]
                    and received <= r["received"] and actor_end < w["before"][0]
                    and w["before"][-1] <= w["begin"] < w["end"] <= w["after"][0]):
                raise ValueError("runtime clocks")
            actor_end = w["after"][-1]
            last_send, received = r["sent"], r["after"][-1]
        cursor += width
    return dict(schema="cpu-runtime/v1", widths=list(WIDTHS), trace=report,
                release=False, requests=sum(WIDTHS)*32)
