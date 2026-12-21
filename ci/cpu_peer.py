"""A head-side admission check against the worker's live Prometheus registry.

Only the isolated two-container synthetic trial enables this monitor.
An observation may grant one quota window. It cannot release a lease.
"""
from http.client import HTTPConnection
from time import monotonic_ns

from cpu_metrics import decode


class PeerGate:
    MAX_AGE_NS = 5_000_000_000

    def __init__(self, host, clock=monotonic_ns):
        self.host = host
        self.clock = clock
        self.start = clock()
        self.permit = None
        self.recovering = 0
        self.frames = []
        self.decisions = []
        self.windows = 0

    def observe(self, port, reference):
        self.permit = None
        begin = self.clock()
        connection = HTTPConnection(self.host, port, timeout=2)
        try:
            connection.request("GET", "/metrics")
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError("unexpected metrics response")
            active, rows = decode(response.read(65536).decode("utf-8"))
        except ConnectionRefusedError:
            self.frames.append([self.clock() - self.start, None, None])
            self.recovering = 2
            self.decisions.append("hold")
            return
        finally:
            connection.close()
        now = self.clock()
        if (active or [active, rows] != reference or not 0 <= now - begin < self.MAX_AGE_NS
                or sum(row[0] for row in rows) != 32 * self.windows
                or sum(row[2] for row in rows) != 8 * self.windows):
            raise ValueError("stale, busy or disputed quota evidence")
        self.frames.append([now - self.start, active, rows])
        self.recovering = max(0, self.recovering - 1)
        if not self.recovering:
            self.permit = begin
        self.decisions.append("allow" if self.permit is not None else "hold")

    def admit(self):
        permit, self.permit = self.permit, None
        if permit is None or not 0 <= self.clock() - permit < self.MAX_AGE_NS:
            raise PermissionError("no fresh peer observation")
        self.windows += 1

    def expect_hold(self):
        try:
            self.admit()
        except PermissionError:
            return
        raise RuntimeError("new window admitted despite monitoring gap")

    def report(self, observer, node, actor, local):
        indexes = [0, 2, 4, 6, 8, None, 8, 8, 10, 12, 14, 16, None]
        decisions = ["allow"] * 5 + ["hold", "hold"] + ["allow"] * 5 + ["hold"]
        if (observer == node or self.windows != 8 or self.decisions != decisions
                or len(self.frames) != len(indexes) or len(local) != 17):
            raise ValueError("invalid observer, coverage or admission decisions")
        prior = 0
        for frame, i in zip(self.frames, indexes):
            expected = local[i][1:] if i is not None else [None, None]
            if frame[0] <= prior or frame[1:] != expected:
                raise ValueError("peer and local samples differ")
            prior = frame[0]
        return dict(schema="cpu-peer-monitor/v1", scope="head-to-worker", observer=observer,
                    node=node, actor=actor, frames=self.frames, decisions=self.decisions,
                    windows=self.windows, stopped=True)


def monitored_windows(harness, executor, compare):
    """Sample outside the timed work. Keep all eight dispatch budgets unchanged."""
    import os
    import ray

    def call(method, *args):
        return ray.get(method.remote(*args), timeout=10)

    actor, node = call(harness.identity)
    observer = ray.get_runtime_context().get_node_id()
    addresses = {n["NodeID"]: n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]}
    host = os.environ["CPU_TRIAL_WORKER_IP"]
    if actor != executor or addresses[node] != host or addresses[observer] == host:
        raise ValueError("unexpected metrics target")
    gate = PeerGate(host)

    def start(*args):
        gate.admit()
        return call(harness.open_window, *args)

    def finish():
        nonlocal port
        result = call(harness.close_window)
        reference = call(harness.monitor_reference)
        gate.observe(port, reference)
        if gate.windows == 4:
            # Stop only the peer listener. The local registry must keep all counts.
            call(harness.peer_listener, None)
            gate.observe(port, reference)
            gate.expect_hold()
            port = call(harness.peer_listener, host)
            gate.observe(port, reference)
            gate.expect_hold()
            gate.observe(port, reference)
        return result

    call(harness.start_monitor)
    try:
        port = call(harness.peer_listener, host)
        gate.observe(port, call(harness.monitor_reference))
        result = compare(start, finish)
    finally:
        local = call(harness.stop_monitor)
    # Require a refused TCP connection, not a transient timeout or a zero reading.
    gate.observe(port, None)
    gate.expect_hold()
    return result, local, gate.report(observer, node, actor, local["frames"])
