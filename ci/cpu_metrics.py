"""Loopback Prometheus contract for the serial CPU quota experiment."""

from http.client import HTTPConnection, HTTPException
from time import monotonic_ns

from prometheus_client import CollectorRegistry, Counter, Gauge, start_http_server
from prometheus_client.parser import text_string_to_metric_families

PAIRS = [(arm, tenant) for arm in ("burst", "alternate") for tenant in ("red", "blue")]
COUNTERS = ("charged_commands", "retry_commands", "reclaimed_leases", "interrupted_leases")
PREFIX = "ascend_ops_quota_"


def decode(text):
    """A missing series cannot be interpreted as a zero."""
    values = {}
    for metric in text_string_to_metric_families(text):
        for sample in metric.samples:
            if sample.name.endswith("_created"):
                continue
            value = sample.value
            if not 0 <= value <= 256 or int(value) != value:
                raise ValueError("invalid quota sample")
            key = sample.name, tuple(sorted(sample.labels.items()))
            if key in values:
                raise ValueError("duplicate quota sample")
            values[key] = int(value)
    try:
        active = values.pop((PREFIX + "active_leases", ()))
        rows = []
        for arm, tenant in PAIRS:
            labels = (("arm", arm), ("tenant", tenant))
            rows.append([values.pop((PREFIX + field + "_total", labels)) for field in COUNTERS])
    except KeyError as exc:
        raise ValueError("missing quota sample") from exc
    if values or active not in (0, 1):
        raise ValueError("unexpected series or active count")
    return active, rows


class QuotaMetrics:
    def __init__(self, sandbox):
        self.registry = registry = CollectorRegistry()
        self.peer = None
        gauge = Gauge(PREFIX + "active_leases", "Active serial sandbox leases", registry=registry)
        gauge.set_function(lambda: int(sandbox.active is not None))
        fields = [Counter(PREFIX + key, key.replace("_", " "), ("arm", "tenant"),
                          registry=registry) for key in COUNTERS]
        self.counters = {pair: [c.labels(*pair) for c in fields] for pair in PAIRS}
        self.frames = []
        self.errors = 0
        self.start = monotonic_ns()
        self.server, self.thread = start_http_server(0, addr="127.0.0.1", registry=registry)
        self.scrape()

    def scrape(self):
        # A bad observation invalidates the report, never the child's cleanup.
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        try:
            connection.request("GET", "/metrics")
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError("metrics unavailable")
            active, rows = decode(response.read(65536).decode("utf-8"))
            self.frames.append([monotonic_ns() - self.start, active, rows])
        except (OSError, HTTPException, ValueError, ArithmeticError):
            self.errors += 1
        finally:
            connection.close()

    def debit(self, pair, attempt):
        charged, retries, _, _ = self.counters[pair]
        charged.inc(4)
        if attempt == 2:
            retries.inc(4)

    def reclaimed(self, pair, code):
        _, _, reclaimed, interrupted = self.counters[pair]
        reclaimed.inc()
        if code != 0:
            interrupted.inc()

    def listen(self, host):
        if host is None:
            if self.peer is None:
                raise RuntimeError("peer listener already stopped")
            server, thread = self.peer
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            if thread.is_alive():
                raise RuntimeError("peer listener did not stop")
            self.peer = None
            return None
        if self.peer is not None:
            raise RuntimeError("peer listener already active")
        self.peer = start_http_server(0, addr=host, registry=self.registry)
        return self.peer[0].server_port

    def finish(self):
        try:
            if self.peer is not None:
                self.listen(None)
        finally:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(timeout=2)
        if self.thread.is_alive() or self.errors:
            raise RuntimeError("incomplete Prometheus observation")
        return dict(schema="cpu-prometheus/v1", scope="worker-loopback", frames=self.frames,
                    pairs=PAIRS, counters=COUNTERS, errors=self.errors, stopped=True)
