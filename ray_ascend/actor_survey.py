"""Aggregate one bounded observation round from trusted actor RPCs."""

import time
from uuid import uuid4

from ray_ascend.capabilities import _ROUTES


class ActorSurvey:
    """Use a driver clock and fresh requests for a specific set of actors."""

    def __init__(self, actors: dict[str, str], timeout_ms: int):
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("invalid timeout")
        if not actors or not all(
            isinstance(s, str) and s.strip() for pair in actors.items() for s in pair
        ):
            raise ValueError("missing identity")
        if len(set(actors.values())) != len(actors):
            raise ValueError("duplicate actor")
        self._actors = dict(actors)
        self._requests = {role: uuid4().hex for role in actors}
        self._timeout_ms = timeout_ms
        self._start = time.monotonic_ns()

    def request(self, role: str) -> str:
        """Return the request ID to send to the enrolled actor for this role."""
        return self._requests[role]

    def summarize(self, reports: list[dict]) -> dict:
        """Reject incomplete or expired rounds and keep registration per actor."""
        if len(reports) != len(self._actors):
            raise ValueError("incomplete round")
        registrations: dict[str, dict] = {name: {} for name in _ROUTES}
        seen: set[str] = set()
        for row in reports:
            if not isinstance(row, dict):
                raise ValueError("invalid response")
            role = row.get("role")
            if (
                not isinstance(role, str)
                or role not in self._actors
                or role in seen
                or row.get("actor") != self._actors[role]
                or row.get("request") != self._requests[role]
            ):
                raise ValueError("wrong actor or observation round")
            seen.add(role)
            probe = row.get("probe")
            if (
                not isinstance(probe, dict)
                or probe.get("schema") != "ray-ascend.capabilities/v1"
                or probe.get("scope") != "process"
                or probe.get("device_binding") != "unverified"
                or not isinstance(probe.get("routes"), dict)
                or probe["routes"].keys() != _ROUTES.keys()
            ):
                raise ValueError("invalid process evidence")
            for name, entrypoint in _ROUTES.items():
                route = probe["routes"][name]
                keys = ("registered", "absent", "unknown")
                if (
                    not isinstance(route, dict)
                    or route.get("entrypoint") != entrypoint
                    or type(route.get("exported")) is not bool
                    or route.get("registry_key") not in keys
                    or route.get("execution") != "unverified"
                ):
                    raise ValueError("invalid route evidence")
                registrations[name][role] = {
                    "exported": route["exported"],
                    "registry_key": route["registry_key"],
                }

        elapsed = time.monotonic_ns() - self._start
        if not 0 <= elapsed < self._timeout_ms * 1_000_000:
            raise ValueError("expired observation round")
        return {
            "schema": "ray-ascend.actor-survey/v1",
            "actors": self._actors.copy(),
            "elapsed_ns": elapsed,
            "timeout_ms": self._timeout_ms,
            "routes": registrations,
            "device_binding": "unverified",
            "selected_backend": None,
        }
