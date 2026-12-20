"""Read-only, process-local evidence for a site Harness.

Run with python -m ray_ascend.capabilities, or call snapshot() inside a
driver or actor. Never import a backend, initialize Ray, or allocate a device.
"""

import json
import sys
from importlib import metadata

import ray_ascend

_PACKAGES = ("ray", "torch", "torch-npu", "openyuanrong-datasystem")
_REGISTRY = "ray.util.collective.backend_registry"
_RDT = "ray.experimental.rdt.util"
_ROUTES = {
    "hccl.collective": "register_hccl_collective_backend",
    "hccl.tensor": "register_hccl_tensor_transport",
    "yr.tensor": "register_yr_tensor_transport",
}


def _distribution(name: str) -> dict:
    try:
        version = metadata.version(name)
    except metadata.PackageNotFoundError:
        return {"state": "missing"}
    except Exception:
        # Metadata errors can include paths. Keep the report site-neutral.
        return {"state": "unknown"}
    if not version:
        return {"state": "unknown"}
    return {"state": "present", "version": version}


def _registration(route: str) -> str:
    # Match the process registries used by the plugin's registration APIs.
    # A missing module does not prove a backend is unavailable.
    try:
        if route == "hccl.collective":
            registry = vars(sys.modules[_REGISTRY])["_global_registry"]
            found = registry.is_registered("HCCL")
        else:
            transports = vars(sys.modules[_RDT])["transport_manager_info"]
            if not isinstance(transports, dict):
                return "unknown"
            found = route.split(".")[0].upper() in transports
    except Exception:
        return "unknown"
    if not isinstance(found, bool):
        return "unknown"
    return "registered" if found else "absent"


def snapshot() -> dict:
    """Collect evidence without attempting to change backend state.

    Returns:
        A JSON-compatible report for this process. Registry membership alone
        cannot verify the provider, a device binding, or a working data path.
    """
    commit = ray_ascend.__commit__
    return {
        "schema": "ray-ascend.capabilities/v1",
        "scope": "process",
        "plugin_version": ray_ascend.__version__,
        "plugin_commit": None if commit.startswith("{{") else commit,
        "distributions": {name: _distribution(name) for name in _PACKAGES},
        "routes": {
            route: {
                "entrypoint": entrypoint,
                "exported": callable(getattr(ray_ascend, entrypoint, None)),
                "registry_key": _registration(route),
                "execution": "unverified",
            }
            for route, entrypoint in _ROUTES.items()
        },
        "device_binding": "unverified",
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(), sort_keys=True))
