"""CPU-only contract tests for the read-only Harness probe."""

import json
import subprocess
import sys
import unittest
from importlib import metadata
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ray_ascend import capabilities as probe


class CapabilityTests(unittest.TestCase):
    def test_clean_process_requires_no_third_party_imports(self):
        script = """
import json, sys
from ray_ascend.capabilities import snapshot
print(json.dumps(snapshot()))
assert not {'ray', 'torch', 'torch_npu', 'yr'}.intersection(sys.modules)
"""
        output = subprocess.check_output([sys.executable, "-S", "-c", script])
        report = json.loads(output)
        self.assertEqual(report["schema"], "ray-ascend.capabilities/v1")
        self.assertEqual(report["scope"], "process")
        self.assertEqual(len(report["routes"]), 3)
        for route in report["routes"].values():
            self.assertTrue(route["exported"])
            self.assertEqual(route["registry_key"], "unknown")

    def test_partial_and_unreadable_metadata(self):
        def version(name):
            if name == "torch":
                raise OSError("/private/site")
            if name == "ray":
                return "2.55.0"
            raise metadata.PackageNotFoundError(name)

        with patch.object(metadata, "version", side_effect=version):
            report = probe.snapshot()
        packages = report["distributions"]
        self.assertEqual(packages["ray"]["version"], "2.55.0")
        self.assertEqual(packages["torch"]["state"], "unknown")
        self.assertEqual(packages["torch-npu"]["state"], "missing")
        self.assertNotIn("/private/site", json.dumps(report))

    def test_registries_are_distinct_and_do_not_prove_execution(self):
        registry = Mock()
        registry.is_registered.return_value = True
        transports = {"YR": object()}
        modules = {
            probe._REGISTRY: SimpleNamespace(_global_registry=registry),
            probe._RDT: SimpleNamespace(transport_manager_info=transports),
        }
        with patch.dict(sys.modules, modules):
            report = probe.snapshot()
        registry.is_registered.assert_called_once_with("HCCL")
        self.assertEqual(set(transports), {"YR"})
        routes = report["routes"]
        self.assertEqual(routes["hccl.collective"]["registry_key"], "registered")
        self.assertEqual(routes["hccl.tensor"]["registry_key"], "absent")
        self.assertEqual(routes["yr.tensor"]["registry_key"], "registered")
        for route in routes.values():
            self.assertEqual(route["execution"], "unverified")
        self.assertEqual(report["device_binding"], "unverified")

    def test_partial_initialization_and_api_drift(self):
        registry = Mock()
        registry.is_registered.side_effect = RuntimeError("private details")
        modules = {
            probe._REGISTRY: SimpleNamespace(_global_registry=registry),
            probe._RDT: SimpleNamespace(transport_manager_info=None),
        }
        with patch.dict(sys.modules, modules):
            report = probe.snapshot()
        self.assertNotIn("private details", json.dumps(report))
        for route in report["routes"].values():
            self.assertEqual(route["registry_key"], "unknown")

    def test_different_workers_and_missing_export(self):
        with patch.object(probe.ray_ascend, "register_yr_tensor_transport", None):
            with patch.dict(sys.modules, {probe._RDT: SimpleNamespace()}):
                first = probe.snapshot()
            other = SimpleNamespace(transport_manager_info={"HCCL": object()})
            with patch.dict(sys.modules, {probe._RDT: other}):
                second = probe.snapshot()
        self.assertFalse(first["routes"]["yr.tensor"]["exported"])
        self.assertEqual(first["routes"]["hccl.tensor"]["registry_key"], "unknown")
        state = second["routes"]["hccl.tensor"]["registry_key"]
        self.assertEqual(state, "registered")
