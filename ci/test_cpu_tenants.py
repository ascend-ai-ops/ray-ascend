from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import unittest
from unittest.mock import patch

from cpu_harness import execute
from cpu_lease import ToolSlot
from cpu_recovery import controller, transition
from cpu_tenants import Admission, ScopedTools, accept, grants
from test_cpu_portfolio import workload


class TenantTests(unittest.TestCase):
    def setUp(self):
        self.red = grants(workload(), "red")
        self.blue = grants(workload(), "blue")
        self.actor = ScopedTools(self.red)
        self.ticket = ("red/0", 1, "first")

    def test_partition(self):
        self.assertEqual(len(self.red), 5)
        self.assertEqual(len(self.blue), 5)
        red = {tuple(row) for grant in self.red.values() for row in grant[3][2]}
        blue = {tuple(row) for grant in self.blue.values() for row in grant[3][2]}
        self.assertFalse(red & blue)
        self.assertEqual(len(red | blue), 32)
        with self.assertRaises(ValueError):
            grants(workload(), "unknown")

    def test_foreign_or_out_of_order(self):
        key = self.red["red/0", 1][0]
        self.assertIsNone(self.actor.invoke(self.ticket, self.blue["blue/0", 1][0]))
        self.assertIsNone(self.actor.invoke(("blue/0", 1, "x"), key))
        self.assertIsNone(self.actor.invoke(("red/0", True, "x"), key))
        self.assertIsNone(self.actor.invoke(("red/0", 2, "x"), self.red["red/0", 2][0]))
        self.assertEqual(len(self.actor.pending), 5)

    def test_single_use(self):
        key = self.red["red/0", 1][0]
        with patch.object(self.actor, "identity", return_value=("worker", "node")), \
                patch("cpu_tenants.time.sleep"):
            self.assertIsNotNone(self.actor.invoke(self.ticket, key))
            self.assertIsNone(self.actor.invoke(self.ticket, key))

    def test_late_work_cannot_be_credited_or_release_peer(self):
        now = [0]
        slot = ToolSlot("worker", lambda: now[0])
        ticket = slot.issue("red/0", 10)
        now[0] = 760_000_000
        trace = execute(self.red["red/0", 1][3], 1)
        with self.assertRaisesRegex(ValueError, "foreign"):
            accept(slot, self.red, ("other", ticket, trace, 0, now[0]))
        with self.assertRaisesRegex(ValueError, "duration"):
            accept(slot, self.red, ("worker", ticket, trace, 0, 1))
        self.assertEqual(slot.active, ticket)
        e = accept(slot, self.red, ("worker", ticket, trace, 0, now[0]))
        self.assertEqual((e["success"], e["status"]), (0, "expired"))
        self.assertEqual(slot.issue("red/0", 10000)[1], 2)


class AdmissionTests(unittest.TestCase):
    def test_pause_during_timeout_drains_before_retry(self):
        clock = [0]
        slot = ToolSlot("h", lambda: clock[0])
        gate = Admission(slot)
        task = "red/0"
        ticket = gate.issue(task, 10)
        clock[0] = 20_000_000
        self.assertEqual(gate.command(1, "pause"), "pause")
        self.assertEqual(gate.state, "draining")
        self.assertEqual(gate.command(1, "pause"), "duplicate")
        self.assertEqual(gate.command(2, "resume"), "blocked")
        with self.assertRaises(PermissionError):
            gate.issue("red/1", 10)
        with self.assertRaises(ValueError):
            slot.finish(ticket, "other", 4)
        self.assertEqual(gate.state, "draining")
        self.assertEqual(slot.finish(ticket, "h", 4), "expired")
        self.assertEqual(gate.state, "paused")
        with self.assertRaises(PermissionError):
            gate.issue(task, 10)
        self.assertEqual(gate.command(2, "resume"), "resume")
        self.assertEqual(gate.command(1, "pause"), "stale")
        self.assertEqual(gate.command(2, "resume"), "duplicate")
        self.assertEqual(gate.issue(task, 10)[1], 2)

    def test_management_order(self):
        gate = Admission(ToolSlot("actor"))
        for epoch in (0, -1, True, 2.0):
            with self.assertRaises(ValueError):
                gate.command(epoch, "pause")
        self.assertEqual(gate.command(2, "pause"), "gap")
        self.assertEqual(gate.command(1, "resume"), "blocked")
        self.assertEqual(gate.command(1, "pause"), "pause")
        self.assertEqual(gate.command(1, "resume"), "conflict")
        self.assertEqual(gate.state, "paused")
        self.assertEqual(gate.command(2, "resume"), "resume")
        self.assertEqual(gate.state, "open")


class RecoveryTests(unittest.TestCase):
    def test_reopen_and_competing_controllers(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "journal.db"
            self.assertEqual(controller(path, "park", "a"), 73)
            self.assertEqual(controller(path, "terminal", "b"), "foreign")
            self.assertEqual(controller(path, "resume", "a"), "blocked")
            self.assertEqual(controller(path, "terminal", "a"), "closed")
            self.assertEqual(controller(path, "terminal", "a"), "duplicate")
            self.assertEqual(controller(path, "resume", "b"), "foreign")
            with ThreadPoolExecutor(max_workers=3) as pool:
                claims = list(pool.map(lambda _: controller(path, "resume", "a"), range(3)))
            self.assertCountEqual(claims, ["granted", "spent", "spent"])
            self.assertEqual(controller(path, "terminal", "a"), "duplicate")
            with self.assertRaises(RuntimeError):
                controller(path, "park", "a")
            self.assertEqual(controller(path, "resume", "a"), "spent")

    def test_missing_or_corrupted_journal(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "journal.db"
            with self.assertRaises(sqlite3.OperationalError):
                transition(path, "resume", "a")
            self.assertFalse(path.exists())
            path.write_bytes(b"unreadable journal")
            with self.assertRaises(sqlite3.DatabaseError):
                transition(path, "terminal", "a")
