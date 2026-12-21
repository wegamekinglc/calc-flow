"""Lifecycle regressions for the standalone MySQL benchmark collector."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess  # nosec B404
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.benchmark_mysql_bounded_binlog import PLAN, ROOT, invoke, valid_admission

WORKER = """#!/usr/bin/env python3
import os
import signal
import time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(os.environ["PROBE_TEST_PID_FILE"]).write_text(str(os.getpid()))
time.sleep(60)
"""


def worker_live(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        # Reaping can remove the stat file before open or cause ESRCH during read.
        return False
    return state not in ("Z", "X")


def read_pid(path):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        if path.exists():
            value = path.read_text()
            if value:
                return int(value)
        time.sleep(0.01)
    raise AssertionError("test worker never entered its timed section")


def assert_settled(pid):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if not worker_live(pid):
            return
        time.sleep(0.01)
    raise AssertionError(f"worker {pid} survived owned-group termination")


class BoundedBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "target").mkdir(exist_ok=True)

    def worker(self, root):
        binary = root / "test-worker"
        binary.write_text(WORKER)
        binary.chmod(0o700)
        path = root / "pid"
        return binary, path

    @staticmethod
    def cleanup_fixture(path):
        value = path.read_text().strip() if path.exists() else ""
        if value and worker_live(pid := int(value)):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)

    def test_worker_exit_during_stat_read_counts_as_settled(self):
        with patch.object(Path, "read_text", side_effect=ProcessLookupError):
            assert_settled(123)

    def test_sleeping_worker_is_live(self):
        with patch.object(Path, "read_text", return_value="123 (test-worker) S"):
            self.assertTrue(worker_live(123))

    def test_worker_stat_permission_error_propagates(self):
        with (
            patch.object(Path, "read_text", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            assert_settled(123)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux groups")
    def test_timeout_kills_a_worker_that_ignores_sigterm(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
            root = Path(directory)
            binary, path = self.worker(root)
            try:
                with (
                    patch.dict(os.environ, {"PROBE_TEST_PID_FILE": str(path)}),
                    self.assertRaises(subprocess.TimeoutExpired),
                ):
                    invoke(binary, root, 1, min(os.sched_getaffinity(0)))
                assert_settled(read_pid(path))
            finally:
                self.cleanup_fixture(path)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux groups")
    def test_sigterm_unwinds_the_worker_group(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
            root = Path(directory)
            binary, path = self.worker(root)
            command = [
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; "
                "from scripts.benchmark_mysql_bounded_binlog import invoke; "
                "invoke(Path(sys.argv[1]), Path(sys.argv[2]), 30, int(sys.argv[3]))",
                str(binary),
                str(root),
                str(min(os.sched_getaffinity(0))),
            ]
            env = {**os.environ, "PROBE_TEST_PID_FILE": str(path)}
            try:
                # The child runs fixed Python test code with local fixture paths.
                with subprocess.Popen(  # nosec B603  # nosemgrep
                    command, env=env, cwd=ROOT
                ) as launcher:
                    pid = read_pid(path)
                    launcher.terminate()
                    self.assertEqual(launcher.wait(timeout=6), 128 + signal.SIGTERM)
                    assert_settled(pid)
            finally:
                self.cleanup_fixture(path)

    def test_timed_admission_requires_cached_fast_authentication(self):
        plan = json.loads(PLAN.read_text())
        sample = {
            "verified_rows": plan["rows"],
            "payload_crc32": 123,
            "decoded_limit_rejection": False,
            "decoded_bytes": 100,
            "event_bytes": 50,
            "elapsed_ns": 1000,
            "end": 100,
            "auth": "fast",
        }
        self.assertTrue(valid_admission(sample, sample, plan))
        self.assertFalse(valid_admission({**sample, "auth": "full"}, sample, plan))
        self.assertFalse(valid_admission({**sample, "auth": "immediate"}, sample, plan))
