"""Regression checks for the finite-fixture observer."""

import contextlib
import os

# Local fixture process management uses argv and the launcher contract.
import subprocess  # nosec B404
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import external
import psutil

EMIT = f"print('{{\"id\":{external.FIRST_ID}}}', flush=True)"
DELAYED_WRITER = f"import time; time.sleep(0.3); {EMIT}"
STUBBORN_CHILD = (
    "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
)


class ObserverTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.cpus = str(min(os.sched_getaffinity(0)))

    def measure(self, code, *, prepare=None, timeout=2):
        spec = {"run": [sys.executable, "-c", code]}
        if prepare:
            spec["prepare"] = [sys.executable, "-c", prepare]
        return external.measure(
            self.directory,
            spec,
            os.environ,
            external.MeasurementLimits(1, self.cpus, timeout),
        )

    def assert_child_stopped(self):
        pid = int((self.directory / "child.pid").read_text())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                    return
            except psutil.NoSuchProcess:
                return
            time.sleep(0.01)
        self.fail(f"child {pid} is still running")

    def test_rejects_wrapper_exit_with_late_duplicate_writer(self):
        code = (
            "import pathlib, subprocess, sys; "
            f"child = subprocess.Popen([sys.executable, '-c', {DELAYED_WRITER!r}]); "
            "pathlib.Path('child.pid').write_text(str(child.pid)); "
            f"{EMIT}"
        )
        result = self.measure(code)
        self.addCleanup(self.kill_child)
        self.assertEqual(result["status"], "failed")
        self.assertIn("process group", result["reason"])
        self.assert_child_stopped()
        self.assertEqual((self.directory / "ids.ndjson").read_text().count("\n"), 1)

    def test_timestamps_follow_validation_after_slow_resource_sample(self):
        def slow_usage(_process):
            time.sleep(0.25)
            return 0, 0

        with patch.object(external, "usage", slow_usage):
            result = self.measure(f"import time; time.sleep(0.12); {EMIT}")
        self.assertEqual(result["status"], "passed")
        self.assertGreaterEqual(result["first_visible_seconds"], 0.24)
        self.assertEqual(result["first_visible_seconds"], result["drain_seconds"])

    def kill_child(self):
        with contextlib.suppress(FileNotFoundError, psutil.NoSuchProcess):
            psutil.Process(int((self.directory / "child.pid").read_text())).kill()

    def child_launcher(self):
        return (
            "import pathlib, subprocess, sys, time; "
            f"child = subprocess.Popen([sys.executable, '-c', {STUBBORN_CHILD!r}]); "
            "pathlib.Path('child.pid').write_text(str(child.pid)); "
        )

    def test_prepare_timeout_stops_child_process(self):
        self.addCleanup(self.kill_child)
        with self.assertRaises(subprocess.TimeoutExpired):
            self.measure(
                EMIT, prepare=self.child_launcher() + "time.sleep(30)", timeout=0.4
            )
        self.assert_child_stopped()

    def test_prepare_success_with_remaining_child_is_rejected(self):
        self.addCleanup(self.kill_child)
        with self.assertRaisesRegex(ValueError, "prepare exited.*process group"):
            self.measure(EMIT, prepare=self.child_launcher())
        self.assert_child_stopped()
        self.assertFalse((self.directory / "ids.ndjson").exists())

    def test_invalid_output_cleans_running_process_group(self):
        self.addCleanup(self.kill_child)
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            self.measure(self.child_launcher() + f"{EMIT}; {EMIT}; time.sleep(30)")
        self.assert_child_stopped()


if __name__ == "__main__":
    unittest.main()
