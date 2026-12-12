"""Scheduled connector cancellation must settle descendants across sessions."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.benchmark_suite.connector_catalog import ASSETS
from scripts.benchmark_suite.connectors import connector_command, cpu_budget

HAS_PSUTIL = importlib.util.find_spec("psutil") is not None
DETACHED = """
import signal, socket, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    Path(sys.argv[1]).write_text(str(listener.getsockname()[1]))
    time.sleep(30)
"""
LAUNCH = """
import subprocess, sys, time
subprocess.Popen(
    [sys.executable, "-c", sys.argv[1], sys.argv[2]], start_new_session=True
)
from pathlib import Path
while not Path(sys.argv[2]).exists():
    time.sleep(0.02)
if sys.argv[3] == "wait":
    time.sleep(30)
"""


@unittest.skipUnless(
    sys.platform == "linux" and HAS_PSUTIL, "requires Linux and psutil"
)
class ConnectorCleanupTests(unittest.IsolatedAsyncioTestCase):
    def test_cleanup_failure_reports_remaining_owned_pid(self):
        from benchmarks.connectors import owned

        stderr = io.StringIO()
        with (
            patch.object(owned, "remaining", return_value=[SimpleNamespace(pid=4321)]),
            patch.object(owned, "drain"),
            patch.object(owned, "has_children", return_value=True),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(owned.finish(None, None, 15), 125)
        self.assertIn(
            "cleanup incomplete; remaining owned PIDs: [4321]", stderr.getvalue()
        )

    async def test_outer_timeout_reaps_detached_session_and_releases_port(self):
        with tempfile.TemporaryDirectory() as directory, socket.socket() as unrelated:
            path = Path(directory)
            unrelated.bind(("127.0.0.1", 0))
            unrelated.listen()
            ready, log = path / "ready", path / "run.log"
            argv = [sys.executable, "-c", LAUNCH, DETACHED, str(ready), "wait"]
            with self.assertRaises(TimeoutError):
                await connector_command(argv, log, timeout=1.5)
            self.assertIn("connector cleanup complete", log.read_text())
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", int(ready.read_text())))
            self.assertTrue(
                unrelated.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
            )

    async def test_successful_launcher_with_detached_child_is_failed_and_cleaned(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            ready, log = path / "ready", path / "run.log"
            argv = [sys.executable, "-c", LAUNCH, DETACHED, str(ready), "exit"]
            with self.assertRaisesRegex(RuntimeError, "command exited 1"):
                await connector_command(argv, log, timeout=15)
            self.assertIn("left descendants", log.read_text())
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", int(ready.read_text())))

    async def test_caller_cancellation_waits_for_all_owned_children(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            ready, log = path / "ready", path / "run.log"
            argv = [sys.executable, "-c", LAUNCH, DETACHED, str(ready), "wait"]
            task = asyncio.create_task(connector_command(argv, log))
            try:
                async with asyncio.timeout(10):
                    while not ready.exists():
                        await asyncio.sleep(0.02)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertIn("connector cleanup complete", log.read_text())
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", int(ready.read_text())))


@unittest.skipUnless(
    sys.platform == "linux" and os.getenv("CONNECTOR_KAFKA_CLEANUP_TEST") == "1",
    "opt in with the real Kafka benchmark dependencies",
)
class KafkaCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_prefill_and_observation_timeout_allow_same_port_reruns(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            shim = path / "pause-benchmark"
            shim.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$1" == "$TEST_PAUSE_MODE" ]]; then\n'
                '    touch "$TEST_PAUSE_MARKER"\n'
                '    kill -STOP "$$"\n'
                "fi\n"
                'exec "$TEST_REAL_BENCHMARK" "$@"\n'
            )
            shim.chmod(0o700)
            for stage in ("produce", "verify"):
                with self.subTest(stage=stage):
                    await self.cancel_stage(path, shim, stage)
                    output = path / f"after-{stage}"
                    await connector_command(
                        self.argv(output), path / f"after-{stage}.log"
                    )
                    [result] = json.loads((output / "results.json").read_text())
                    self.assertTrue(result["passed"])
                    self.assertEqual(result["verified_prefixes"], [10] * 24)
                    self.assertEqual(result["verified_unique"], 240)
                    self.assertEqual(result["verified_duplicates"], 0)
                    print(
                        f"{stage}: same-port Kafka rerun verified 240 IDs"
                        ", zero duplicates"
                    )

    async def cancel_stage(self, path, shim, stage):
        marker = path / f"{stage}.ready"
        output, log = path / stage, path / f"{stage}.log"
        readiness = [marker]
        if stage == "verify":
            readiness.append(output / "kafka-final-calcflow-usage.csv")
        with patch.dict(
            os.environ,
            CALC_FLOW_BENCH_BIN=str(shim),
            TEST_REAL_BENCHMARK=os.environ["CALC_FLOW_BENCH_BIN"],
            TEST_PAUSE_MODE=stage,
            TEST_PAUSE_MARKER=str(marker),
        ):
            task = asyncio.create_task(connector_command(self.argv(output), log))
            try:
                async with asyncio.timeout(60):
                    while not all(file.exists() for file in readiness):
                        if task.done():
                            await task
                            self.fail(f"Kafka exited before {stage}")
                        await asyncio.sleep(0.05)
                with self.assertRaises(TimeoutError):
                    await asyncio.wait_for(task, timeout=0.2)
            finally:
                if not task.done():
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
        self.assertIn("connector cleanup complete", log.read_text())
        for port in (29392, 29393):
            with socket.socket() as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", port))

    @staticmethod
    def argv(output):
        argv = [
            sys.executable,
            str(ASSETS / "run.py"),
            "kafka",
            "--engines",
            "calcflow",
            "--rows",
            "240",
            "--output",
            str(output),
            "--timeout",
            "45",
        ]
        for role, mask in cpu_budget().items():
            argv.extend((f"--{role}-cpu", mask))
        return argv


if __name__ == "__main__":
    unittest.main()
