from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.connectors.kafka_history import run


class KafkaHistoryBenchmarkTests(unittest.TestCase):
    def test_fixture_verifies_every_partition_before_producing(self):
        observations = [[], [{"existing": True}]]
        with (
            patch.object(run, "read_partition", side_effect=observations),
            patch.object(run, "kcat_call") as produce,
            self.assertRaisesRegex(ValueError, "freshly created empty topic"),
        ):
            run.prepare_fixture(["kcat"], 1)
        produce.assert_not_called()

    def test_worker_timeout_kills_the_entire_spawned_group(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("subprocess.Popen") as popen,
            patch("os.killpg") as kill_group,
        ):
            process = popen.return_value.__enter__.return_value
            process.pid = 451
            process.communicate.side_effect = run.subprocess.TimeoutExpired(
                ["worker"], 15
            )
            with self.assertRaises(run.subprocess.TimeoutExpired):
                run.run_one(
                    ["taskset", "-c", "0", "worker"], Path(directory) / "sample", []
                )
            self.assertTrue(popen.call_args.kwargs.get("start_new_session"))
            self.assertEqual(kill_group.call_args.args[0], process.pid)
            process.wait.assert_called()
