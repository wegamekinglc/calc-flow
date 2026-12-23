from __future__ import annotations

import subprocess  # nosec B404 -- local workflow with a stub package manager
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.connectors.kafka_history import run


class KafkaHistoryBenchmarkTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "Ubuntu benchmark preparation")
    def test_package_timeout_retries_downloads_but_never_installation(self):
        workflow = (
            Path(__file__).resolve().parents[1]
            / ".github/workflows/benchmark-suite.yml"
        )
        job = workflow.read_text(encoding="utf-8").split("  kafka-history:\n", 1)[1]
        setup, _ = job.split("        run: |\n", 1)[1].split("          topic=", 1)
        for first, retry, install, expected in (
            (0, 0, 0, 0),
            (124, 0, 0, 0),
            (124, 124, 0, 124),
            (0, 0, 100, 100),
        ):
            with (
                self.subTest(first=first, retry=retry, install=install),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                sudo = root / "sudo"
                sudo.write_text(
                    """#!/bin/bash
echo "$*"
case "$*" in
  *update*) exit 0 ;;
  *--no-download*) exit "$INSTALL" ;;
esac
if [[ -e attempted ]]; then exit "$RETRY"; fi
touch attempted
exit "$FIRST"
""",
                    encoding="utf-8",
                )
                sudo.chmod(0o700)
                result = subprocess.run(  # nosec B603 -- local setup, stub sudo
                    ["/bin/bash", "-eo", "pipefail", "-s"],
                    input=textwrap.dedent(setup),
                    cwd=root,
                    env={
                        "PATH": f"{root}:/usr/bin:/bin",
                        "FIRST": str(first),
                        "RETRY": str(retry),
                        "INSTALL": str(install),
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, expected, result.stderr)
                log = root / "target/benchmark-results/kafka-history/prepare.log"
                diagnostics = log.read_text(encoding="utf-8")
                self.assertIn("kcat libcurl4-openssl-dev", diagnostics)
                self.assertEqual(
                    diagnostics.count("--download-only"), 2 if first else 1
                )
                self.assertEqual(diagnostics.count("--no-download"), 0 if retry else 1)
                if first:
                    self.assertIn("exit 124", diagnostics)

    def test_fixture_verifies_every_partition_before_producing(self):
        observations = [[], [{"existing": True}]]
        with (
            patch.object(run, "read_partition", side_effect=observations),
            patch.object(run, "kcat_call") as produce,
            self.assertRaisesRegex(ValueError, "freshly created empty topic"),
        ):
            run.prepare_fixture(["kcat"], 1)
        produce.assert_not_called()

    def _verify_sample(self, rows: str, expected: list[tuple[int, int]]) -> dict:
        def worker(_argv, target):
            (target / "rows.csv").write_text(rows, encoding="utf-8")
            (target / "usage.csv").write_text("0,0,16", encoding="utf-8")
            return '{"collect_seconds":0.1}'

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(run, "run_worker", side_effect=worker),
        ):
            target = Path(directory) / "sample"
            sample = run.run_one(["taskset", "-c", "0", "worker"], target, expected)
            output = target / "rows.csv"
            self.assertEqual(output.read_text(encoding="utf-8"), rows)
            self.assertEqual(sample["csv_sha256"], run.sha256_file(output))
            return sample

    def test_parallel_partitions_keep_the_same_verified_values(self):
        expected = [(0, 1), (0, 2), (1, 1), (1, 2)]
        for rows in ("1,1\n1,2\n0,1\n0,2\n", "1,1\n0,1\n1,2\n0,2\n"):
            with self.subTest(rows=rows):
                sample = self._verify_sample(rows, expected)
                self.assertEqual(sample["verified_rows"], 4)
                self.assertEqual(
                    sample["values_sha256"], run.fingerprint_json(expected)
                )

    def test_rejects_within_partition_reordering_and_incorrect_rows(self):
        expected = [(0, 1), (0, 2), (1, 1)]
        for fault, rows in (
            ("reordered", "0,2\n1,1\n0,1\n"),
            ("missing", "0,1\n1,1\n"),
            ("duplicate", "0,1\n0,1\n0,2\n1,1\n"),
            ("wrong partition", "0,1\n1,1\n1,2\n"),
            ("wrong offset", "0,0\n0,2\n1,1\n"),
        ):
            with (
                self.subTest(fault=fault),
                self.assertRaisesRegex(ValueError, "finite connector output differs"),
            ):
                self._verify_sample(rows, expected)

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
