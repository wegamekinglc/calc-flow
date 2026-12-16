"""Scheduled connector coverage, correctness and status reporting."""

from __future__ import annotations

import asyncio
import hashlib
import io
import subprocess  # nosec B404  # Linux installer and loopback fixture
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, patch

from scripts.benchmark_suite.catalog import CONTRACT, get_shard, shard_cases
from scripts.benchmark_suite.connector_catalog import ASSETS, CONNECTOR_MATRIX, ENGINES
from scripts.benchmark_suite.connectors import measure_connectors, verified_seconds
from scripts.benchmark_suite.provenance import harness_sha256
from scripts.benchmark_suite.report import build_report
from scripts.benchmark_suite.validation import validate_fragment

SHA = "a" * 40
SHARD = get_shard("connectors")
CASES = {case["id"]: case for case in shard_cases(SHARD)}
KAFKA = CASES["connectors/kafka/calcflow"]


def kafka_sample() -> dict:
    return {
        "configuration": {
            "checkout": SHA,
            "parameters": {
                "rows": 24_000,
                "engines": "calcflow",
                "scenario": "kafka",
                "window_seconds": 0,
            },
        },
        "result": {
            "engine": "calcflow",
            "passed": True,
            "verified_unique": 24_000,
            "verified_duplicates": 0,
            "verified_prefixes": [1000] * 24,
            "drain_seconds": 2.0,
        },
    }


@unittest.skipUnless(sys.platform == "linux", "Linux connector installer")
class ConnectorInstallerTests(unittest.TestCase):
    def _install(self, *, bad_checksum=False, always_partial=False, ranges=True):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "tools").mkdir()
        (root / "tools/kafka.tgz").write_bytes(b"stale")
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode="w:gz") as archive:
            archive.addfile(tarfile.TarInfo("kafka-test/bin/kafka-topics.sh"))
        payload = output.getvalue()
        checksum = "0" * 64 if bad_checksum else hashlib.sha256(payload).hexdigest()
        chunk = 1 if always_partial else (len(payload) + 1) // 2
        offsets = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                start = int(self.headers.get("Range", "bytes=0-")[6:-1])
                offsets.append(start)
                if not ranges:
                    start = 0
                self.send_response(206 if start else 200)
                if start:
                    self.send_header(
                        "Content-Range",
                        f"bytes {start}-{len(payload) - 1}/{len(payload)}",
                    )
                self.send_header("Content-Length", str(len(payload) - start))
                self.end_headers()
                end = start + chunk if always_partial or len(offsets) == 1 else None
                self.wfile.write(payload[start:end])

            def log_message(self, *args):
                pass

        # Run the installer functions with just the loopback Kafka fixture.
        script = (ASSETS / "install-scheduled-tools.sh").read_text(encoding="utf-8")
        setup, _ = script.split("\ninstall_archive kafka ", 1)
        setup += "\nsleep() { :; }\n"
        setup += 'install_archive kafka "$3" "$4" KAFKA_HOME kafka-test'
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                result = subprocess.run(  # nosec B603  # local installer and fixture
                    [
                        "/bin/bash",
                        "-c",
                        setup,
                        "installer",
                        "tools",
                        "env",
                        f"http://127.0.0.1:{server.server_port}/kafka.tgz",
                        checksum,
                    ],
                    cwd=root,
                    env={"PATH": "/usr/bin:/bin"},
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(result.returncode, 0, result.stderr)
        return root, offsets, chunk

    def test_interrupted_kafka_download_resumes_before_verified_extraction(self):
        root, offsets, chunk = self._install()
        self.assertEqual(offsets, [0, chunk])
        home = root / "tools/kafka/kafka-test"
        self.assertTrue((home / "bin/kafka-topics.sh").is_file())
        self.assertEqual((root / "env").read_text(), f"KAFKA_HOME={home}\n")

    def test_invalid_resumed_archive_is_not_extracted(self):
        root, offsets, chunk = self._install(bad_checksum=True)
        self.assertEqual(offsets, [0, chunk])
        self.assertFalse((root / "tools/kafka").exists())
        self.assertFalse((root / "env").exists())

    def test_incomplete_download_stops_after_four_attempts(self):
        root, offsets, _ = self._install(always_partial=True)
        self.assertEqual(offsets, [0, 1, 2, 3])
        self.assertFalse((root / "tools/kafka").exists())
        self.assertFalse((root / "env").exists())

    def test_ignored_range_restarts_the_download(self):
        root, offsets, chunk = self._install(ranges=False)
        self.assertEqual(offsets, [0, chunk, 0])
        self.assertIn("KAFKA_HOME=", (root / "env").read_text())


class ConnectorBenchmarks(unittest.TestCase):
    def test_catalog_includes_every_scenario_and_engine(self):
        self.assertEqual(
            set(CASES),
            {
                f"connectors/{scenario}/{engine}"
                for scenario in CONNECTOR_MATRIX["scenarios"]
                for engine in ENGINES
            },
        )

    def test_only_verified_runs_supply_timing(self):
        sample = kafka_sample()
        self.assertEqual(verified_seconds(sample, KAFKA, SHA), 2.0)
        sample["result"]["verified_duplicates"] = 1
        with self.assertRaisesRegex(ValueError, "fixture correctness"):
            verified_seconds(sample, KAFKA, SHA)

    def test_blocked_and_unsupported_do_not_look_passed(self):
        cases = [
            KAFKA,
            CASES["connectors/mysql-cdc/calcflow"],
            CASES["connectors/postgres-cdc/risingwave"],
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "scripts.benchmark_suite.connectors.deployment_gap",
                return_value=("blocked", "Missing runtime"),
            ),
            patch(
                "scripts.benchmark_suite.connectors._sample", new_callable=AsyncMock
            ) as sample,
        ):
            results = asyncio.run(measure_connectors(cases, Path(directory), SHA))
        sample.assert_not_awaited()
        self.assertEqual(
            [case["status"] for case in results], ["blocked", "unsupported", "blocked"]
        )
        self.assertTrue(all("candidate" not in case for case in results))
        report = build_report(results, [])
        self.assertEqual(report.errors, ["connectors/kafka/calcflow: Missing runtime"])
        self.assertIn("unsupported", report.markdown)

    def test_summary_rejects_fabricated_or_incomplete_measurements(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "scripts.benchmark_suite.connectors.deployment_gap", return_value=None
            ),
            patch(
                "scripts.benchmark_suite.connectors._sample",
                new_callable=AsyncMock,
                return_value=kafka_sample(),
            ),
        ):
            measured = asyncio.run(measure_connectors([KAFKA], Path(directory), SHA))
        cases = [
            measured[0]
            if case == KAFKA
            else {**case, "status": "error", "error": "test"}
            for case in CASES.values()
        ]
        report = {
            "contract": CONTRACT,
            "harness_sha256": harness_sha256(),
            "shard": SHARD,
            "connector_base": SHA,
            "connector_head": SHA,
            "cases": cases,
            "errors": [],
        }
        validate_fragment(report, SHA, SHA)
        measured[0]["candidate"] = [[1.0], [2.0]]
        with self.assertRaisesRegex(ValueError, "original drain evidence"):
            validate_fragment(report, SHA, SHA)


if __name__ == "__main__":
    unittest.main()
