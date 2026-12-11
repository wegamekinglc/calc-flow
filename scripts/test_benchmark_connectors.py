"""Scheduled connector coverage, correctness and status reporting."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from scripts.benchmark_suite.catalog import CONTRACT, get_shard, shard_cases
from scripts.benchmark_suite.connector_catalog import CONNECTOR_MATRIX, ENGINES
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
