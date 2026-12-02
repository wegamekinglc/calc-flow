from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.profile_checkpoint_v4 import (
    DIRECT_CONTRACT,
    RUNNER_CONTRACT,
    paired_runner_statistics,
    paired_statistics,
    positive_float,
    positive_int,
    runner,
    validate_direct_evidence,
    validate_runner_evidence,
)


def evidence(ratios: list[float]) -> dict:
    return {
        "contract": DIRECT_CONTRACT,
        "case": "1x1-dual",
        "history_rows": 4096,
        "recorder": "absent",
        "pairs": [
            {
                "on_median_seconds": ratio,
                "off_median_seconds": 1.0,
                "dispatches_per_arm": 30,
                "output_digest": f"digest-{index}",
            }
            for index, ratio in enumerate(ratios)
        ],
    }


def arguments() -> SimpleNamespace:
    return SimpleNamespace(
        case="1x1-dual",
        history_rows=4096,
        recorder="absent",
        pairs=10,
        dispatches=30,
    )


def runner_evidence(ratios: list[float]) -> dict:
    return {
        "pairs": [
            {
                "on": {"rows_per_second": ratio},
                "off": {"rows_per_second": 1.0},
            }
            for ratio in ratios
        ],
    }


def runner_arguments() -> SimpleNamespace:
    return SimpleNamespace(
        binary=Path(sys.executable).resolve(),
        entities=64,
        batch_rows=6400,
        checkpoint_ms=100,
        seconds=5,
        rounds=2,
        pairs=10,
        warmups_per_arm_round=1,
        minimum_epochs=40,
    )


def runner_document(state_root: Path | None = None) -> dict:
    args = runner_arguments()
    epochs = list(range(1, args.minimum_epochs + 1))

    def arm(checkpointing: bool) -> dict:
        return {
            "checkpointing": checkpointing,
            "sink_rows_at_cutoff": 100,
            "seconds": args.seconds,
            "checkpoint_interval_ms": args.checkpoint_ms,
            "rows_per_second": 100 / args.seconds,
            "completed_nonterminal_epochs": len(epochs) if checkpointing else 0,
            "retained_nonterminal_epochs": epochs.copy() if checkpointing else [],
            "checkpoint_objects": len(epochs) if checkpointing else 0,
            "cleanup_completed": True,
            "status_at_cutoff": {
                "checkpoint": {
                    "last_completed_epoch": epochs[-1] if checkpointing else None,
                    "terminal": False,
                },
                "sources": {"source": {"ended": False}},
            },
        }

    return {
        "contract": RUNNER_CONTRACT,
        "executable": str(args.binary),
        "debug_assertions": False,
        "state_root": str(state_root or Path.cwd().resolve()),
        "checkpoint_interval_ms": args.checkpoint_ms,
        "seconds": args.seconds,
        "entities": args.entities,
        "batch_rows": args.batch_rows,
        "rounds": [
            {
                "round": index,
                "warmups": [
                    {"checkpointing": enabled, "arms": [arm(enabled)]}
                    for enabled in (True, False)
                ],
                "pairs": [
                    {
                        "pair": pair,
                        "order": "AB" if pair % 2 == 0 else "BA",
                        "on": arm(True),
                        "off": arm(False),
                    }
                    for pair in range(args.pairs)
                ],
            }
            for index in range(1, args.rounds + 1)
        ],
    }


def validate_runner_document(value: dict) -> None:
    validate_runner_evidence(value, runner_arguments(), Path.cwd().resolve())


class CheckpointV4DirectTests(unittest.TestCase):
    def test_paired_statistics_passes_inside_the_three_percent_gate(self):
        result = paired_statistics([evidence([1.01] * 10), evidence([1.02] * 10)], 0.03)
        self.assertEqual(result["verdict"], "passed")
        self.assertEqual(len(result["per_round"]), 2)
        self.assertAlmostEqual(result["pooled"]["on_off_median"], 0.015)

    def test_paired_statistics_fails_wholly_above_the_gate(self):
        result = paired_statistics([evidence([1.10] * 10), evidence([1.08] * 10)], 0.03)
        self.assertEqual(result["verdict"], "failed")

    def test_paired_statistics_marks_gate_crossing_inconclusive(self):
        ratios = [0.90, 1.10] * 5
        result = paired_statistics([evidence(ratios), evidence(ratios)], 0.03)
        self.assertEqual(result["verdict"], "inconclusive")

    def test_direct_validation_accepts_matching_evidence(self):
        validate_direct_evidence(evidence([1.0] * 10), arguments())

    def test_direct_validation_rejects_missing_digest(self):
        value = evidence([1.0] * 10)
        value["pairs"][0]["output_digest"] = None
        with self.assertRaisesRegex(ValueError, "digest"):
            validate_direct_evidence(value, arguments())

    def test_runner_statistics_passes_above_the_throughput_gate(self):
        result = paired_runner_statistics(
            [runner_evidence([1.0] * 10), runner_evidence([1.0] * 10)], 0.90
        )
        self.assertEqual(result["verdict"], "passed")

    def test_runner_statistics_reports_arm_percentiles_in_rows_per_second(self):
        result = paired_runner_statistics(
            [runner_evidence([0.8] * 10), runner_evidence([1.0] * 10)], 0.75
        )
        rates = result["per_round"][0]["summary"]["throughput_rows_per_second"]
        self.assertEqual(rates["on"]["p50"], 0.8)
        self.assertEqual(rates["on"]["p95"], 0.8)
        self.assertEqual(rates["off"]["p50"], 1.0)
        self.assertNotIn("baseline", result["pooled"]["summary"])

    def test_runner_statistics_fails_below_the_throughput_gate(self):
        result = paired_runner_statistics(
            [runner_evidence([0.5] * 10), runner_evidence([0.6] * 10)], 0.75
        )
        self.assertEqual(result["verdict"], "failed")

    def test_runner_statistics_marks_gate_crossing_inconclusive(self):
        ratios = [0.5, 1.0] * 5
        result = paired_runner_statistics(
            [runner_evidence(ratios), runner_evidence(ratios)], 0.75
        )
        self.assertEqual(result["verdict"], "inconclusive")

    def test_runner_validation_requires_epoch_coverage(self):
        value = runner_document()
        value["rounds"][0]["pairs"][0]["on"]["completed_nonterminal_epochs"] = 0
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate_runner_document(value)

    def test_runner_validation_rejects_off_checkpoint_objects(self):
        value = runner_document()
        value["rounds"][0]["pairs"][0]["off"]["checkpoint_objects"] = 1
        with self.assertRaisesRegex(ValueError, "objects"):
            validate_runner_document(value)

    def test_runner_validation_accepts_the_rust_multi_round_document(self):
        validate_runner_document(runner_document())

    def test_runner_validation_requires_both_rounds(self):
        value = runner_document()
        value["rounds"].pop()
        with self.assertRaisesRegex(ValueError, "round count"):
            validate_runner_document(value)

    def test_runner_validation_rejects_epochs_beyond_the_cutoff(self):
        value = runner_document()
        arm = value["rounds"][0]["pairs"][0]["on"]
        arm["retained_nonterminal_epochs"][-1] += 1
        with self.assertRaisesRegex(ValueError, "cutoff"):
            validate_runner_document(value)

    def test_runner_validation_preserves_completed_coverage_after_retention_rotates(
        self,
    ):
        value = runner_document()
        arm = value["rounds"][0]["pairs"][0]["on"]
        arm["retained_nonterminal_epochs"].pop(0)
        validate_runner_document(value)

    def test_runner_validation_rejects_a_gap_in_the_retained_suffix(self):
        value = runner_document()
        arm = value["rounds"][0]["pairs"][0]["on"]
        arm["retained_nonterminal_epochs"].remove(2)
        arm["retained_nonterminal_epochs"].append(41)
        arm["status_at_cutoff"]["checkpoint"]["last_completed_epoch"] = 41
        arm["completed_nonterminal_epochs"] = 41
        with self.assertRaisesRegex(ValueError, "retained suffix"):
            validate_runner_document(value)

    def test_runner_validation_requires_corroborating_retained_manifest(self):
        value = runner_document()
        value["rounds"][0]["pairs"][0]["on"]["retained_nonterminal_epochs"] = []
        with self.assertRaisesRegex(ValueError, "retained suffix"):
            validate_runner_document(value)

    def test_runner_validation_requires_live_nonterminal_job(self):
        value = runner_document()
        status = value["rounds"][0]["pairs"][0]["on"]["status_at_cutoff"]
        status["checkpoint"]["terminal"] = True
        with self.assertRaisesRegex(ValueError, "nonterminal"):
            validate_runner_document(value)
        status["checkpoint"]["terminal"] = False
        status["sources"]["source"]["ended"] = True
        with self.assertRaisesRegex(ValueError, "ended before cutoff"):
            validate_runner_document(value)

    def test_runner_validation_rejects_wrong_state_filesystem(self):
        with self.assertRaisesRegex(ValueError, "filesystem"):
            validate_runner_document(
                runner_document(Path.cwd().resolve() / "different")
            )

    def test_runner_validation_rejects_throughput_different_from_sink_rows(self):
        value = runner_document()
        value["rounds"][0]["pairs"][0]["on"]["rows_per_second"] += 1
        with self.assertRaisesRegex(ValueError, "throughput"):
            validate_runner_document(value)

    def test_positive_int_rejects_zero(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            positive_int("0")

    def test_positive_float_rejects_non_finite_wall_budgets(self):
        for value in ("nan", "inf"):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                positive_float(value)


class CheckpointV4RunnerProcessTests(unittest.IsolatedAsyncioTestCase):
    async def test_runner_rejects_aliasing_report_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = runner_arguments()
            args.work_dir = root / "raw"
            args.output = root / "report.md"
            args.budget_seconds = 5.0
            with (
                patch(
                    "scripts.profile_checkpoint_v4.run_runner_case",
                    return_value=runner_document(),
                ) as acquire,
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(ValueError, "distinct"),
            ):
                await runner(args)
            acquire.assert_not_awaited()
            self.assertFalse(args.output.exists())

    async def test_runner_preserves_existing_markdown_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = runner_arguments()
            args.work_dir = root / "raw"
            args.output = root / "report.json"
            args.budget_seconds = 5.0
            markdown = args.output.with_suffix(".md")
            markdown.write_text("previous report", encoding="utf-8")
            with (
                patch(
                    "scripts.profile_checkpoint_v4.run_runner_case",
                    return_value=runner_document(),
                ) as acquire,
                redirect_stdout(StringIO()),
                self.assertRaises(FileExistsError),
            ):
                await runner(args)
            acquire.assert_not_awaited()
            self.assertEqual(markdown.read_text(encoding="utf-8"), "previous report")

    async def test_runner_preserves_a_report_created_during_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = runner_arguments()
            args.work_dir = root / "raw"
            args.output = root / "report.json"
            args.budget_seconds = 5.0
            markdown = args.output.with_suffix(".md")

            async def acquire(*_):
                markdown.write_text("concurrent report", encoding="utf-8")
                return runner_document()

            with (
                patch("scripts.profile_checkpoint_v4.run_runner_case", acquire),
                self.assertRaises(FileExistsError),
            ):
                await runner(args)
            self.assertEqual(markdown.read_text(encoding="utf-8"), "concurrent report")

    async def test_runner_uses_one_child_and_reports_its_state_filesystem(self):
        state_roots = []
        spawn = asyncio.create_subprocess_exec

        async def start_child(*_, **kwargs):
            env = kwargs["env"]
            state_root = Path(env["TMPDIR"])
            state_roots.append(state_root)
            self.assertEqual(env["CALC_FLOW_CHECKPOINT_V4_RUNNER_ROUNDS"], "2")
            self.assertEqual(env["TEMP"], str(state_root))
            self.assertEqual(env["TMP"], str(state_root))
            return await spawn(
                sys.executable,
                "-c",
                "import pathlib, sys\n"
                "pathlib.Path(sys.argv[1]).write_text(sys.argv[2], encoding='utf-8')",
                env["CALC_FLOW_CHECKPOINT_V4_RUNNER_OUTPUT"],
                json.dumps(runner_document(state_root)),
                **kwargs,
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            args = runner_arguments()
            args.work_dir = root / "raw"
            args.output = root / "report.json"
            args.budget_seconds = 5.0
            with (
                patch(
                    "scripts.profile_checkpoint_v4.asyncio.create_subprocess_exec",
                    start_child,
                ),
                redirect_stdout(StringIO()),
            ):
                await runner(args)

            self.assertEqual(len(state_roots), 1)
            self.assertEqual(state_roots[0].parent, args.work_dir)
            self.assertFalse(state_roots[0].exists())
            report = json.loads(args.output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["statistics"]["per_round"]), 2)
            self.assertEqual(
                report["raw_evidence"]["path"], str(args.work_dir / "runner.json")
            )
            self.assertEqual(
                report["provenance"]["state_filesystem"]["directory"],
                str(args.work_dir),
            )

    async def test_runner_deadline_reaps_the_owned_process(self):
        processes = []
        spawn = asyncio.create_subprocess_exec

        async def start_child(*_, **kwargs):
            process = await spawn(
                sys.executable, "-c", "import time; time.sleep(30)", **kwargs
            )
            processes.append(process)
            return process

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = runner_arguments()
            args.work_dir = root / "raw"
            args.output = root / "report.json"
            args.budget_seconds = 0.25
            with (
                patch(
                    "scripts.profile_checkpoint_v4.asyncio.create_subprocess_exec",
                    start_child,
                ),
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(RuntimeError, "budget"),
            ):
                await asyncio.wait_for(runner(args), timeout=2)

            self.assertEqual(len(processes), 1)
            self.assertIsNotNone(processes[0].returncode)
            report = json.loads(args.output.read_text(encoding="utf-8"))
            self.assertIsNone(report["statistics"])
            self.assertIn("budget", report["error"])


if __name__ == "__main__":
    unittest.main()
