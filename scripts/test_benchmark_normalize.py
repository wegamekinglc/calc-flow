from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.benchmark_suite.legacy import (
    _baseline_pytest_files,
    _pytest_source_hashes,
    combine_blocks,
)
from scripts.benchmark_suite.normalize import (
    criterion_rows,
    pytest_rows,
    read_json,
)
from scripts.benchmark_suite.pytest_sources import ORACLE_HASHES
from scripts.benchmark_suite.report import build_report
from scripts.toolkit import fingerprint_json, git_output, sha256_file


def _oracle_block(name, descriptor, source, **helpers):
    metadata = {
        **descriptor,
        "benchmark_source_sha256": source,
        "benchmark_support_sha256": "b" * 64,
        **helpers,
    }
    for key, raw in (
        ("machine", {"cpu": "fixture"}),
        ("dependency", {"numpy": "fixture"}),
        ("workload", descriptor),
    ):
        metadata[f"{key}_identity"] = raw
        metadata[f"{key}_fingerprint"] = fingerprint_json(raw)
    return {
        name: {
            "samples": [1.0, 2.0],
            "rows": descriptor["input_rows"],
            "scope": descriptor["scope"],
            "metadata": metadata,
        }
    }


class BenchmarkNormalizeTests(unittest.TestCase):
    def test_baseline_pytest_files_use_the_sealed_revision(self):
        shared = "benchmarks/test_array_kernel.py"
        added = "benchmarks/test_stream_operators.py"
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            git_output(root, "init", "-q")
            (root / "benchmarks").mkdir()
            revisions = []
            for file in (shared, added):
                (root / file).touch()
                git_output(root, "add", "--", file)
                git_output(
                    root,
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=test@example.org",
                    "commit",
                    "-qm",
                    "Add benchmark",
                )
                revisions.append(git_output(root, "rev-parse", "HEAD"))
            old, current = (_baseline_pytest_files(root, sha) for sha in revisions)
            self.assertEqual(old, {shared})
            self.assertEqual(current, {shared, added})
            with self.assertRaises(ValueError):
                _baseline_pytest_files(root, "f" * 40)

    def test_stream_cases_are_new_only_before_the_baseline_declares_the_file(self):
        shard = {"id": "python-overhead", "family": "python", "scale": "overhead"}
        path = "benchmarks/test_stream_operators.py"
        name = f"{path}::test_stream_operator_lifecycle[overhead-expression]"
        descriptor = {
            "scenario": "expression",
            "scale": "overhead",
            "backend": "calc-flow-stream",
            "scope": "program-stream-lifecycle-to-arrow",
            "input_rows": 960,
            "output_rows": 960,
        }
        hashes = ORACLE_HASHES[path]
        helpers = {
            f"benchmark_{key}_sha256": pair[1]
            for key, pair in hashes.items()
            if key != "source"
        }
        stream = _oracle_block(name, descriptor, hashes["source"][1], **helpers)
        shared_path = "benchmarks/test_array_kernel.py"
        array = ORACLE_HASHES[shared_path]
        shared, updated = (
            _oracle_block(
                f"{shared_path}::test_backend_kernel[overhead-array_mean-numpy]",
                {
                    "scenario": "array_mean",
                    "input_rows": 1000,
                    "scope": "backend_kernel",
                },
                array["source"][side],
                benchmark_array_support_sha256=array["array_support"][side],
            )
            for side in (0, 1)
        )
        head = {**updated, **stream}
        blocks = {"baseline": [shared, shared], "candidate": [head, head]}

        old = frozenset({shared_path})
        current = frozenset({shared_path, path})
        rows = combine_blocks(shard, blocks, baseline_files=old)
        self.assertFalse(build_report(rows, []).errors)
        self.assertEqual(rows[0]["comparison"], "suite-blocks")
        self.assertEqual(rows[1]["result"]["verdict"], "new-coverage")
        self.assertEqual(rows[1]["baseline"], [])
        with self.assertRaisesRegex(ValueError, "baseline.*source"):
            combine_blocks(
                shard, {**blocks, "baseline": [head, head]}, baseline_files=old
            )
        drift = _oracle_block(
            name,
            descriptor,
            hashes["source"][1],
            **{**helpers, "benchmark_warm_stream_sha256": "d" * 64},
        )
        for files, evidence in (
            (current, blocks),
            (None, blocks),
            (old, {**blocks, "baseline": [shared, {}]}),
            (old, {**blocks, "candidate": [head, updated]}),
            (old, {**blocks, "candidate": [head, {**updated, **drift}]}),
        ):
            row = combine_blocks(shard, evidence, baseline_files=files)[1]
            self.assertEqual(row["status"], "error")
            self.assertNotIn("result", row)

    def test_missing_known_node_in_two_populated_blocks_is_not_new_coverage(self):
        shard = {"id": "python-overhead", "family": "python", "scale": "overhead"}
        path = "benchmarks/test_array_kernel.py"
        hashes = ORACLE_HASHES[path]

        def case(scenario, side):
            name = f"{path}::test_backend_kernel[overhead-{scenario}-numpy]"
            descriptor = {
                "scenario": scenario,
                "scale": "overhead",
                "backend": "numpy",
                "scope": "backend_kernel",
                "input_rows": 1000,
                "output_rows": 1 if scenario == "array_mean" else 1000,
            }
            return _oracle_block(
                name,
                descriptor,
                hashes["source"][side],
                benchmark_array_support_sha256=hashes["array_support"][side],
            )

        base = case("array_elementwise", 0)
        head = {
            **case("array_elementwise", 1),
            **case("array_mean", 1),
            **case("array_new", 1),
        }
        rows = combine_blocks(
            shard, {"baseline": [base, base], "candidate": [head, head]}
        )
        cases = {row["metadata"]["scenario"]: row for row in rows}
        self.assertEqual(cases["array_elementwise"]["comparison"], "suite-blocks")
        self.assertEqual(cases["array_new"]["result"]["verdict"], "new-coverage")
        missing = cases["array_mean"]
        self.assertEqual(missing["status"], "error")
        self.assertIn("missing", missing["error"])
        self.assertNotIn("result", missing)
        errors = build_report(rows, []).evidence_errors
        self.assertEqual(len(errors), 1)
        self.assertIn(missing["id"], errors[0])

    def test_reviewed_oracle_requires_exact_nodes_and_four_source_pairs(self):
        name = (
            "benchmarks/test_array_kernel.py::test_backend_kernel"
            "[overhead-array_mean-numpy]"
        )
        shard = {"id": "python-overhead", "family": "python", "scale": "overhead"}
        original = "792c2e0b68eec99924ad24b3ca860e6115c2ba57824e720de622dabad9702cf3"
        current = "93adbded3615ab815a20ad83e3fb9c43a1b497b7c6e7e9918adacaf9367b65f2"
        old_helper = "8899c389850ac600c1bf9c9310a28da56ed641505f3970c35f298747e0865aef"
        new_helper = "f793115e40dfb0203402608ee3281300d95c73d266f6cdb04057ff949ee2730f"
        descriptor = {
            "scenario": "array_mean",
            "scale": "overhead",
            "backend": "numpy",
            "scope": "backend_kernel",
            "input_rows": 1000,
            "output_rows": 1,
        }

        def block_for(source, helper):
            return _oracle_block(
                name, descriptor, source, benchmark_array_support_sha256=helper
            )

        base = block_for(original, old_helper)
        head = block_for(current, new_helper)
        blocks = {"baseline": [base, base], "candidate": [head, head]}
        row = combine_blocks(shard, blocks)[0]
        self.assertEqual(row["status"], "ok", row.get("error"))
        self.assertEqual(row["comparison"], "suite-blocks")
        self.assertEqual(row["metadata"]["benchmark_source_sha256"], current)
        self.assertEqual(
            row["metadata"]["oracle_source_sha256"],
            {"baseline": original, "candidate": current},
        )
        self.assertEqual(
            row["metadata"]["oracle_array_support_sha256"],
            {"baseline": old_helper, "candidate": new_helper},
        )
        for side in blocks:
            for index, block in enumerate(blocks[side]):
                for field in (
                    "benchmark_source_sha256",
                    "benchmark_array_support_sha256",
                    "benchmark_support_sha256",
                    "dependency_fingerprint",
                    "output_rows",
                ):
                    with self.subTest(side=side, index=index, field=field):
                        changed = {**block[name]["metadata"], field: "f" * 64}
                        pair = list(blocks[side])
                        pair[index] = {name: {**block[name], "metadata": changed}}
                        invalid = combine_blocks(shard, {**blocks, side: pair})[0]
                        self.assertEqual(invalid["status"], "error")
                        self.assertNotIn("result", invalid)

        unknown = name.replace("array_mean", "array_unknown")
        helper_only = block_for(original, new_helper)
        for invalid in (
            {"baseline": [head, head], "candidate": [base, base]},
            {**blocks, "baseline": [base, {}]},
            {**blocks, "baseline": [{}, {}]},
            {**blocks, "baseline": []},
            {**blocks, "candidate": [head, _oracle_block(name, descriptor, current)]},
            {**blocks, "candidate": [helper_only, helper_only]},
            {side: [{unknown: pair[0][name]}] * 2 for side, pair in blocks.items()},
        ):
            self.assertEqual(combine_blocks(shard, invalid)[0]["status"], "error")
        lifecycle = {"id": "lifecycle", "family": "lifecycle"}
        self.assertEqual(combine_blocks(lifecycle, blocks)[0]["status"], "error")

    def test_stream_oracle_change_requires_the_reviewed_release_pair(self):
        shard = {"id": "python-overhead", "family": "python", "scale": "overhead"}
        path = "benchmarks/test_stream_operators.py"
        name = f"{path}::test_stream_operator_lifecycle[overhead-cross_section]"
        source = "067565aaad2abe397a781b331ff25de43af4d58be26baad4323e383eaa5409c0"
        original = "5c54407bde1fb0835b79dc4984776e9fe63d100d12f6047f3875533b51cb49a4"
        current = "19d536e75d98c8cd8d61eff7ab2ad9abe5599c32ec02d2784b7b2d60c470ff70"
        descriptor = {
            "scenario": "cross_section",
            "scale": "overhead",
            "backend": "calc-flow-stream",
            "scope": "program-stream-lifecycle-to-arrow",
            "input_rows": 960,
            "output_rows": 960,
        }

        hashes = ORACLE_HASHES[path]

        def block(oracle, test_source=source):
            return _oracle_block(
                name,
                descriptor,
                test_source,
                benchmark_report_operator_oracles_sha256=oracle,
                benchmark_warm_stream_sha256=hashes["warm_stream"][1],
                benchmark_rolling_indicator_comparison_sha256=hashes[
                    "rolling_indicator_comparison"
                ][1],
            )

        base, head = block(original), block(current)
        blocks = {"baseline": [base, base], "candidate": [head, head]}
        row = combine_blocks(shard, blocks)[0]
        self.assertEqual(row["status"], "ok", row.get("error"))
        self.assertEqual(row["comparison"], "suite-blocks")
        self.assertEqual(
            row["metadata"]["oracle_report_operator_oracles_sha256"],
            {"baseline": original, "candidate": current},
        )
        self.assertEqual(
            row["metadata"]["oracle_source_sha256"],
            {"baseline": source, "candidate": source},
        )

        older = block(original, hashes["source"][0])
        previous = {"baseline": [older, older], "candidate": [base, base]}
        self.assertEqual(
            combine_blocks(shard, previous)[0]["comparison"], "suite-blocks"
        )
        unknown = name.replace("cross_section", "cs_winsorize")
        for invalid in (
            {"baseline": [head, head], "candidate": [base, base]},
            {**blocks, "baseline": [older, older]},
            {
                "baseline": [block(original, "d" * 64)] * 2,
                "candidate": [block(current, "d" * 64)] * 2,
            },
            {**blocks, "baseline": [base, {}]},
            {**blocks, "baseline": [{}, {}]},
            {side: [{unknown: pair[0][name]}] * 2 for side, pair in blocks.items()},
        ):
            self.assertEqual(combine_blocks(shard, invalid)[0]["status"], "error")
        lifecycle = {"id": "lifecycle", "family": "lifecycle"}
        self.assertEqual(combine_blocks(lifecycle, blocks)[0]["status"], "error")

        self._assert_oracle_drift_rejected(
            shard,
            name,
            blocks,
            "benchmark_warm_stream_sha256",
            "benchmark_rolling_indicator_comparison_sha256",
        )

    def test_oracle_helper_provenance_comes_from_the_measured_checkout(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            tests = root / "benchmarks"
            tests.mkdir()
            name = "benchmarks/test_datafusion.py::test_window_function[small]"
            (tests / "test_datafusion.py").write_text("# benchmark")
            key = "benchmark_datafusion_oracles_sha256"
            self.assertIsNone(_pytest_source_hashes(root, name)[key])
            helper = tests / "datafusion_oracles.py"
            helper.write_text("# local oracle")
            self.assertEqual(
                _pytest_source_hashes(root, name)[key], sha256_file(helper)
            )

    def test_datafusion_oracle_requires_explicit_absence_on_the_release_side(self):
        shard = {"id": "python-small", "family": "python", "scale": "small"}
        name = "benchmarks/test_datafusion.py::test_window_function[small]"
        original = "3e1ba0775fe6d81581c302fba3f3f1f59eb56e253867fd5e6703f3b610ac8451"
        current = "c3fc3b3916209146650badb4c6089c6d49571a458e7e0c94fda8fe5071884a5e"
        helper = "e88c87149c4c2d0278198f6515ceef1478865c8585d5ed417bc1a734b8492813"
        descriptor = {
            "scenario": "datafusion_window",
            "scale": "small",
            "scope": "pytest-native-boundary",
            "input_rows": 10000,
            "output_rows": 10000,
        }
        base = _oracle_block(
            name, descriptor, original, benchmark_datafusion_oracles_sha256=None
        )
        head = _oracle_block(
            name, descriptor, current, benchmark_datafusion_oracles_sha256=helper
        )
        blocks = {"baseline": [base, base], "candidate": [head, head]}
        row = combine_blocks(shard, blocks)[0]
        self.assertEqual(row["status"], "ok", row.get("error"))
        self.assertEqual(
            row["metadata"]["oracle_datafusion_oracles_sha256"],
            {"baseline": None, "candidate": helper},
        )
        for invalid in (
            _oracle_block(name, descriptor, original),
            _oracle_block(
                name, descriptor, original, benchmark_datafusion_oracles_sha256=helper
            ),
        ):
            broken = {**blocks, "baseline": [invalid, base]}
            self.assertEqual(combine_blocks(shard, broken)[0]["status"], "error")

    def test_datafusion_oracle_change_requires_the_reviewed_release_pair(self):
        shard = {"id": "python-small", "family": "python", "scale": "small"}
        name = "benchmarks/test_datafusion.py::test_window_function[small]"
        source = "c3fc3b3916209146650badb4c6089c6d49571a458e7e0c94fda8fe5071884a5e"
        original = "e88c87149c4c2d0278198f6515ceef1478865c8585d5ed417bc1a734b8492813"
        current = "de727e74eb02d31c0dd173ab7044f93cab5502d482c2529bfd3f496308db34d7"
        descriptor = {
            "scenario": "datafusion_window",
            "scale": "small",
            "scope": "pytest-native-boundary",
            "input_rows": 10000,
            "output_rows": 10000,
        }

        def block(oracle, test_source=source):
            return _oracle_block(
                name,
                descriptor,
                test_source,
                benchmark_datafusion_oracles_sha256=oracle,
            )

        base, head = block(original), block(current)
        blocks = {"baseline": [base, base], "candidate": [head, head]}
        row = combine_blocks(shard, blocks)[0]
        self.assertEqual(row["status"], "ok", row.get("error"))
        self.assertEqual(row["comparison"], "suite-blocks")
        self.assertEqual(
            row["metadata"]["oracle_datafusion_oracles_sha256"],
            {"baseline": original, "candidate": current},
        )
        self.assertEqual(
            row["metadata"]["oracle_source_sha256"],
            {"baseline": source, "candidate": source},
        )

        unknown = name.replace("window_function", "unreviewed")
        for invalid in (
            {"baseline": [head, head], "candidate": [base, base]},
            {
                "baseline": [block(original, "d" * 64)] * 2,
                "candidate": [block(current, "d" * 64)] * 2,
            },
            {**blocks, "baseline": [block(None), base]},
            {**blocks, "candidate": [head, {}]},
            {side: [{unknown: pair[0][name]}] * 2 for side, pair in blocks.items()},
        ):
            self.assertEqual(combine_blocks(shard, invalid)[0]["status"], "error")
        lifecycle = {"id": "lifecycle", "family": "lifecycle"}
        self.assertEqual(combine_blocks(lifecycle, blocks)[0]["status"], "error")

        self._assert_oracle_drift_rejected(shard, name, blocks)

    def _assert_oracle_drift_rejected(self, shard, name, blocks, *extra_fields):
        for side, pair in blocks.items():
            for index, item in enumerate(pair):
                for field in (
                    "benchmark_datafusion_oracles_sha256",
                    "benchmark_source_sha256",
                    "benchmark_report_operator_oracles_sha256",
                    *extra_fields,
                    "benchmark_unreviewed_sha256",
                    "benchmark_support_sha256",
                    "workload_fingerprint",
                    "output_rows",
                ):
                    with self.subTest(side=side, index=index, field=field):
                        changed = {**item[name]["metadata"], field: "f" * 64}
                        broken = list(pair)
                        broken[index] = {name: {**item[name], "metadata": changed}}
                        row = combine_blocks(shard, {**blocks, side: broken})[0]
                        self.assertEqual(row["status"], "error")
                        self.assertNotIn("result", row)

    def test_json_overflow_is_not_a_finite_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text('{"seconds": 1e309}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_json(path)

    def test_pytest_retains_every_case_and_saved_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pytest.json"
            path.write_text(
                json.dumps(
                    {
                        "benchmarks": [
                            {
                                "fullname": "a",
                                "stats": {"data": [1.0, 2.0], "median": 1.5},
                                "extra_info": {"input_rows": 10},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rows = pytest_rows(path)
        self.assertEqual(rows["a"]["samples"], [1.0, 2.0])
        self.assertEqual(rows["a"]["rows"], 10)

    def test_criterion_normalizes_elapsed_time_by_iterations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "case/new"
            output.mkdir(parents=True)
            (output / "benchmark.json").write_text(
                json.dumps({"full_id": "case"}), encoding="utf-8"
            )
            (output / "sample.json").write_text(
                json.dumps({"iters": [10, 20], "times": [100, 400]}), encoding="utf-8"
            )
            rows = criterion_rows(root)
        self.assertEqual(rows["case"]["samples"], [1e-8, 2e-8])

    def test_empty_criterion_results_are_not_success(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            criterion_rows(Path(directory))

    def test_dropped_legacy_case_is_a_visible_error(self):
        value = {"samples": [1.0], "rows": 10, "scope": "test", "metadata": {}}
        blocks = {"baseline": [{"case": value}] * 2, "candidate": [{}, {}]}
        rows = combine_blocks({"id": "python-small", "family": "python"}, blocks)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "error")

    def test_changed_workload_fingerprint_is_not_compared(self):
        value = {
            "samples": [1.0],
            "rows": 10,
            "scope": "test",
            "metadata": {"workload_fingerprint": "a"},
        }
        changed = {**value, "metadata": {"workload_fingerprint": "b"}}
        blocks = {
            "baseline": [{"case": value}] * 2,
            "candidate": [{"case": changed}] * 2,
        }
        rows = combine_blocks({"id": "python-small", "family": "python"}, blocks)
        self.assertEqual(rows[0]["status"], "error")

    def test_only_reviewed_rolling_diagnostics_compare_across_releases(self):
        original = "9abc1fc9a800ee545bc70c83b7c5550e0323f49eb34959b2d3f699a0d0b6fd4f"
        current = "947f95f5b2093dd36a83a2f12cbcfeff76f56b72a992cabdcb57515dc847ed9a"
        shard = {"id": "python-overhead", "family": "python"}

        helper = "ed5f917ac167a31ca29e28e31c362dd2795ab9b045db136b060ed3426bcd03f9"

        common = {
            "benchmark_symbolic_support_sha256": helper,
            "benchmark_support_sha256": "b" * 64,
            "workload_identity": {"version": 1},
            "workload_fingerprint": fingerprint_json({"version": 1}),
            "machine_identity": {"cpu": "test"},
            "machine_fingerprint": fingerprint_json({"cpu": "test"}),
            "dependency_identity": {"python": "test"},
            "dependency_fingerprint": fingerprint_json({"python": "test"}),
        }
        baseline = {**common, "benchmark_source_sha256": original}
        candidate = {**common, "benchmark_source_sha256": current}

        def compare(name, base, head, final=None):
            def block(metadata):
                return {
                    name: {
                        "samples": [1.0] * 20,
                        "rows": 990,
                        "scope": "pytest-native-boundary",
                        "metadata": metadata,
                    }
                }

            return combine_blocks(
                shard,
                {
                    "baseline": [block(base)] * 2,
                    "candidate": [block(head), block(head if final is None else final)],
                },
            )[0]

        for case in ("sma20", "dual_sma"):
            name = (
                "benchmarks/test_rolling_kernel.py::"
                + f"test_rolling_kernel_{case}[overhead]"
            )
            result = compare(name, baseline, candidate)
            self.assertEqual(result["status"], "ok", result.get("error"))
            self.assertEqual(
                result["metadata"]["rolling_explain_source_sha256"],
                {"baseline": original, "candidate": current},
            )
            for missing in (
                {"benchmark_symbolic_support_sha256"},
                {"benchmark_support_sha256"},
                {
                    "machine_identity",
                    "workload_identity",
                    "dependency_identity",
                    "benchmark_support_sha256",
                },
            ):
                left, right = (
                    {k: v for k, v in meta.items() if k not in missing}
                    for meta in (baseline, candidate)
                )
                self.assertEqual(compare(name, left, right)["status"], "error")

            for result in (
                compare(name, candidate, baseline),
                compare(name, baseline, candidate, baseline),
                compare(
                    name, baseline, {**candidate, "benchmark_support_sha256": "f" * 64}
                ),
                compare(
                    name, baseline, {**candidate, "benchmark_source_sha256": "d" * 64}
                ),
                compare(
                    name,
                    baseline,
                    {
                        **candidate,
                        "workload_identity": {"version": 2},
                        "workload_fingerprint": fingerprint_json({"version": 2}),
                    },
                ),
                compare(
                    name,
                    {**baseline, "benchmark_symbolic_support_sha256": "f" * 64},
                    {**candidate, "benchmark_symbolic_support_sha256": "f" * 64},
                ),
                compare(
                    name.replace("test_rolling_kernel.py", "test_other.py"),
                    baseline,
                    candidate,
                ),
            ):
                self.assertEqual(result["status"], "error")

    def test_reviewed_symbolic_projection_keeps_python_and_lifecycle_pairing(self):
        original = "4c4b583bbc55a1593a9427f374f6adae380e8a95ad823ffb0885fe9af3eb7380"
        current = "7001c9da8376288d8257862fbd35da0a0f2efdec17bcb3e84aaf2f2dfaba5935"
        oracle = "7e0c9810ccfc973ecf51a596a449f5735371418a563ff22f4918da1599d97215"
        helper = "ed5f917ac167a31ca29e28e31c362dd2795ab9b045db136b060ed3426bcd03f9"

        def block(name, source, symbolic_support=helper):
            metadata = {
                "benchmark_source_sha256": source,
                "benchmark_symbolic_support_sha256": symbolic_support,
                "benchmark_support_sha256": "b" * 64,
            }
            for key in ("machine", "dependency", "workload"):
                identity = {"fixture": key}
                metadata[f"{key}_identity"] = identity
                metadata[f"{key}_fingerprint"] = fingerprint_json(identity)
            return {
                name: {
                    "samples": [1.0],
                    "rows": 1,
                    "scope": "test",
                    "metadata": metadata,
                }
            }

        for family, node in (
            ("python", "test_sce08_temporal_milestone_pair[overhead]"),
            ("python", "test_table_matmul[standard-jax]"),
            ("lifecycle", "test_stream_window_checkpoint_and_recovery[standard]"),
        ):
            with self.subTest(node=node):
                name = f"benchmarks/test_symbolic_baseline.py::{node}"
                shard = {"id": family, "family": family}
                base, head = block(name, original), block(name, current)
                blocks = {"baseline": [base, base], "candidate": [head, head]}
                row = combine_blocks(shard, blocks)[0]
                self.assertEqual(row["status"], "ok", row.get("error"))
                self.assertEqual(
                    row["metadata"]["symbolic_projection_source_sha256"],
                    {"baseline": original, "candidate": current},
                )
                self.assertEqual(row["metadata"]["benchmark_source_sha256"], current)
                for unreviewed in (
                    block(name, "d" * 64),
                    block(name, current, "f" * 64),
                    base,
                ):
                    row = combine_blocks(
                        shard, {**blocks, "candidate": [head, unreviewed]}
                    )[0]
                    self.assertEqual(row["status"], "error")

                checked = block(name, oracle)
                reviewed = {"baseline": [head, head], "candidate": [checked, checked]}
                result = combine_blocks(shard, reviewed)[0]
                self.assertEqual(result["status"], "ok", result.get("error"))
                self.assertEqual(
                    result["metadata"]["oracle_source_sha256"],
                    {"baseline": current, "candidate": oracle},
                )
                # Two separate reviews never authorize a transitive transition.
                skipped = {**reviewed, "baseline": [base, base]}
                self.assertEqual(combine_blocks(shard, skipped)[0]["status"], "error")

    def test_empty_blocks_cannot_pass(self):
        with self.assertRaises(ValueError):
            combine_blocks(
                {"id": "python-small", "family": "python"},
                {"baseline": [{}, {}], "candidate": [{}, {}]},
            )


if __name__ == "__main__":
    unittest.main()
