from __future__ import annotations

import json
import math
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.benchmark_suite import catalog
from scripts.benchmark_suite.aggregate import _provenance
from scripts.benchmark_suite.catalog import (
    ROW_SCALES,
    baseline_case_ids,
    engine_cases,
    shards,
)
from scripts.benchmark_suite.legacy import _fingerprint_problem, combine_blocks
from scripts.benchmark_suite.report import (
    build_report,
    comparison,
    render_report,
    validate_shards,
)


def measured_case(**changes):
    return {
        "id": "engines/100/calc-flow-sql/sma20",
        "family": "engines",
        "backend": "calc-flow-sql",
        "scenario": "sma20",
        "rows": 100,
        "scope": "execute-to-arrow",
        "status": "ok",
        "baseline": [[1.0] * 10, [1.0] * 10],
        "candidate": [[1.01] * 10, [1.01] * 10],
        "comparison": "interleaved",
        "correctness": True,
        **changes,
    }


def cross_section_case(base_peak: int = 200, candidate_peak: int = 200) -> dict:
    def samples(peak: int) -> list[dict]:
        return [
            {
                "seconds": 1.0,
                "source_batches": 1,
                "rss_before_bytes": 128 << 20,
                "rss_peak_bytes": peak << 20,
                "correctness": {
                    "passed": True,
                    "rows": 1_280_000,
                    "output_sha256": (
                        "508bdf938fad6ddef2d6829fef88ef549209c5b475fb97f8d142056ae2663570"
                    ),
                },
            }
            for _ in range(10)
        ]

    return measured_case(
        id="cross-section-order/1280000/disordered",
        family="cross-section-order",
        backend="calc-flow-stream",
        scenario="cs_mean",
        scope="prepared-arrow-to-drained-arrow-v1",
        rows=1_280_000,
        ordering="disordered",
        candidate=[[1.0] * 10 for _ in range(2)],
        evidence=[
            {
                "samples": {
                    "baseline": samples(base_peak),
                    "candidate": samples(candidate_peak),
                }
            }
            for _ in range(2)
        ],
    )


class BenchmarkSuiteTests(unittest.TestCase):
    def test_default_stream_batch_does_not_relabel_historical_acceptance(self):
        from scripts.benchmark_suite.issue406_acceptance import acceptance_inventory

        self.assertEqual(catalog.BATCH_ROWS, 1_000_000)
        runtime = [
            case
            for case in acceptance_inventory()
            if case.workload in {"join_sealed", "join_retained", "asof"}
            and case.row != 7
        ]
        self.assertTrue(runtime)
        self.assertEqual({case.batch_rows for case in runtime}, {64_000})
        source = Path(__file__).resolve().parents[1]
        original = (source / "scripts/benchmark_suite/catalog.py").read_text()
        with TemporaryDirectory() as directory:
            baseline = Path(directory)
            path = baseline / "scripts/benchmark_suite/catalog.py"
            path.parent.mkdir(parents=True)
            path.write_text(
                original.replace("BATCH_ROWS = 1_000_000", "BATCH_ROWS = 64_000")
                .replace(
                    catalog.STREAM_SCOPE, "ready-enqueue-to-arrow/bounded-feeds-v6"
                )
                .replace(
                    catalog.INTERVAL_SCOPE,
                    "ready-enqueue-to-arrow/retained-interval-v1",
                )
            )
            ids = baseline_case_ids(baseline, {"family": "engines"})
            self._assert_default_stream_case_comparisons(ids)

    def _assert_default_stream_case_comparisons(self, ids):
        for case in engine_cases(1_000_000):
            if case["backend"] == "calc-flow-stream" and not case.get("variant"):
                self.assertEqual(catalog.comparison_kind(case, ids), "new")
            elif case["backend"] == "calc-flow-sql":
                self.assertEqual(catalog.comparison_kind(case, ids), "interleaved")

    def test_asof_e2e_report_requires_complete_validated_inventory(self):
        from scripts.benchmark_suite.asof_e2e import asof_e2e_rows

        sample = {
            "seconds": 0.1,
            "output_rows": 100_000,
            "allocation_total_bytes": 1024,
            "allocation_peak_bytes": 512,
            "allocation_count": 10,
            "evicted_right_rows": 100_000,
            "retained_right_rows": 0,
            "validated_all_rows": True,
        }
        report = {
            "schema": "calc-flow.asof-e2e.v1",
            "scope": "operator-admission-settlement",
            "cases": [
                {
                    "name": name,
                    "rows": 100_000,
                    "oracle": sample,
                    "samples": [sample] * 20,
                }
                for name in (
                    "admit_settle_100k",
                    "eviction_ticks",
                    "out_of_order_within_watermark",
                    "composite_key",
                )
            ],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "asof-e2e.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            rows = asof_e2e_rows(path)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows["stream_asof_e2e/admit_settle_100k"]["rows"], 100_000)
            report["cases"][1]["oracle"] = {**sample, "evicted_right_rows": 0}
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid ASOF e2e observation"):
                asof_e2e_rows(path)
            report["cases"][1]["oracle"] = sample
            report["cases"].pop()
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete ASOF e2e inventory"):
                asof_e2e_rows(path)

    def test_documented_tables_align_full_cell_separator_widths(self):
        root = Path(__file__).resolve().parents[1]
        documents = {
            "docs/benchmark-suite.md": (0, 1, 2),
            "benchmarks/README.md": (0,),
        }
        for name, indexes in documents.items():
            blocks = (root / name).read_text(encoding="utf-8").split("\n\n")
            tables = [block for block in blocks if block.startswith("|")]
            for index in indexes:
                with self.subTest(document=name, table=index):
                    self._assert_aligned_table(tables[index])

    def _assert_aligned_table(self, text):
        rows = [line.split("|")[1:-1] for line in text.splitlines()]
        widths = [len(cell) for cell in rows[0]]
        self.assertEqual(rows[1], ["-" * width for width in widths])
        for row in rows:
            self.assertEqual([len(cell) for cell in row], widths)

    def test_engine_matrix_covers_every_decade_and_requested_library(self):
        cases = engine_cases()
        self.assertEqual({c["rows"] for c in cases}, {10**n for n in range(1, 8)})
        self.assertEqual(
            {c["backend"] for c in cases},
            {
                "calc-flow-stream-1t",
                "calc-flow-stream",
                "calc-flow-sql-1t",
                "calc-flow-sql",
                "datafusion",
                "polars",
                "polars-1t",
                "ta-lib",
                "finance-python",
            },
        )
        for scenario in (
            "average",
            "argmax64",
            "argmax256",
            "unique64",
            "cs_mean",
        ):
            with self.subTest(scenario=scenario):
                self.assertIn(
                    f"engines/10000000/calc-flow-stream/{scenario}",
                    {case["id"] for case in cases},
                )
        self.assertIn(
            "engines/10000000/finance-python/argmax256",
            {case["id"] for case in cases},
        )
        self.assertIn(
            "engines/10000000/calc-flow-stream/asof_join",
            {case["id"] for case in cases},
        )
        self.assertIn(
            "engines/10000000/calc-flow-stream/window_sum",
            {case["id"] for case in cases},
        )
        for scenario in ("window_sum", "asof_join"):
            self.assertIn(
                f"engines/10000/calc-flow-stream/{scenario}",
                {case["id"] for case in cases},
            )
            self.assertIn(
                f"engines/100000/calc-flow-stream/{scenario}",
                {case["id"] for case in cases},
            )
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        self.assertTrue(all(c["rows"] > 0 for c in cases))

    def test_polars_thread_references_cover_identical_workloads_and_scales(self):
        cases = engine_cases()
        references = {
            backend: {
                (case["rows"], case["scenario"])
                for case in cases
                if case["backend"] == backend
            }
            for backend in ("polars", "polars-1t")
        }
        self.assertTrue(references["polars-1t"])
        self.assertEqual(references["polars"], references["polars-1t"])

    def test_calc_flow_thread_references_cover_1t_and_4t(self):
        cases = engine_cases()
        references = {
            backend: {
                (case["rows"], case["scenario"])
                for case in cases
                if case["backend"] == backend
            }
            for backend in (
                "calc-flow-sql-1t",
                "calc-flow-sql",
                "calc-flow-stream-1t",
                "calc-flow-stream",
            )
        }
        self.assertTrue(all(references.values()))
        expected = next(iter(references.values()))
        self.assertTrue(all(reference == expected for reference in references.values()))
        for backend, expected in (
            ("calc-flow-sql-1t", 1),
            ("calc-flow-sql", 4),
            ("calc-flow-stream-1t", 1),
            ("calc-flow-stream", 4),
            ("datafusion", 4),
        ):
            case = next(case for case in cases if case["backend"] == backend)
            with self.subTest(backend=backend, threads=expected):
                self.assertEqual(catalog.worker_thread_count(case), expected)
        self.assertEqual(catalog.THREADS, 4)
        self.assertEqual(catalog.polars_thread_count({"backend": "polars"}), 4)
        self.assertEqual(catalog.polars_thread_count({"backend": "polars-1t"}), 1)
        self.assertEqual(
            catalog.polars_thread_count({"backend": "calc-flow-stream"}), 4
        )
        warm = catalog.warm_cases(1_000_000)[0]
        self.assertEqual(catalog.worker_thread_count(warm), 4)

    def test_calc_flow_evidence_uses_variant_thread_counts(self):
        from scripts.benchmark_suite.validation import _validate_evidence

        release = {"native_sha256": "a" * 64}
        for backend, threads in (
            ("calc-flow-sql-1t", 1),
            ("calc-flow-sql", 4),
            ("calc-flow-stream-1t", 1),
            ("calc-flow-stream", 4),
            ("datafusion", 4),
        ):
            row = measured_case(
                backend=backend,
                comparison="external",
                baseline=[],
                candidate=[[0.01] * 10] * 2,
            )
            row["evidence"] = [
                {
                    "environment": {
                        "polars_threads": 4,
                        "polars_engine": "streaming",
                        "tokio_worker_threads": str(threads),
                    },
                    "samples": {
                        "candidate": [
                            {"seconds": 0.01, "correctness": {"passed": True}}
                        ]
                        * 10
                    },
                    "completion": {"candidate": {"state": "completed"}},
                    "native_sha256": {"candidate": release["native_sha256"]},
                }
                for _ in range(2)
            ]
            with self.subTest(backend=backend, threads=threads):
                _validate_evidence(row, {"candidate": release})
                bad = deepcopy(row)
                for evidence in bad["evidence"]:
                    evidence["environment"]["tokio_worker_threads"] = (
                        "4" if threads == 1 else "1"
                    )
                with self.assertRaisesRegex(ValueError, "thread"):
                    _validate_evidence(bad, {"candidate": release})

    def test_cross_library_table_distinguishes_polars_thread_counts(self):
        report = render_report(
            [
                measured_case(
                    id=f"engines/100/{backend}/join",
                    backend=backend,
                    scenario="join",
                    comparison="external",
                    baseline=[],
                    candidate=[[seconds] * 10] * 2,
                )
                for backend, seconds in (("polars", 0.002), ("polars-1t", 0.001))
            ],
            [],
        )
        table = report.split("## Cross-library comparison")[1]
        self.assertIn("Polars (4T)", table)
        self.assertIn("Polars (1T)", table)
        join = next(line for line in table.splitlines() if "| join " in line)
        self.assertIn("2.000000", join)
        self.assertIn("1.000000", join)

    def test_cross_library_table_separates_calc_flow_thread_counts(self):
        report = render_report(
            [
                measured_case(
                    id=f"engines/100/{backend}/join",
                    backend=backend,
                    scenario="join",
                    comparison="external",
                    baseline=[],
                    candidate=[[seconds] * 10] * 2,
                )
                for backend, seconds in (
                    ("calc-flow-stream-1t", 0.001),
                    ("calc-flow-stream", 0.002),
                    ("calc-flow-sql-1t", 0.003),
                    ("calc-flow-sql", 0.004),
                    ("polars", 0.005),
                    ("polars-1t", 0.006),
                )
            ],
            [],
        )
        table = report.split("## Cross-library comparison")[1]
        for heading in (
            "Native stream (ready, 1T)",
            "Native stream (ready, 4T)",
            "Calc Flow SQL (1T)",
            "Calc Flow SQL (4T)",
            "DataFusion (4T)",
            "Polars (4T)",
            "Polars (1T)",
        ):
            self.assertIn(heading, table)
        self.assertNotIn("Polars (32T)", table)

    def test_single_thread_reference_evidence_rejects_mislabeled_thread_pools(self):
        from scripts.benchmark_suite.validation import _validate_evidence

        release = {"native_sha256": "a" * 64}
        row = measured_case(
            backend="polars-1t",
            comparison="external",
            baseline=[],
            candidate=[[0.01] * 10] * 2,
        )
        row["evidence"] = [
            {
                "environment": {
                    "polars_threads": 1,
                    "polars_engine": "streaming",
                    "tokio_worker_threads": "4",
                },
                "samples": {
                    "candidate": [{"seconds": 0.01, "correctness": {"passed": True}}]
                    * 10
                },
                "completion": {"candidate": {"state": "completed"}},
                "native_sha256": {"candidate": release["native_sha256"]},
            }
            for _ in range(2)
        ]
        _validate_evidence(row, {"candidate": release})
        for engine in (None, "auto", "in-memory"):
            bad = deepcopy(row)
            for evidence in bad["evidence"]:
                evidence["environment"]["polars_engine"] = engine
            with (
                self.subTest(engine=engine),
                self.assertRaisesRegex(ValueError, "Polars.*engine"),
            ):
                _validate_evidence(bad, {"candidate": release})
        for backend, polars_threads in (("polars-1t", 4), ("polars", 1)):
            bad = deepcopy(row)
            bad["backend"] = backend
            for evidence in bad["evidence"]:
                evidence["environment"]["polars_threads"] = polars_threads
            with (
                self.subTest(backend=backend),
                self.assertRaisesRegex(ValueError, "thread"),
            ):
                _validate_evidence(bad, {"candidate": release})

    def test_reopened_stream_cases_cover_all_row_scales(self):
        for scenario in ("join", "asof_join", "window_sum"):
            with self.subTest(scenario=scenario):
                actual = {
                    case["id"]
                    for case in engine_cases()
                    if case["backend"] == "calc-flow-stream"
                    and case["scenario"] == scenario
                    and not case.get("variant")
                }
                self.assertEqual(
                    actual,
                    {
                        f"engines/{size}/calc-flow-stream/{scenario}"
                        for size in ROW_SCALES
                    },
                )

    def test_documented_shard_counts_match_catalog(self):
        root = Path(__file__).resolve().parents[1]
        count = len(shards())
        for path, marker in (
            ("benchmarks/README.md", f"{count}-shard"),
            ("docs/benchmark-suite.md", f"{count} shards"),
        ):
            with self.subTest(path=path):
                self.assertIn(marker, (root / path).read_text(encoding="utf-8"))

    def test_shards_include_nightly_scale_and_keep_all_families(self):
        matrix = shards()
        self.assertEqual(
            {s["scale"] for s in matrix if s["family"] == "python"},
            {"overhead", "small", "standard", "nightly"},
        )
        self.assertTrue(
            {"python", "engines", "warm", "rust", "lifecycle"}
            <= {s["family"] for s in matrix}
        )
        self.assertEqual(len(matrix), len({s["id"] for s in matrix}))
        self.assertEqual(len(matrix), 23)
        self.assertEqual(catalog.get_shard("connectors")["family"], "connectors")

    def test_cross_section_order_shard_keeps_two_fixed_paired_cases(self):
        shard = catalog.get_shard("cross-section-order")
        cases = catalog.shard_cases(shard)
        self.assertEqual(len(cases), 2)
        self.assertEqual(
            {case["ordering"] for case in cases}, {"canonical", "disordered"}
        )
        self.assertEqual({case["rows"] for case in cases}, {1_280_000})
        self.assertEqual(
            {case["scope"] for case in cases}, {"prepared-arrow-to-drained-arrow-v1"}
        )
        self.assertTrue(
            all(
                catalog.comparison_kind(case, frozenset()) == "interleaved"
                for case in cases
            )
        )

    def test_cross_section_peak_rss_regression_blocks_even_with_flat_time(self):
        case = cross_section_case(candidate_peak=220)
        result = comparison(case)
        self.assertEqual(result["verdict"], "no-confirmed-regression")
        self.assertEqual(result["rss"]["verdict"], "regression")
        report = build_report([case], [])
        self.assertEqual(report.regressions, [f"{case['id']} (peak RSS)"])
        self.assertIn("Cross-section peak RSS", report.markdown)
        self.assertFalse(report.evidence_errors)

    def test_cross_section_growth_cap_blocks_even_with_flat_paired_rss(self):
        case = cross_section_case(base_peak=400, candidate_peak=400)
        self.assertEqual(comparison(case)["rss"]["verdict"], "no-confirmed-regression")
        report = build_report([case], [])
        self.assertFalse(report.regressions)
        self.assertFalse(report.evidence_errors)
        self.assertRegex(report.errors[0], "execution RSS growth.*256 MiB")

    def test_cross_section_rejects_invalid_sample_evidence(self):
        for key, invalid in (("rss_peak_bytes", True), ("source_batches", 2)):
            with self.subTest(key=key):
                case = cross_section_case()
                case["evidence"][1]["samples"]["candidate"][0][key] = invalid
                self.assertTrue(build_report([case], []).evidence_errors)

    def test_cross_section_compares_live_output_digests_across_wheels(self):
        case = cross_section_case()
        for round_ in case["evidence"]:
            for samples in round_["samples"].values():
                for sample in samples:
                    sample["correctness"]["output_sha256"] = "b" * 64
        self.assertFalse(build_report([case], []).errors)
        sample = case["evidence"][1]["samples"]["candidate"][0]
        sample["correctness"]["output_sha256"] = "c" * 64
        self.assertRegex(
            build_report([case], []).evidence_errors[0], "output digests differ"
        )

    def test_report_operators_extend_one_bounded_third_party_shard(self):
        shard = catalog.get_shard("report-operators-64000")
        cells = catalog.shard_cases(shard)
        identifiers = set()
        matrices: dict[str, set[str]] = {}
        for case in cells:
            self.assertEqual(
                (case["rows"], case["entities"], case["chunk_ticks"]), (64_000, 64, 100)
            )
            identifiers.add(case["id"])
            matrices.setdefault(case["backend"], set()).add(case["scenario"])
        self.assertEqual(len(cells), len(identifiers))
        self.assertEqual(len(cells), 180)
        self.assertEqual(
            set(matrices), {"calc-flow-batch", "calc-flow-stream", "finance-python"}
        )
        batch = matrices["calc-flow-batch"]
        self.assertEqual(len(batch), 61)
        self.assertEqual(matrices["calc-flow-stream"], batch)
        self.assertEqual(
            matrices["finance-python"], batch - {"rsi20", "cs_demean", "cs_winsorize"}
        )
        self.assertTrue(identifiers.isdisjoint(case["id"] for case in engine_cases()))

    def test_report_operator_table_keeps_unsupported_finance_cells_explicit(self):
        shard = catalog.get_shard("report-operators-64000")
        cases = [
            measured_case(
                **case,
                baseline=[],
                comparison=catalog.comparison_kind(case, frozenset()),
            )
            for case in catalog.shard_cases(shard)
        ]
        markdown = render_report(cases, [])
        operator_table = markdown.split("## Report operator comparison", 1)[1]
        rows = [row for row in operator_table.splitlines() if row.startswith("|")]
        self.assertEqual(len(rows), 63)
        unsupported = [row for row in rows if "unsupported" in row]
        self.assertEqual(
            {row.split("|")[1].strip() for row in unsupported},
            {"rsi20", "cs_demean", "cs_winsorize"},
        )
        self.assertNotIn("missing", operator_table)

    def test_report_operator_baseline_tracks_each_native_scope(self):
        shard = catalog.get_shard("report-operators-64000")
        cases = catalog.shard_cases(shard)
        native_ids = {
            case["id"] for case in cases if case["backend"].startswith("calc-flow")
        }
        source = (
            Path(__file__).resolve().parents[1] / "benchmarks/report_operator_cases.py"
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(baseline_case_ids(root, shard), frozenset())
            baseline = root / "benchmarks" / source.name
            baseline.parent.mkdir()
            declaration = source.read_text(encoding="utf-8")
            baseline.write_text(declaration, encoding="utf-8")
            self.assertEqual(baseline_case_ids(root, shard), native_ids)
            baseline.write_text(
                declaration.replace('    "cs_winsorize",', ""), encoding="utf-8"
            )
            self.assertEqual(
                baseline_case_ids(root, shard),
                {key for key in native_ids if not key.endswith("/cs_winsorize")},
            )
            baseline.write_text(
                declaration.replace(
                    "ready-enqueue-to-arrow/report-operator-v1", "older-stream-scope"
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                baseline_case_ids(root, shard),
                {case["id"] for case in cases if case["backend"] == "calc-flow-batch"},
            )

    def test_incomplete_report_operator_inventory_keeps_pairs(self):
        shard = catalog.get_shard("report-operators-64000")
        cases = catalog.shard_cases(shard)
        source = (
            Path(__file__).resolve().parents[1] / "benchmarks/report_operator_cases.py"
        )
        original = source.read_text(encoding="utf-8")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "benchmarks" / source.name
            baseline.parent.mkdir()
            for invalid in (
                original.replace(
                    'WORKLOAD_CONTRACT = "report-operators-complete-ticks-v1"', ""
                ),
                original.replace(
                    "SCHEDULED_ROWS = 64_000", "SCHEDULED_ROWS = rows_from_config()"
                ),
                original.replace("SCHEDULED_ENTITIES = 64", "SCHEDULED_ENTITIES = 0"),
                original.replace(
                    "SCHEDULED_CHUNK_TICKS = 100", 'SCHEDULED_CHUNK_TICKS = "100"'
                ),
                original.replace(
                    'BATCH_SCOPE = "native-expression-execute-to-arrow/'
                    'report-operator-v1"',
                    "BATCH_SCOPE = None",
                ),
                original.replace(
                    'STREAM_SCOPE = "ready-enqueue-to-arrow/report-operator-v1"',
                    'STREAM_SCOPE = ""',
                ),
                original + "\n(",
            ):
                with self.subTest(invalid=invalid[-70:]):
                    baseline.write_text(invalid, encoding="utf-8")
                    ids = baseline_case_ids(root, shard)
                    self.assertIsNone(ids)
                    self.assertEqual(
                        catalog.comparison_kind(cases[0], ids), "interleaved"
                    )
            baseline.write_bytes(b"\xff")
            self.assertIsNone(baseline_case_ids(root, shard))
            baseline.unlink()
            baseline.mkdir()
            self.assertIsNone(baseline_case_ids(root, shard))
            baseline.rmdir()
            baseline.write_text(
                original.replace(
                    "SCHEDULED_CHUNK_TICKS = 100", "SCHEDULED_CHUNK_TICKS = 64"
                ),
                encoding="utf-8",
            )
            self.assertEqual(baseline_case_ids(root, shard), frozenset())

    def test_native_throughput_matrix_excludes_runner_startup(self):
        cases = [
            c
            for c in engine_cases()
            if c["backend"] == "calc-flow-stream"
            and c.get("workload") != "checkpoint-duration"
        ]
        self.assertEqual(
            {c["scope"] for c in cases},
            {catalog.STREAM_SCOPE, catalog.INTERVAL_SCOPE, catalog.SMALL_BATCH_SCOPE},
        )

    def test_changed_stream_scope_is_new_coverage_without_disabling_sql_pairs(self):
        source = Path(__file__).resolve().parents[1]
        original = (source / "scripts/benchmark_suite/catalog.py").read_text()
        for scope in (
            "interleaved-inputs-v4",
            "interleaved-inputs-v5",
            "bounded-feeds-v6",
            "bounded-feeds-v7",
        ):
            with self.subTest(scope=scope), TemporaryDirectory() as directory:
                base = Path(directory)
                path = base / "scripts/benchmark_suite/catalog.py"
                path.parent.mkdir(parents=True)
                path.write_text(
                    original.replace(
                        catalog.STREAM_SCOPE, f"ready-enqueue-to-arrow/{scope}"
                    )
                )
                ids = baseline_case_ids(base, {"family": "engines"})
                for case in engine_cases(100):
                    if case["backend"] == "calc-flow-stream":
                        expected = (
                            "new"
                            if case["scope"] == catalog.STREAM_SCOPE
                            and f"ready-enqueue-to-arrow/{scope}"
                            != catalog.STREAM_SCOPE
                            else "interleaved"
                        )
                        self.assertEqual(catalog.comparison_kind(case, ids), expected)
                    elif case["backend"] == "calc-flow-sql":
                        self.assertEqual(
                            catalog.comparison_kind(case, ids), "interleaved"
                        )

    def test_finance_matrix_declares_its_pandas_output_boundary(self):
        cases = [c for c in engine_cases() if c["backend"] == "finance-python"]
        self.assertEqual({c["scope"] for c in cases}, {"pandas-transform-to-numpy"})

    def test_baseline_case_ids_match_the_real_catalog(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(
            baseline_case_ids(root, {"family": "engines"}),
            frozenset(case["id"] for case in engine_cases()),
        )
        self.assertEqual(
            baseline_case_ids(root, {"family": "warm"}),
            frozenset(
                case["id"]
                for history in catalog.ROW_SCALES
                for case in catalog.warm_cases(history)
            ),
        )

    def test_prechange_catalog_marks_only_new_calc_flow_thread_variants_as_new(self):
        original = (
            Path(__file__).resolve().parents[1] / "scripts/benchmark_suite/catalog.py"
        ).read_text()
        original = original.replace('    "calc-flow-sql-1t": SQL_CASES,\n', "").replace(
            '    "calc-flow-stream-1t": STREAM_CASES,\n', ""
        )
        with TemporaryDirectory() as directory:
            baseline = Path(directory)
            path = baseline / "scripts/benchmark_suite/catalog.py"
            path.parent.mkdir(parents=True)
            path.write_text(original)
            ids = baseline_case_ids(baseline, {"family": "engines"})
            self.assertEqual(len(ids), 591)
            for case in engine_cases():
                expected = (
                    "new"
                    if case["backend"] in ("calc-flow-sql-1t", "calc-flow-stream-1t")
                    else "interleaved"
                    if case["backend"].startswith("calc-flow")
                    else "external"
                )
                with self.subTest(case=case["id"], expected=expected):
                    self.assertEqual(catalog.comparison_kind(case, ids), expected)

    def test_baseline_case_ids_fail_closed_without_declarative_constants(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            catalog_path = base / "scripts/benchmark_suite/catalog.py"
            catalog_path.parent.mkdir(parents=True)
            catalog_path.write_text("ROW_SCALES = computed_at_runtime()\n")
            self.assertIsNone(baseline_case_ids(base, {"family": "engines"}))
            self.assertIsNone(baseline_case_ids(None, {"family": "engines"}))

    def test_historical_caps_preserve_pairing_and_reopened_coverage(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            path = base / "scripts/benchmark_suite/catalog.py"
            path.parent.mkdir(parents=True)
            path.write_text(
                "ROW_SCALES = ('10000', '100000', '1000000')\n"
                "SQL_CASES = ('projection',)\n"
                "ROLLING_CASES = ('sma20',)\n"
                "STREAM_CASES = ('join', 'asof_join', 'window_sum')\n"
                "STREAM_JOIN_MAX_ROWS = 100_000\n"
                "STREAM_ASOF_MAX_ROWS = 10_000\n"
                "STREAM_WINDOW_MAX_ROWS = 10_000\n"
                f"STREAM_SCOPE = {catalog.STREAM_SCOPE!r}\n"
            )
            ids = baseline_case_ids(base, {"family": "engines"})
            self.assertIsNotNone(ids)
            for scenario, limit in (
                ("join", 100_000),
                ("asof_join", 10_000),
                ("window_sum", 10_000),
            ):
                with self.subTest(scenario=scenario):
                    case = {
                        "id": f"engines/{limit}/calc-flow-stream/{scenario}",
                        "backend": "calc-flow-stream",
                    }
                    self.assertEqual(catalog.comparison_kind(case, ids), "interleaved")
                    reopened = {
                        **case,
                        "id": f"engines/{limit * 10}/calc-flow-stream/{scenario}",
                    }
                    self.assertEqual(catalog.comparison_kind(reopened, ids), "new")

    def test_baseline_case_ids_fail_closed_on_malformed_required_constants(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            catalog_path = base / "scripts/benchmark_suite/catalog.py"
            catalog_path.parent.mkdir(parents=True)
            # A required constant that parses to a non-tuple (here: an int)
            # must fail closed to full gating, never reach tuple iteration.
            catalog_path.write_text(
                "ROW_SCALES = ('10',)\nSQL_CASES = 1\n"
                "ROLLING_CASES = ('sma20',)\n"
                "STREAM_JOIN_MAX_ROWS = 100_000\n"
            )
            self.assertIsNone(baseline_case_ids(base, {"family": "engines"}))

    def test_new_candidate_benchmarks_are_new_coverage_not_errors(self):
        def block(names):
            return {
                name: {
                    "samples": [1.0],
                    "rows": 10,
                    "scope": "native-sql-paired-boundary",
                    "metadata": {
                        f"{name}_fingerprint": "f" * 64
                        for name in ("machine", "dependency", "workload")
                    },
                }
                for name in names
            }

        shared = "sql_datafusion_performance/sma_20/calc_flow"
        added = "sql_datafusion_performance/filter/calc_flow"
        blocks = {
            "baseline": [block([shared]), block([shared])],
            "candidate": [block([shared, added]), block([shared, added])],
        }
        rows = combine_blocks({"id": "rust", "family": "rust"}, blocks)
        by_scenario = {row["scenario"]: row for row in rows}
        self.assertEqual(by_scenario[added]["status"], "ok")
        self.assertEqual(by_scenario[added]["result"]["verdict"], "new-coverage")
        self.assertEqual(by_scenario[added]["baseline"], [])
        self.assertEqual(by_scenario[shared]["status"], "ok")
        self.assertNotEqual(by_scenario[shared]["result"]["verdict"], "new-coverage")

    def test_removed_benchmarks_still_fail_the_confirmation_blocks(self):
        def block(names):
            return {
                name: {
                    "samples": [1.0],
                    "rows": 10,
                    "scope": "native-sql-paired-boundary",
                    "metadata": {
                        f"{name}_fingerprint": "f" * 64
                        for name in ("machine", "dependency", "workload")
                    },
                }
                for name in names
            }

        shared = "sql_datafusion_performance/sma_20/calc_flow"
        removed = "sql_datafusion_performance/old_workload/calc_flow"
        blocks = {
            "baseline": [block([shared, removed]), block([shared, removed])],
            "candidate": [block([shared]), block([shared])],
        }
        rows = combine_blocks({"id": "rust", "family": "rust"}, blocks)
        removed_row = next(row for row in rows if row["scenario"] == removed)
        self.assertEqual(removed_row["status"], "error")

    def test_regression_requires_both_confirmation_rounds(self):
        failed = comparison(measured_case(candidate=[[1.1] * 10] * 2))
        self.assertEqual(failed["verdict"], "regression")
        noisy = comparison(measured_case(candidate=[[1.1] * 10, [1.0] * 10]))
        self.assertEqual(noisy["verdict"], "inconclusive")

    def test_paired_changes_keep_common_mode_host_drift(self):
        baseline = list(range(1, 11))
        candidate = [value * 1.1 for value in baseline]
        row = measured_case(baseline=[baseline] * 2, candidate=[candidate] * 2)
        original = deepcopy(row)
        result = comparison(row)
        self.assertEqual(row, original)
        self.assertEqual(result["verdict"], "regression")
        self.assertAlmostEqual(result["round_changes"][0], 10)
        self.assertAlmostEqual(result["round_intervals"][0]["low"], 10)
        unpaired = comparison({**row, "candidate": [candidate[::-1]] * 2})
        self.assertEqual(unpaired["verdict"], "inconclusive")

    def test_minimum_outlier_is_diagnostic_not_a_regression(self):
        result = comparison(measured_case(baseline=[[0.5, *([1.0] * 9)]] * 2))
        self.assertEqual(result["verdict"], "no-confirmed-regression")
        self.assertGreater(result["round_min_changes"][0], 100)
        self.assertAlmostEqual(result["round_changes"][0], 1)

    def test_round_interval_uses_conservative_exact_order_statistics(self):
        candidate = [1 + value / 100 for value in range(10)]
        result = comparison(measured_case(candidate=[candidate] * 2))
        interval = result["round_intervals"][0]
        self.assertAlmostEqual(result["round_changes"][0], 4.5)
        self.assertAlmostEqual(interval["low"], 1)
        self.assertAlmostEqual(interval["high"], 8)
        self.assertEqual(interval["coverage"], 1 - 22 / 1024)
        self.assertGreaterEqual(interval["coverage"], 0.95)
        self.assertEqual(result["verdict"], "inconclusive")

    def test_confidence_confirmed_improvement_is_distinct(self):
        self.assertEqual(
            comparison(measured_case(candidate=[[0.9] * 10] * 2))["verdict"],
            "improved",
        )

    def test_interval_rank_tracks_the_sample_count(self):
        candidate = [1 + value / 100 for value in range(20)]
        result = comparison(
            measured_case(baseline=[[1.0] * 20] * 2, candidate=[candidate] * 2)
        )
        interval = result["round_intervals"][0]
        self.assertAlmostEqual(interval["low"], 5)
        self.assertAlmostEqual(interval["high"], 14)
        self.assertEqual(interval["coverage"], 1 - 43400 / 1048576)

    def test_nonfinite_paired_statistics_fail_even_when_not_the_minimum(self):
        for candidate in ([1e308, *([1.0] * 9)], [1e306] * 10):
            with (
                self.subTest(candidate=candidate),
                self.assertRaisesRegex(ValueError, "nonfinite"),
            ):
                comparison(measured_case(candidate=[candidate] * 2))

    def test_report_exposes_worker_peak_rss(self):
        report = render_report(
            [
                measured_case(
                    evidence=[
                        {
                            "samples": {
                                "baseline": [{"process_peak_rss_bytes": 128 << 20}],
                                "candidate": [{"process_peak_rss_bytes": 256 << 20}],
                            }
                        }
                    ]
                )
            ],
            [],
        )
        self.assertIn("Base peak RSS MiB", report)
        self.assertIn("Head peak RSS MiB", report)
        self.assertIn("128.00", report)
        self.assertIn("256.00", report)

    def test_process_rss_trend_requires_complete_repeated_growth(self):
        def evidence(peak):
            return {
                "samples": {
                    "baseline": [{"process_peak_rss_bytes": 100 << 20}] * 10,
                    "candidate": [{"process_peak_rss_bytes": peak << 20}] * 10,
                }
            }

        for peaks, label in [
            ((110, 120), "repeated growth (+10.00%, +20.00%)"),
            ((110, 105), "mixed (+10.00%, +5.00%)"),
            ((95, 90), "within threshold (-5.00%, -10.00%)"),
        ]:
            with self.subTest(peaks=peaks):
                case = measured_case(evidence=[evidence(peak) for peak in peaks])
                report = build_report([case], [])
                self.assertIn("Process peak RSS trend", report.markdown)
                self.assertIn("higher RSS for memory", report.markdown)
                self.assertIn(label, report.markdown)
                self.assertEqual(report.errors, [])

        case = measured_case(evidence=[evidence(120), evidence(115)])
        case["candidate"] = [[1.15] * 10] * 2
        report = build_report([case], [])
        self.assertEqual(report.regressions, [case["id"]])
        self.assertIn("repeated growth", report.markdown)
        for invalid in [None, False, 0, -1, "120", 1.5]:
            with self.subTest(invalid=invalid):
                case["evidence"][1]["samples"]["candidate"][0] = {
                    "process_peak_rss_bytes": invalid
                }
                self.assertIn("incomplete RSS", render_report([case], []))

        for evidence_rows in [
            None,
            [evidence(120)],
            [evidence(120), None],
            [evidence(120), {"samples": {}}],
        ]:
            case = measured_case(evidence=evidence_rows)
            self.assertIn("incomplete RSS", render_report([case], []))
        case = measured_case(evidence=[evidence(120), evidence(110)])
        case["evidence"][0]["samples"]["candidate"].append({})
        self.assertIn("incomplete RSS", render_report([case], []))
        case["comparison"] = "suite-blocks"
        self.assertIn("unpaired", render_report([case], []))

    def test_report_exposes_batch_rows_and_worker_environment(self):
        report = render_report([measured_case(batch_rows=64_000)], [])
        self.assertIn("N=100, B=64,000", report)

        provenance = _provenance(
            [
                {
                    "shard": {"id": "engines/100", "family": "engines"},
                    "environment": {
                        "python": "3.13.1",
                        "numpy": "2.0.0",
                        "pyarrow": "20.0.0",
                        "packages": {"datafusion": "56.0.0", "polars": "1.2.3"},
                        "tokio_worker_threads": "4",
                        "polars_threads": 4,
                    },
                }
            ],
            "base",
            "head",
        )
        self.assertIn("## Worker environments", provenance)
        self.assertIn("datafusion 56.0.0", provenance)
        self.assertIn("Python", provenance)
        self.assertIn("Tokio 4", provenance)

    def test_report_shows_paired_uncertainty_and_original_minima(self):
        report = render_report([measured_case()], [])
        self.assertIn("Paired median [CI]", report)
        self.assertIn("Round min changes", report)
        self.assertIn("+1.00% [+1.00%, +1.00%]", report)
        self.assertIn("97.85%", report)

    def test_report_header_states_the_baseline_below_the_title(self):
        baseline = f"release calc-flow-python-v2026.10.13 (`{'d' * 40}`)"
        lines = render_report([measured_case()], [], baseline=baseline).splitlines()
        self.assertEqual(
            lines[:4],
            ["# Complete benchmark results", "", f"Baseline: {baseline}", ""],
        )
        self.assertTrue(lines[4].startswith("1 result rows; positive changes mean"))
        shard = render_report([measured_case()], []).splitlines()
        self.assertTrue(shard[2].startswith("1 result rows; positive changes mean"))
        self.assertNotIn("Baseline:", "\n".join(shard))

    def test_report_header_notes_a_distinct_rust_shard_baseline(self):
        baseline = f"release calc-flow-python-v2026.10.13 (`{'d' * 40}`)"
        rust = f"first parent (`{'c' * 40}`)"
        lines = render_report(
            [measured_case()], [], baseline=baseline, rust_baseline=rust
        ).splitlines()
        self.assertEqual(
            lines[:6],
            [
                "# Complete benchmark results",
                "",
                f"Baseline: {baseline}",
                "",
                f"Rust and cross-section order baseline: {rust}",
                "",
            ],
        )
        self.assertTrue(lines[6].startswith("1 result rows; positive changes mean"))
        without_rust = render_report(
            [measured_case()], [], baseline=baseline
        ).splitlines()
        self.assertNotIn(
            "Rust and cross-section order baseline:", "\n".join(without_rust)
        )

    def test_hosted_warm_samples_do_not_confirm_minimum_only_slowdowns(self):
        # Unmodified seconds from run 33980036723, head 7d79fed, identical native
        # hashes on both sides. Preserve all pairs, not only the winning minima.
        fixtures = [
            (
                [
                    [
                        0.000834632,
                        0.000611983,
                        0.000601026,
                        0.000614776,
                        0.000655702,
                        0.000688851,
                        0.000687474,
                        0.000708615,
                        0.000625392,
                        0.00066844,
                    ],
                    [
                        0.000801208,
                        0.000590956,
                        0.000552128,
                        0.000591861,
                        0.000542284,
                        0.000628185,
                        0.00069511,
                        0.000619403,
                        0.000654415,
                        0.000663018,
                    ],
                ],
                [
                    [
                        0.000637691,
                        0.000641491,
                        0.000692922,
                        0.000665302,
                        0.000686693,
                        0.000666188,
                        0.000693614,
                        0.000652211,
                        0.000736917,
                        0.000736933,
                    ],
                    [
                        0.000616804,
                        0.000669563,
                        0.000684765,
                        0.000612393,
                        0.000729195,
                        0.000576464,
                        0.000639198,
                        0.000651511,
                        0.000744228,
                        0.000695181,
                    ],
                ],
            ),
            (
                [
                    [
                        0.000828516,
                        0.00077526,
                        0.000655489,
                        0.000533343,
                        0.000589528,
                        0.000575238,
                        0.000575045,
                        0.000664482,
                        0.000615912,
                        0.00064654,
                    ],
                    [
                        0.000887266,
                        0.000653964,
                        0.000662931,
                        0.000627284,
                        0.000628888,
                        0.000658046,
                        0.000617793,
                        0.000676106,
                        0.000542814,
                        0.000677755,
                    ],
                ],
                [
                    [
                        0.000677313,
                        0.000673748,
                        0.000725492,
                        0.000663151,
                        0.000660619,
                        0.000576434,
                        0.000615753,
                        0.000630328,
                        0.00065082,
                        0.000650959,
                    ],
                    [
                        0.000679059,
                        0.000617977,
                        0.000711817,
                        0.000619823,
                        0.000655059,
                        0.000661222,
                        0.000599594,
                        0.0006466,
                        0.000630907,
                        0.00058105,
                    ],
                ],
            ),
            (
                [
                    [
                        0.000863417,
                        0.000745512,
                        0.000651253,
                        0.000595508,
                        0.000702348,
                        0.000683986,
                        0.000647896,
                        0.000672762,
                        0.000676189,
                        0.000642566,
                    ],
                    [
                        0.000893984,
                        0.000608563,
                        0.000790922,
                        0.000665388,
                        0.000633459,
                        0.000677041,
                        0.000627818,
                        0.000640973,
                        0.000699562,
                        0.000699582,
                    ],
                ],
                [
                    [
                        0.000731642,
                        0.000684454,
                        0.000737015,
                        0.000710169,
                        0.000693902,
                        0.00070393,
                        0.000672272,
                        0.000626987,
                        0.000680566,
                        0.000669206,
                    ],
                    [
                        0.000654498,
                        0.000639361,
                        0.000831487,
                        0.000640963,
                        0.000739317,
                        0.000662564,
                        0.000688511,
                        0.000688502,
                        0.000651984,
                        0.000728068,
                    ],
                ],
            ),
        ]
        for baseline, candidate in fixtures:
            with self.subTest(baseline=baseline[0][0]):
                result = comparison(
                    measured_case(baseline=baseline, candidate=candidate)
                )
                self.assertEqual(result["verdict"], "inconclusive")
                self.assertTrue(all(value > 5 for value in result["round_min_changes"]))

    def test_external_comparison_is_not_a_version_regression(self):
        row = measured_case(backend="ta-lib", baseline=[], comparison="external")
        self.assertEqual(comparison(row)["verdict"], "external-reference")

    def test_cases_absent_from_the_baseline_catalog_are_new_coverage(self):
        row = measured_case(
            id="engines/10000/calc-flow-stream/group_by", comparison="new", baseline=[]
        )
        self.assertEqual(comparison(row)["verdict"], "new-coverage")

    def test_comparison_kind_follows_the_baseline_catalog_membership(self):
        from scripts.benchmark_suite.catalog import comparison_kind

        case = measured_case(id="engines/10000/calc-flow-stream/group_by")
        known = frozenset({"engines/10000/calc-flow-stream/group_by"})
        self.assertEqual(comparison_kind(case, known), "interleaved")
        self.assertEqual(comparison_kind(case, frozenset()), "new")
        self.assertEqual(comparison_kind(case, None), "interleaved")
        external = measured_case(backend="ta-lib")
        self.assertEqual(comparison_kind(external, known), "external")

    def test_exact_threshold_is_not_a_roundoff_regression(self):
        result = comparison(measured_case(candidate=[[1.05] * 10] * 2))
        self.assertEqual(result["verdict"], "no-confirmed-regression")

    def test_overflowed_derived_statistics_fail_closed(self):
        for base, head in ((1e-300, 1e300), (1.0, 1e308)):
            with self.subTest(base=base, head=head), self.assertRaises(ValueError):
                comparison(
                    measured_case(
                        baseline=[[base] * 10] * 2, candidate=[[head] * 10] * 2
                    )
                )

    def test_legacy_missing_or_malformed_fingerprints_are_incomparable(self):
        valid = {
            f"{name}_fingerprint": "a" * 64
            for name in ("machine", "dependency", "workload")
        }
        for field in valid:
            for value in (None, "", "wrong", 42):
                with self.subTest(field=field, value=value):
                    metadata = {**valid, field: value}
                    self.assertIn(field, _fingerprint_problem([metadata] * 4) or "")
        self.assertIsNone(_fingerprint_problem([valid] * 4))

    def test_informational_blocks_are_not_called_paired(self):
        row = measured_case(comparison="suite-blocks", candidate=[[1.2] * 10] * 2)
        self.assertEqual(comparison(row)["verdict"], "informational-slowdown")
        self.assertEqual(comparison(row)["round_intervals"], [])

    def test_missing_baseline_is_explicit_new_coverage(self):
        self.assertEqual(
            comparison(measured_case(baseline=[], comparison="new"))["verdict"],
            "new-coverage",
        )

    def test_invalid_samples_fail_closed(self):
        for value in (0, -1, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                comparison(measured_case(candidate=[[value] * 10] * 2))
        with self.assertRaises(ValueError):
            comparison(measured_case(candidate=[[1.0]]))
        with self.assertRaises(ValueError):
            comparison(measured_case(correctness=False))

    def test_full_summary_keeps_every_row_and_regression_columns(self):
        rows = [measured_case(id=f"case-{n}") for n in range(250)]
        report = render_report(rows, [])
        self.assertEqual(report.count("| case-"), 250)
        for heading in ("Base P50", "Head P50", "P95", "Rows/s", "Change", "Result"):
            self.assertIn(heading, report)
        self.assertIn("250", report)

    def test_failed_cases_remain_visible(self):
        report = render_report([measured_case(status="error", error="timed out")], [])
        self.assertIn("timed out", report)
        self.assertIn("error", report)

    def test_cross_library_table_keeps_unsupported_combinations_explicit(self):
        rows = [
            measured_case(**case)
            for case in engine_cases(100)
            if case["backend"] == "calc-flow-sql"
        ]
        report = render_report(rows, [])
        self.assertIn("Cross-library comparison", report)
        self.assertIn("unsupported", report)
        self.assertIn("Polars", report)
        self.assertIn("missing", report)

    def test_cross_library_table_includes_finance_and_new_stream_scenarios(self):
        from scripts.benchmark_suite.report import _cross_library_table

        cases = [
            measured_case(
                id="engines/100/finance-python/average",
                backend="finance-python",
                scenario="average",
                comparison="external",
                baseline=[],
            )
        ]
        rendered = _cross_library_table(cases)
        self.assertIn("Finance-Python", rendered)
        average = next(line for line in rendered.splitlines() if "| average " in line)
        self.assertNotEqual(average.split("|")[-2].strip(), "unsupported")
        self.assertIn("| window_sum ", rendered)

    def test_cross_library_table_declares_ready_runner_measurement(self):
        report = render_report(
            [measured_case(**case) for case in engine_cases(100)], []
        )
        self.assertIn("Native stream (ready, 1T)", report)
        self.assertIn("Native stream (ready, 4T)", report)
        self.assertIn("excludes runner startup", report)
        self.assertNotIn("includes runner startup/drain", report)

    def test_stream_filter_reports_symbolic_modulo_and_sql_fallback(self):
        cases = [
            case
            for case in engine_cases(100)
            if case["backend"].startswith("calc-flow-stream")
            and case["scenario"] == "filter"
        ]
        self.assertEqual(
            {case["backend"] for case in cases},
            {"calc-flow-stream-1t", "calc-flow-stream"},
        )
        for case in cases:
            self.assertEqual(case["execution"], "symbolic-modulo-or-sql")
            report = render_report([measured_case(**case)], [])
            self.assertIn("(symbolic modulo or SQL fallback)", report)
            legacy = measured_case(**case)
            legacy["execution"] = "sql"
            self.assertIn("(SQL-backed)", render_report([legacy], []))

    def test_cross_library_table_reports_measured_native_stream_join(self):
        report = render_report(
            [measured_case(**case) for case in engine_cases(100)], []
        )
        table = report.split("## Cross-library comparison")[1]
        join_row = next(line for line in table.splitlines() if "| join" in line)
        native_cell = join_row.split("|")[3].strip()
        self.assertNotIn(
            native_cell, {"unsupported", "missing", "error", "invalid scope"}
        )

    def test_cross_library_table_measures_reopened_stream_tiers(self):
        for size in ROW_SCALES[4:]:
            with self.subTest(size=size):
                report = render_report(
                    [measured_case(**case) for case in engine_cases(size)], []
                )
                table = report.split("## Cross-library comparison")[1]
                for scenario in ("join", "asof_join", "window_sum"):
                    row = next(
                        line for line in table.splitlines() if f"| {scenario} " in line
                    )
                    self.assertNotIn(
                        row.split("|")[3].strip(),
                        {"unsupported", "missing", "error", "invalid scope"},
                    )

    def test_missing_reopened_measurements_remain_visible(self):
        report = render_report(
            [
                measured_case(**case)
                for case in engine_cases(1_000_000)
                if case["backend"] == "polars"
            ],
            [],
        )
        table = report.split("## Cross-library comparison")[1]
        for scenario in ("join", "asof_join", "window_sum"):
            row = next(line for line in table.splitlines() if f"| {scenario} " in line)
            self.assertEqual(row.split("|")[3].strip(), "missing")

    def test_cross_library_table_rejects_startup_inclusive_stream_samples(self):
        case = next(c for c in engine_cases(100) if c["backend"] == "calc-flow-stream")
        report = render_report(
            [measured_case(**{**case, "scope": "runner-start-to-drain-arrow"})], []
        )
        self.assertIn("invalid scope", report.split("## Cross-library comparison")[1])

    def test_allocation_metrics_are_not_mislabeled_as_milliseconds(self):
        row = measured_case(
            kind="metric",
            metric="calls_per_dispatch",
            baseline_value=7,
            candidate_value=1,
        )
        report = render_report([row], [])
        self.assertIn("Allocation metrics", report)
        self.assertIn("calls_per_dispatch", report)
        self.assertNotIn("error:", report)

    def test_long_errors_do_not_pad_every_result_row(self):
        report = render_report(
            [
                measured_case(id="good"),
                measured_case(id="bad", status="error", error="x" * 2000),
            ],
            [],
        )
        self.assertIn("x" * 2000, report)
        self.assertLess(
            len(
                next(line for line in report.splitlines() if line.startswith("| good"))
            ),
            500,
        )

    def test_missing_duplicate_or_unexpected_shards_fail(self):
        expected = ["a", "b"]
        for received in (["a"], ["a", "a", "b"], ["a", "b", "c"]):
            with self.subTest(received=received), self.assertRaises(ValueError):
                validate_shards(expected, received)
        validate_shards(expected, ["b", "a"])


if __name__ == "__main__":
    unittest.main()
