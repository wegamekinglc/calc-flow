from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from scripts.benchmark_suite.worker import (
    dispatch,
    environment,
    process_peak_rss_bytes,
)


class BenchmarkEnvironmentTests(unittest.TestCase):
    def test_reports_explicit_polars_collection_engine_and_runtime_identity(self):
        polars = ModuleType("polars")
        polars.thread_pool_size = lambda: 32
        with (
            patch.dict("sys.modules", {"polars": polars}),
            patch(
                "scripts.toolkit.worker_environment", return_value={"python": "3.13"}
            ),
            patch(
                "scripts.benchmark_suite.worker.version", side_effect=lambda name: name
            ),
        ):
            identity = environment()
        self.assertEqual(identity["polars_engine"], "streaming")
        self.assertEqual(identity["polars_threads"], 32)
        self.assertEqual(identity["packages"]["datafusion"], "datafusion")
        self.assertEqual(identity["packages"]["polars"], "polars")

    def test_windows_fallback_reports_lifetime_peak_rss(self):
        psutil = ModuleType("psutil")
        psutil.Process = Mock()
        psutil.Process.return_value.memory_info.return_value = SimpleNamespace(
            rss=100,
            peak_wset=200,
        )
        with patch.dict("sys.modules", {"resource": None, "psutil": psutil}):
            self.assertEqual(process_peak_rss_bytes(), 200)


class BenchmarkWorkerTests(unittest.TestCase):
    def setUp(self):
        engine = ModuleType("benchmarks.engine_comparison")
        self.factory = Mock()
        self.factory.return_value.finish.return_value = {"state": "completed"}
        engine.EngineCase = self.factory
        self.modules = patch.dict("sys.modules", {engine.__name__: engine})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_unprepared_sample_and_finish_are_protocol_errors(self):
        for operation in ("sample", "finish"):
            with (
                self.subTest(operation=operation),
                self.assertRaisesRegex(ValueError, "no active benchmark"),
            ):
                dispatch({"operation": operation}, None, self.root)

    def test_prepare_sample_finish_releases_one_case(self):
        case = {"family": "engines"}
        active = self.factory.return_value
        active.sample.return_value = {"seconds": 1.0}
        response, prepared = dispatch(
            {"operation": "prepare", "case": case}, None, self.root
        )
        self.assertIs(prepared, active)
        self.assertEqual(response["case"], case)
        self.assertEqual(
            dispatch({"operation": "sample"}, active, self.root),
            ({"seconds": 1.0}, active),
        )
        self.assertEqual(
            dispatch({"operation": "finish"}, active, self.root),
            ({"state": "completed"}, None),
        )
        active.close.assert_called_once_with()

    def test_sample_records_worker_peak_rss_when_correctness_is_present(self):
        active = self.factory.return_value
        active.sample.return_value = {
            "seconds": 1.0,
            "correctness": {"passed": True},
        }
        response, prepared = dispatch({"operation": "sample"}, active, self.root)
        self.assertIs(prepared, active)
        self.assertEqual(response["seconds"], 1.0)
        self.assertGreater(response["process_peak_rss_bytes"], 0)

    def test_report_operator_uses_the_same_worker_lifecycle(self):
        adapter = ModuleType("benchmarks.report_operator_measure")
        adapter.ReportOperatorCase = Mock()
        active = adapter.ReportOperatorCase.return_value
        active.sample.return_value = {"seconds": 1.0, "correctness": {"passed": True}}
        active.finish.return_value = {"state": "completed"}
        case = {"family": "report-operators"}
        with patch.dict("sys.modules", {adapter.__name__: adapter}):
            response, prepared = dispatch(
                {"operation": "prepare", "case": case}, None, self.root
            )
            self.assertIs(prepared, active)
            self.assertEqual(response["warmup"], active.sample.return_value)
            self.assertEqual(
                dispatch({"operation": "finish"}, prepared, self.root),
                ({"state": "completed"}, None),
            )
        adapter.ReportOperatorCase.assert_called_once_with(case, self.root)
        active.close.assert_called_once_with()

    def test_failed_warmup_closes_the_unpublished_case(self):
        active = self.factory.return_value
        active.sample.side_effect = ValueError("invalid output")
        with self.assertRaisesRegex(ValueError, "invalid output"):
            dispatch(
                {"operation": "prepare", "case": {"family": "engines"}},
                None,
                self.root,
            )
        active.close.assert_called_once_with()

    def test_prepare_does_not_replace_a_live_case(self):
        with self.assertRaisesRegex(ValueError, "already active"):
            dispatch({"operation": "prepare"}, Mock(), self.root)
        self.factory.assert_not_called()

    def test_unknown_request_is_a_protocol_error(self):
        with self.assertRaisesRegex(ValueError, "unknown worker request"):
            dispatch({"operation": "inject"}, None, self.root)

    def test_diagnostic_case_finishes_its_owned_job_before_close(self):
        diagnostics = ModuleType("benchmarks.performance_diagnostics")
        diagnostics.EngineDiagnosticCase = Mock()
        diagnostics.NativeDiagnosticCase = Mock()
        diagnostics.SqlDiagnosticCase = Mock()
        active = diagnostics.NativeDiagnosticCase.return_value
        active.sample.return_value = {"seconds": 1.0}
        active.finish.return_value = {"state": "completed", "after_status": {}}
        with patch.dict("sys.modules", {diagnostics.__name__: diagnostics}):
            _, prepared = dispatch(
                {"operation": "prepare", "case": {"family": "native-diagnostic"}},
                None,
                self.root,
            )
            self.assertIs(prepared, active)
            response, prepared = dispatch({"operation": "finish"}, active, self.root)
        self.assertEqual(response, active.finish.return_value)
        self.assertIsNone(prepared)
        diagnostics.NativeDiagnosticCase.assert_called_once_with(
            {"family": "native-diagnostic"}, self.root
        )
        diagnostics.EngineDiagnosticCase.assert_not_called()
        diagnostics.SqlDiagnosticCase.assert_not_called()
        active.finish.assert_called_once_with()
        active.close.assert_called_once_with()

    def test_unknown_workload_family_is_rejected_before_any_case_starts(self):
        with self.assertRaisesRegex(ValueError, "unsupported benchmark family"):
            dispatch(
                {"operation": "prepare", "case": {"family": "unknown"}},
                None,
                self.root,
            )
        self.factory.assert_not_called()

    def test_join_asof_acceptance_uses_one_preparation_warmup(self):
        acceptance = ModuleType("benchmarks.join_asof_acceptance")
        acceptance.AcceptanceEngineCase = Mock()
        active = acceptance.AcceptanceEngineCase.return_value
        active.sample.return_value = {"processing_seconds": 1.0}
        with patch.dict("sys.modules", {acceptance.__name__: acceptance}):
            response, prepared = dispatch(
                {"operation": "prepare", "case": {"family": "join-asof-acceptance"}},
                None,
                self.root,
            )
        self.assertIs(prepared, active)
        self.assertEqual(response["warmup"], active.sample.return_value)
        active.sample.assert_called_once_with()
        self.factory.assert_not_called()

    def test_acceptance_fixture_export_starts_no_job_or_warmup(self):
        acceptance = ModuleType("benchmarks.join_asof_acceptance")
        acceptance.prepare_acceptance_fixture = Mock(
            return_value={"fixture_path": "fixture.json"}
        )
        case = {"workload": "join_small_batch"}
        with patch.dict("sys.modules", {acceptance.__name__: acceptance}):
            response, active = dispatch(
                {"operation": "acceptance-fixture", "case": case}, None, self.root
            )
            with self.assertRaisesRegex(ValueError, "already active"):
                dispatch(
                    {"operation": "acceptance-fixture", "case": case}, Mock(), self.root
                )
        self.assertEqual(response, {"fixture_path": "fixture.json"})
        self.assertIsNone(active)
        acceptance.prepare_acceptance_fixture.assert_called_once_with(case, self.root)
        self.factory.assert_not_called()
