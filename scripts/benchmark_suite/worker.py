"""One isolated wheel and one active workload per process; JSON-lines IPC."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

from scripts.benchmark_suite.catalog import POLARS_ENGINE
from scripts.benchmark_suite.diagnostics import close_after_failure, trace_request


def environment(scope: str = "all") -> dict:
    from scripts.toolkit import worker_environment

    if scope == "core":
        return worker_environment()
    if scope != "all":
        raise ValueError("unsupported benchmark dependency scope")
    import polars as pl

    return {
        **worker_environment(),
        "packages": {
            name: version(name)
            for name in ("datafusion", "polars", "TA-Lib", "jax", "jaxlib")
        },
        "polars_threads": pl.thread_pool_size(),
        "polars_engine": POLARS_ENGINE,
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "POLARS_MAX_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "XLA_FLAGS",
            )
        },
    }


def process_peak_rss_bytes() -> int:
    """Return this worker process's peak resident set size in bytes."""
    try:
        import resource
    except ImportError:
        import psutil

        memory = psutil.Process().memory_info()
        return getattr(memory, "peak_wset", memory.rss)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class WarmCase:
    """Own a continuous scenario across increments, with an untimed loop bridge."""

    def __init__(self, case: dict, root: Path) -> None:
        from benchmarks.warm_stream import ScenarioConfig, WarmScenario

        self.loop = asyncio.new_event_loop()
        config = ScenarioConfig(
            history_rows=case["history_rows"],
            append_rows=case["rows"],
            entities=1,
            indicator="rolling_mean"
            if case["scenario"] == "sma20"
            else "dual_sma_spread",
        )
        try:
            self.scenario = self.loop.run_until_complete(
                WarmScenario.start(config, root)
            )
        except BaseException:
            self.loop.close()
            raise
        self.finished = False

    def sample(self) -> dict:
        return self.loop.run_until_complete(self.scenario.sample(collect_gc=False))

    def finish(self) -> dict:
        result = self.loop.run_until_complete(self.scenario.finish())
        self.finished = True
        return {"state": result["state"], "warm_seconds": result["warm_seconds"]}

    def close(self) -> None:
        try:
            if not self.finished:
                self.loop.run_until_complete(self.scenario.job.cancel_async())
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        finally:
            self.loop.close()


def _create_case(case: dict, root: Path):
    if case.get("dal673_asof"):
        from scripts.dal673_worker import TimedAsof

        return TimedAsof(case, root)
    family = case["family"]
    match family:
        case "warm":
            factory = WarmCase
        case "engines":
            if case.get("fixture") == "distinct-history":
                from benchmarks.engine_distinct_history import DistinctHistoryCase

                factory = DistinctHistoryCase
            else:
                from benchmarks.engine_comparison import EngineCase

                factory = EngineCase
        case "cross-section-order":
            from benchmarks.engine_cross_section import CrossSectionOrderCase

            factory = CrossSectionOrderCase
        case "report-operators":
            from benchmarks.report_operator_measure import ReportOperatorCase

            factory = ReportOperatorCase
        case "sparse-changelog":
            from benchmarks.sparse_changelog import SparseChangelogCase

            factory = SparseChangelogCase
        case "sql-snapshot-charge":
            from benchmarks.engine_sql_snapshot_charge import SqlSnapshotChargeCase

            factory = SqlSnapshotChargeCase
        case "join-asof-acceptance":
            from benchmarks.join_asof_acceptance import AcceptanceEngineCase

            factory = AcceptanceEngineCase
        case _:
            factory = _diagnostic_factory(family)
    return factory(case, root)


def _diagnostic_factory(family: str):
    match family:
        case "grouped-avg":
            from benchmarks.engine_grouped_avg import GroupedAverageCase

            return GroupedAverageCase
        case "window-managed-sharding":
            from benchmarks.engine_window_managed_sharding import (
                ManagedWindowShardingCase,
            )

            return ManagedWindowShardingCase
        case "order-topk":
            from benchmarks.engine_order_topk import OrderTopKCase

            return OrderTopKCase
        case "rolling-paged":
            from benchmarks.engine_rolling_paged import RollingPagedCase

            return RollingPagedCase
        case "engine-diagnostic" | "sql-diagnostic" | "native-diagnostic":
            from benchmarks.performance_diagnostics import (
                EngineDiagnosticCase,
                NativeDiagnosticCase,
                SqlDiagnosticCase,
            )

            return {
                "engine-diagnostic": EngineDiagnosticCase,
                "sql-diagnostic": SqlDiagnosticCase,
                "native-diagnostic": NativeDiagnosticCase,
            }[family]
        case _:
            raise ValueError("unsupported benchmark family")


def prepare_case(case: dict, root: Path):
    active = _create_case(case, root)
    try:
        warmup = active.sample()
    except BaseException as error:
        close_after_failure(active, error)
        raise
    return {"warmup": warmup, "case": case}, active


def finish_case(active) -> dict:
    outcome = active.finish()
    active.close()
    return outcome


def _require_prepared(operation: str, active) -> None:
    if operation in ("sample", "finish") and active is None:
        raise ValueError("no active benchmark; prepare a case first")


def dispatch(message: dict, active, root: Path):
    operation = message["operation"]
    _require_prepared(operation, active)
    match operation:
        case "hello":
            return environment(message.get("scope", "all")), active
        case "acceptance-fixture":
            if active is not None:
                raise ValueError("a benchmark is already active")
            from benchmarks.join_asof_acceptance import prepare_acceptance_fixture

            return prepare_acceptance_fixture(message["case"], root), None
        case "prepare":
            if active is not None:
                raise ValueError("a benchmark is already active")
            return prepare_case(message["case"], root)
        case "sample":
            sample = active.sample()
            if isinstance(sample, dict) and "correctness" in sample:
                sample = {
                    **sample,
                    "process_peak_rss_bytes": process_peak_rss_bytes(),
                }
            return sample, active
        case "finish":
            return finish_case(active), None
        case _:
            raise ValueError("unknown worker request")


def main(root: Path) -> None:
    active = None
    primary = None
    try:
        for line in sys.stdin:
            message = json.loads(line)
            with trace_request(root, message) as trace:
                response, active = dispatch(message, active, root)
                trace["response"] = response
            print(json.dumps(response, allow_nan=False), flush=True)
    except BaseException as error:
        primary = error
        try:
            print(
                json.dumps(
                    {
                        "error": f"{type(error).__name__}: {error}",
                        "error_notes": list(getattr(error, "__notes__", ())),
                    }
                ),
                flush=True,
            )
        except Exception as diagnostic_error:
            error.add_note(
                f"worker error response: {type(diagnostic_error).__name__}: "
                f"{diagnostic_error}"
            )
        raise
    finally:
        if active is not None:
            if primary is None:
                active.close()
            else:
                close_after_failure(active, primary)
