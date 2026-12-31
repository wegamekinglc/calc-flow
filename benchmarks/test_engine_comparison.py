from __future__ import annotations

import asyncio
import multiprocessing
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from benchmarks import engine_comparison
from benchmarks.engine_comparison import (
    EngineCase,
    expected_output,
    sql_query,
    workload,
)
from scripts.benchmark_suite.catalog import STREAM_CASES, engine_cases
from scripts.benchmark_suite.process import child_environment


def test_sql_queries_reject_unknown_scenario_names():
    with pytest.raises(ValueError, match="unsupported SQL benchmark scenario"):
        sql_query("sma20; DROP TABLE input")


def test_sql_fixture_retains_historical_arrow_chunks_when_stream_default_grows():
    from scripts.benchmark_suite.catalog import BATCH_ROWS

    assert BATCH_ROWS == 1_000_000
    assert engine_comparison.TABLE_BATCH_ROWS == 64_000
    data = workload(64_001)
    assert [batch.num_rows for batch in data.table.to_batches()] == [64_000, 1]


@pytest.mark.parametrize("fragmented_symbols", [False, True])
def test_filter_stream_reuses_input_buffers_without_changing_messages(
    monkeypatch, tmp_path, fragmented_symbols
):
    from benchmarks import engine_stream

    if fragmented_symbols:
        segment = engine_comparison._segment

        def split_symbols(*args):
            table = segment(*args)
            column = table["symbol"].chunk(0)
            chunks = pa.chunked_array([column.slice(0, 17), column.slice(17)])
            index = table.column_names.index("symbol")
            return table.set_column(index, table.schema.field(index), chunks)

        monkeypatch.setattr(engine_comparison, "_segment", split_symbols)

    size = 64_128
    monkeypatch.setattr(engine_stream, "BATCH_ROWS", size)
    monkeypatch.setattr(engine_comparison, "BATCH_ROWS", size)
    rows = size + 64
    original = workload(rows, scenario="filter")
    expected = engine_stream.stream_events(original.table, original.entities)
    case = dict(backend="calc-flow-stream", scenario="filter", rows=rows)
    runner = EngineCase(case, tmp_path)
    try:
        assert runner.data.table.equals(original.table, check_metadata=True)
        assert [len(batch) for batch in runner.data.table.to_batches()] == [size, 64]
        assert len(runner.events) == len(expected) == 5
        assert runner.events[1::2] == expected[1::2]
        assert runner.events[-1] is None
        for index in range(2):
            event = runner.events[2 * index]
            reference = expected[2 * index]
            assert event.cursor == reference.cursor
            table = event.batch.to_pyarrow()
            assert table.equals(reference.batch.to_pyarrow(), check_metadata=True)
            assert len(table.to_batches()) == 1
            for name in table.column_names:
                source = runner.data.table[name].chunk(index)
                values = table[name].chunk(0)
                # Arrow can rebase a slice at its first value on export.
                for original_buffer, exported in zip(
                    source.buffers(), values.buffers()
                ):
                    if original_buffer is not None:
                        offset = exported.address - original_buffer.address
                        assert 0 <= offset <= original_buffer.size - exported.size
    finally:
        runner.close()


def test_interval_sql_fits_one_bounded_hash_build():
    from datafusion import RuntimeEnvBuilder, SessionConfig, SessionContext

    data = workload(64_000, scenario="interval_join")
    context = SessionContext(
        # Isolate build memory from shared-slice and repartition queue accounting.
        SessionConfig().with_target_partitions(1).with_batch_size(data.table.num_rows),
        RuntimeEnvBuilder().with_greedy_memory_pool(16 << 20),
    )
    batches = data.table.to_batches()
    for name in ("input", "reference"):
        context.register_record_batches(name, [batches])
    result = pa.Table.from_batches(context.sql(sql_query("interval_join")).collect())
    expected = expected_output(data, "interval_join")
    order = [("sequence", "ascending"), ("right_sequence", "ascending")]
    actual = result.sort_by(order)
    expected = expected.sort_by(order)
    assert actual.column_names == expected.column_names
    assert all(actual[name].equals(expected[name]) for name in expected.column_names)


def test_interval_sql_parallel_plan_builds_reference_once():
    from datafusion import SessionConfig, SessionContext

    data = workload(64_000, scenario="interval_join")
    context = SessionContext(
        SessionConfig().with_target_partitions(4).with_batch_size(8192)
    )
    for name in ("input", "reference"):
        context.register_record_batches(name, [data.table.to_batches()])
    plan = context.sql(sql_query("interval_join")).execution_plan()

    def nodes(node):
        yield node
        for child in node.children():
            yield from nodes(child)

    joins = [node for node in nodes(plan) if node.display().startswith("HashJoinExec:")]
    assert len(joins) == 1
    build, probe = joins[0].children()
    assert not any(node.display().startswith("CrossJoinExec") for node in nodes(build))
    assert any(node.display().startswith("CrossJoinExec") for node in nodes(probe))
    assert plan.partition_count == 4


@pytest.mark.parametrize("backend", ("calc-flow-sql", "datafusion"))
def test_interval_sql_preserves_duplicate_keys_and_inclusive_boundaries(backend):
    original = workload(4)
    times = [0, 0, 5_000_000, 6_000_000]
    prices = [2.0, 3.0, 5.0, 7.0]
    table = pa.table(
        {
            "event_time": times,
            "sequence": range(4),
            "symbol": ["S000"] * 4,
            "price": prices,
        },
        schema=original.table.schema,
    )
    data = engine_comparison.Workload(table, original.dimension, 1)
    factory = {
        "calc-flow-sql": engine_comparison._calc_flow,
        "datafusion": engine_comparison._datafusion,
    }[backend]
    result = factory(data, "interval_join")()
    expected = [
        (left, right, prices[left] * prices[right])
        for left in range(4)
        for right in range(4)
        if abs(times[left] - times[right]) <= 5_000_000
    ]
    actual = [
        (row["sequence"], row["right_sequence"], row["value"])
        for row in result.to_pylist()
    ]
    assert len(expected) == 12
    assert sorted(actual) == expected


def test_polars_samples_collect_through_the_streaming_engine(monkeypatch):
    recorded: dict[str, object] = {}

    class RecordingResult:
        def to_arrow(self):
            return pa.table({"value": [1.0]})

    class RecordingPlan:
        def collect(self, **kwargs):
            recorded.update(kwargs)
            return RecordingResult()

    monkeypatch.setattr(
        engine_comparison, "_polars_plan", lambda data, scenario: RecordingPlan()
    )
    result = engine_comparison._polars(workload(101), "projection")()
    assert recorded == {"engine": "streaming"}
    assert result == pa.table({"value": [1.0]})


def test_polars_asof_case_matches_the_shared_oracle(tmp_path):
    case = next(
        case
        for case in engine_cases(101)
        if case["backend"] == "polars" and case["scenario"] == "asof_join"
    )
    runner = EngineCase(case, tmp_path)
    try:
        sample = runner.sample()
        assert sample["correctness"]["passed"]
        assert sample["correctness"]["rows"] == 101
    finally:
        runner.close()


def test_polars_asof_keeps_unmatched_rows_and_latest_exact_ties():
    import polars as pl

    left = pl.DataFrame(
        {"sequence": [0, 1, 2], "symbol": ["a", "a", "b"], "event_time": [0, 1, 1]}
    ).with_columns(pl.col("event_time").cast(pl.Datetime("us")))
    right = pl.DataFrame(
        {"symbol": ["a", "a"], "event_time": [0, 0], "value": [2.0, 3.0]}
    ).with_columns(pl.col("event_time").cast(pl.Datetime("us")))
    result = (
        engine_comparison._polars_asof_plan(left.lazy(), right.lazy())
        .collect(engine="streaming")
        .sort("sequence")
    )
    assert result.to_dict(as_series=False) == {
        "sequence": [0, 1, 2],
        "value": [3.0, None, None],
    }


def test_polars_and_native_sql_match_sparse_predecessors():
    import polars as pl

    import calc_flow as cf

    left = pa.table(
        {
            "sequence": [0, 1, 2, 3],
            "symbol": ["a", "b", "a", "b"],
            "event_time": [0, 1, 4, 5],
        }
    )
    right = pa.table(
        {"symbol": ["a", "a", "b"], "event_time": [1, 3, 8], "value": [2.0, 3.0, 8.0]}
    )
    sql = cf.sql(
        "SELECT l.sequence, r.value FROM trades l ASOF JOIN quotes r "
        "MATCH_CONDITION (l.event_time >= r.event_time) ON l.symbol = r.symbol "
        "ORDER BY l.sequence",
        trades=cf.table_input("trades", schema=left.schema),
        quotes=cf.table_input("quotes", schema=right.schema),
    )
    polars = (
        pl.from_arrow(left)
        .lazy()
        .join_asof(
            pl.from_arrow(right).lazy(),
            on="event_time",
            by="symbol",
            strategy="backward",
            check_sortedness=False,
        )
        .select("sequence", "value")
        .sort("sequence")
        .collect(engine="streaming")
    )
    expected = {"sequence": [0, 1, 2, 3], "value": [None, None, 3.0, None]}
    assert polars.to_dict(as_series=False) == expected
    assert sql.collect({"trades": left, "quotes": right}).to_pydict() == expected


def _polars_reference_samples(connection, root, rows, environment):
    os.environ.update(environment)
    import polars as pl

    samples = []
    for case in engine_cases(rows):
        if case["backend"] != "polars-1t":
            continue
        runner = EngineCase(case, root)
        try:
            samples.append(runner.sample()["correctness"]["passed"])
        finally:
            runner.close()
    connection.send(
        {"pid": os.getpid(), "threads": pl.thread_pool_size(), "samples": samples}
    )
    connection.close()


def _fresh_polars_samples(root, rows, site, source):
    context = multiprocessing.get_context("spawn")
    receiving, sending = context.Pipe(duplex=False)
    process = context.Process(
        target=_polars_reference_samples,
        args=(
            sending,
            root,
            rows,
            child_environment(site, source=source, polars_threads=1),
        ),
    )
    try:
        process.start()
        sending.close()
        process.join(timeout=30)
        if process.is_alive():
            raise TimeoutError("single-thread Polars reference worker timed out")
        if process.exitcode != 0 or not receiving.poll():
            raise RuntimeError(f"Polars reference worker exited {process.exitcode}")
        return receiving.recv()
    finally:
        sending.close()
        if process.is_alive():
            process.kill()
            process.join()
        receiving.close()
        process.close()


@pytest.mark.parametrize("rows", (10, 101))
def test_polars_single_thread_reference_matches_oracles_in_a_fresh_process(
    tmp_path, rows
):
    import calc_flow

    source = Path(__file__).resolve().parents[1]
    site = Path(calc_flow.__file__).resolve().parents[1]
    result = _fresh_polars_samples(tmp_path, rows, site, source)
    assert result["pid"] != os.getpid()
    assert result["threads"] == 1
    assert result["samples"] == [True] * 14


def test_single_thread_reference_rejects_a_process_with_a_larger_pool(
    monkeypatch, tmp_path
):
    import polars as pl

    monkeypatch.setattr(pl, "thread_pool_size", lambda: 4)
    case = next(case for case in engine_cases(101) if case["backend"] == "polars-1t")
    with pytest.raises(ValueError, match="single-thread.*one thread"):
        EngineCase(case, tmp_path)


@pytest.mark.parametrize("backend", ("calc-flow-sql-1t", "calc-flow-stream-1t"))
def test_calc_flow_single_thread_variants_execute_oracles(backend, tmp_path):
    case = next(case for case in engine_cases(10) if case["backend"] == backend)
    runner = EngineCase(case, tmp_path)
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


@pytest.mark.parametrize("scenario", STREAM_CASES)
def test_ready_stream_repeated_samples_use_fresh_execution_plans(scenario, tmp_path):
    case = next(
        case
        for case in engine_cases(10)
        if case["backend"] == "calc-flow-stream" and case["scenario"] == scenario
    )
    runner = EngineCase(case, tmp_path)
    try:
        for _ in range(3):
            assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


@pytest.mark.parametrize(
    "fixture",
    (
        "window-sharding",
        "window-sharding-fragmented",
        "window-sharding-late-fragmented",
    ),
)
@pytest.mark.parametrize("pilot", (False, True))
def test_window_sharding_fixtures_forward_explicit_pilot_selection(
    fixture, pilot, monkeypatch, tmp_path
):
    worker_flag = "CALC_FLOW_BENCHMARK_WINDOW_SHARDING_PILOT"
    if pilot:
        monkeypatch.setenv(worker_flag, "1")
    else:
        monkeypatch.delenv(worker_flag, raising=False)
    case = {
        "backend": "calc-flow-stream",
        "scenario": "group_by",
        "rows": 4096,
        "fixture": fixture,
    }
    runner = EngineCase(case, tmp_path)
    calls = []

    async def run(*args, window_key_sharding=False):
        calls.append(window_key_sharding)
        return runner.expected, 1.0

    monkeypatch.setattr(engine_comparison, "run_window_sharding_stream", run)
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()
    assert calls == [pilot]


def test_window_sharding_late_fragmented_fixture_preserves_one_record_and_oracle(
    tmp_path,
):
    case = {
        "backend": "calc-flow-stream",
        "scenario": "group_by",
        "rows": 4096 + 64,
        "fixture": "window-sharding-late-fragmented",
    }
    original = workload(case["rows"], scenario=case["scenario"])
    runner = EngineCase(case, tmp_path)
    try:
        source = runner.events[0].batch.to_pyarrow()
        assert len(source.to_batches()) == 1
        last_tile = case["rows"] // 512 * 512 - 512
        changed = np.flatnonzero(
            source["symbol"].to_numpy() != original.table["symbol"].to_numpy()
        )
        assert changed.tolist() == [last_tile, last_tile + 1]
        assert source.sort_by("sequence").equals(original.table, check_metadata=True)
        assert runner.expected.equals(expected_output(original, case["scenario"]))
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


@pytest.mark.parametrize("scenario", ("join", "asof_join"))
def test_join_streams_complete_many_chunks_with_bounded_state(scenario, tmp_path):
    case = next(
        case
        for case in engine_cases(320_000)
        if case["backend"] == "calc-flow-stream" and case["scenario"] == scenario
    )
    runner = EngineCase(
        {**case, "batch_rows": 64_000, "checkpoint_interval_millis": None}, tmp_path
    )
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


def test_static_join_waits_for_delayed_dimension_progress(monkeypatch, tmp_path):
    from benchmarks import engine_stream
    from calc_flow import Data, Watermark

    class DelayedDimensionSource(engine_stream._ReadySource):
        static = False

        async def next(self):
            event = await super().next()
            if isinstance(event, Data):
                self.static = "factor" in event.batch.to_pyarrow().column_names
            elif self.static and isinstance(event, Watermark):
                await asyncio.sleep(2)
            return event

    monkeypatch.setattr(engine_stream, "_ReadySource", DelayedDimensionSource)
    case = next(
        case
        for case in engine_cases(320_000)
        if case["backend"] == "calc-flow-stream" and case["scenario"] == "join"
    )
    runner = EngineCase(case, tmp_path)
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


def _static_join_status_measurement(left_counter, monkeypatch):
    from benchmarks import engine_stream
    from calc_flow import Batch, Watermark

    table = pa.table({"value": [1.0]})
    sink = engine_stream._CollectSink(1)
    sink.opened.set()
    clock_reads = []

    def clock():
        clock_reads.append(len(clock_reads))
        return clock_reads[-1] * 1_000_000

    monkeypatch.setattr(engine_stream.time, "perf_counter_ns", clock)

    class Source:
        def __init__(self, name):
            self.name = name
            self.ready = asyncio.Event()
            self.opened = asyncio.Event()
            self.ready.set()
            self.opened.set()

        async def push(self, _event):
            if self.name == "left":
                await sink.write(Batch.from_pyarrow(table))

    class Job:
        reads = 0

        def status(self):
            self.reads += 1
            quoted = self.reads >= 3
            if self.reads > 1:
                assert len(clock_reads) == 2, "status proof must follow timer stop"
            left = {"retained_rows": 0, "evicted_rows": 0}
            if quoted and left_counter:
                left[left_counter] = 1
            return {
                "stream_joins": {
                    "join": {
                        "left": left,
                        "right": {"watermark_micros": engine_stream.BASE_MICROS},
                        "emitted_match_rows": int(quoted),
                    }
                }
            }

    job = Job()
    sources = {name: Source(name) for name in ("left", "right")}
    streams = {
        "left": (object(),),
        "right": (object(), Watermark(engine_stream.BASE)),
    }
    result = asyncio.run(
        engine_stream._measure_ready(sources, sink, streams, job, static_join=True)
    )
    return result, job.reads


@pytest.mark.parametrize("left_counter", ("retained_rows", "evicted_rows"))
def test_static_join_rejects_post_quote_state_after_a_stale_snapshot(
    left_counter, monkeypatch
):
    with pytest.raises(RuntimeError, match="retained or evicted quote rows"):
        _static_join_status_measurement(left_counter, monkeypatch)


def test_static_join_accepts_the_causal_post_quote_status_outside_timing(monkeypatch):
    (table, seconds), reads = _static_join_status_measurement(None, monkeypatch)
    assert table == pa.table({"value": [1.0]})
    assert seconds == 0.001
    assert reads == 3


@pytest.mark.parametrize("binding", ("reference.input", "quotes.input"))
def test_asof_waits_for_delayed_chunk_watermarks(binding, monkeypatch, tmp_path):
    from benchmarks import engine_stream
    from calc_flow import Watermark

    names = iter(("reference.input", "quotes.input"))

    class DelayedWatermarkSource(engine_stream._ReadySource):
        def __init__(self):
            super().__init__()
            self.delay = next(names) == binding

        async def next(self):
            event = await super().next()
            if self.delay and isinstance(event, Watermark):
                self.delay = False
                await asyncio.sleep(2)
            return event

    monkeypatch.setattr(engine_stream, "_ReadySource", DelayedWatermarkSource)
    case = next(
        case
        for case in engine_cases(320_000)
        if case["backend"] == "calc-flow-stream" and case["scenario"] == "asof_join"
    )
    runner = EngineCase(case, tmp_path)
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


def test_asof_small_batches_complete_without_reading_job_status(monkeypatch, tmp_path):
    from calc_flow import StreamingJob

    def status(_self):
        raise AssertionError("ASOF progress must await sink delivery")

    monkeypatch.setattr(StreamingJob, "status", status)
    case = next(
        case
        for case in engine_cases(4_097)
        if case["backend"] == "calc-flow-stream"
        and case["scenario"] == "asof_join"
        and case.get("batch_rows") == 1024
        and case.get("checkpoint_interval_millis") is None
    )
    runner = EngineCase(case, tmp_path)
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


@pytest.mark.parametrize("count", [64_001, 128_000])
@pytest.mark.parametrize(
    "scenario",
    tuple(
        scenario
        for scenario in STREAM_CASES
        if scenario not in ("window_sum", "asof_join")
    ),
)
def test_ready_stream_finalizes_every_chunk_before_eof(count, scenario, tmp_path):
    # Boundary sizes are correctness fixtures, not suite tiers: the catalog's
    # stream-join evidence cap must not drop the chunk-finalization coverage,
    # so the case is built here instead of looked up from engine_cases.
    case = {
        "id": f"engines/{count}/calc-flow-stream/{scenario}",
        "family": "engines",
        "backend": "calc-flow-stream",
        "scenario": scenario,
        "rows": count,
        "batch_rows": 64_000,
        "checkpoint_interval_millis": None,
        "scope": "ready-enqueue-to-arrow",
    }
    runner = EngineCase(case, tmp_path)
    try:
        for _ in range(2):
            sample = runner.sample()
            assert sample["seconds"] > 0
            # The stream output cardinality matches the scenario oracle: one
            # row per input for row-local scenarios, one row per group for
            # group_by, and the filtered count for filter.
            assert sample["correctness"]["rows"] == runner.expected.num_rows
            assert sample["correctness"]["finite_rows"] > 0
    finally:
        runner.close()


def test_performance_prices_are_exact_eighths_with_bounded_magnitude():
    prices = workload(1_001).table["price"].to_numpy()
    assert np.all(prices * 8 == np.floor(prices * 8))
    assert np.all((prices >= 64) & (prices < 256))


@pytest.mark.parametrize("window", [64, 256])
def test_argmax_oracle_covers_full_periodic_windows(window):
    data = workload(20_000)
    actual = expected_output(data, f"argmax{window}")["value"].to_numpy()
    prices = data.table["price"].to_numpy()
    for entity in range(data.entities):
        series = prices[entity :: data.entities]
        for tick in (window - 1, window, 256, 257, 300):
            index = entity + tick * data.entities
            if index >= len(prices):
                continue
            trailing = series[max(0, tick - window + 1) : tick + 1]
            expected_age = len(trailing) - 1 - np.argmax(trailing)
            assert actual[index] == expected_age


@pytest.mark.parametrize(
    "scenario",
    (
        "average",
        "argmax64",
        "argmax256",
        "unique64",
        "cs_mean",
        "window_sum",
        "asof_join",
    ),
)
def test_new_stream_operators_match_independent_oracle(scenario, tmp_path):
    case = next(
        case
        for case in engine_cases(101)
        if case["backend"] == "calc-flow-stream" and case["scenario"] == scenario
    )
    runner = EngineCase(case, tmp_path)
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


@pytest.mark.parametrize(
    "case",
    [
        case
        for rows in (10, 101)
        for case in engine_cases(rows)
        if case["backend"] != "polars-1t"
    ],
    ids=lambda case: case["id"],
)
def test_engine_outputs_match_independent_oracle(case: dict, tmp_path: Path):
    runner = EngineCase(case, tmp_path)
    try:
        result = runner.sample()
        assert result["seconds"] > 0
        assert result["correctness"]["passed"]
        if case["rows"] >= 20 or case["scenario"] not in ("sma20", "dual_sma"):
            assert result["correctness"]["finite_rows"] > 0
        else:
            assert result["correctness"]["finite_rows"] == 0
    finally:
        runner.close()


@pytest.mark.parametrize("count", [10, 19, 20, 21, 41, 1_001])
def test_full_window_oracle_matches_direct_slices(count: int):
    data = workload(count)
    for scenario in ("sma20", "dual_sma"):
        expected = expected_output(data, scenario)
        prices = data.table["price"].to_numpy()
        direct = np.full(count, np.nan)
        for index in range(count):
            entity = index % data.entities
            history = prices[entity : index + 1 : data.entities]
            if len(history) >= 20:
                direct[index] = np.mean(history[-20:])
                if scenario == "dual_sma":
                    direct[index] = np.mean(history[-5:]) - direct[index]
        np.testing.assert_allclose(expected["value"].to_numpy(), direct, equal_nan=True)


def test_engine_matrix_disables_calc_flow_diagnostics(monkeypatch) -> None:
    from benchmarks import engine_comparison

    seen = {}
    original = engine_comparison.PipelineBuilder.with_datafusion_config

    def capture(self, **kwargs):
        seen.update(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(
        engine_comparison.PipelineBuilder,
        "with_datafusion_config",
        capture,
    )
    engine_comparison._calc_flow(
        engine_comparison.workload(20),
        "projection",
        target_partitions=1,
    )
    assert seen["collect_diagnostics"] is False


def test_corrupted_output_is_rejected(tmp_path: Path):
    case = next(c for c in engine_cases(101) if c["backend"] == "ta-lib")
    runner = EngineCase(case, tmp_path)
    try:
        index = runner.expected.column_names.index("value")
        bad = runner.expected.set_column(
            index, "value", pa.array(np.zeros(runner.expected.num_rows))
        )
        with pytest.raises(AssertionError):
            runner.validate(bad)
    finally:
        runner.close()


class _LegacyColumnWithoutMod:
    pass


class _LegacyQuotesTable:
    def __init__(self) -> None:
        self.sql_calls: list[str] = []

    def __getitem__(self, name: str):
        return _LegacyColumnWithoutMod()

    def filter(self, predicate):
        raise AssertionError("legacy wheel without __mod__ must not call filter()")

    def sql(self, query: str):
        self.sql_calls.append(query)
        return ("sql", query)


def test_stream_filter_falls_back_to_sql_when_column_expr_lacks_mod():
    from benchmarks.engine_stream import _scalar_stream_output

    quotes = _LegacyQuotesTable()
    result = _scalar_stream_output("filter", quotes)
    assert result == (
        "sql",
        "SELECT sequence, price AS value FROM input WHERE sequence % 4 = 0",
    )
    assert quotes.sql_calls == [
        "SELECT sequence, price AS value FROM input WHERE sequence % 4 = 0"
    ]
