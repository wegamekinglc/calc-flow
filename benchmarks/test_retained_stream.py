from __future__ import annotations

import asyncio
from datetime import timedelta
from functools import partial

import pyarrow as pa
import pytest

from benchmarks import engine_stream
from benchmarks.engine_comparison import EngineCase, expected_output, workload
from benchmarks.warm_stream import BASE
from calc_flow import Data, ReplayPositioning, SourceDeliveryCapability, Watermark
from scripts.benchmark_suite.catalog import engine_cases, stream_variant_cases


def test_interval_workload_has_64_keys_and_inclusive_five_second_oracle():
    data = workload(768, scenario="interval_join")
    assert data.entities == 64
    assert len(set(data.table["symbol"].to_pylist())) == 64
    result = expected_output(data, "interval_join")
    pairs = set(
        zip(result["sequence"].to_pylist(), result["right_sequence"].to_pylist())
    )
    assert (0, 5 * 64) in pairs
    assert (0, 6 * 64) not in pairs
    assert (5 * 64, 0) in pairs
    assert (6 * 64, 0) not in pairs
    assert result.num_rows == 64 * sum(
        min(11, 12 - max(0, tick - 5), tick + 6) for tick in range(12)
    )


@pytest.mark.parametrize(
    "backend", ("calc-flow-stream", "calc-flow-sql", "datafusion", "polars")
)
def test_interval_references_match_shared_oracle(tmp_path, backend):
    case = next(
        case
        for case in engine_cases(768)
        if case["backend"] == backend and case["scenario"] == "interval_join"
    )
    runner = EngineCase(case, tmp_path)
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()


def test_interval_stream_accepts_on_time_out_of_order_rows(tmp_path):
    from dataclasses import replace

    from scripts.benchmark_suite.catalog import BATCH_ROWS

    async def exercise():
        data = workload(768, scenario="interval_join")
        order = [
            row
            for tick in (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)
            for row in range(tick * 64, (tick + 1) * 64)
        ]
        table = data.table.take(pa.array(order))
        data = replace(data, table=table)
        events = engine_stream.stream_events(table, 64, batch_rows=BATCH_ROWS)
        assert events[1] == Watermark(BASE + timedelta(seconds=11, microseconds=1))
        result, _ = await engine_stream.run_stream(
            engine_stream.stream_plan("interval_join", table),
            {"left": events, "right": events},
            tmp_path,
            expected_output(data, "interval_join").num_rows,
        )
        pairs = [("sequence", "ascending"), ("right_sequence", "ascending")]
        actual = result.sort_by(pairs)
        expected = expected_output(data, "interval_join").sort_by(pairs)
        assert actual.column_names == expected.column_names
        assert all(
            actual[name].equals(expected[name]) for name in expected.column_names
        )

    asyncio.run(exercise())


def test_interval_evidence_waits_for_both_eviction_frontiers_outside_timing(
    monkeypatch, tmp_path
):
    class DelayedWatermarks(engine_stream._ReplaySource):
        async def next(self):
            event = await super().next()
            if isinstance(event, Watermark):
                await asyncio.sleep(0.5)
            return event

    monkeypatch.setattr(engine_stream, "_ReplaySource", DelayedWatermarks)
    case = next(
        case
        for case in engine_cases(768)
        if case["backend"] == "calc-flow-stream"
        and case["scenario"] == "interval_join"
        and not case.get("variant")
    )
    runner = EngineCase(case, tmp_path)
    try:
        sample = runner.sample()
        assert sample["correctness"]["passed"]
        statuses = tuple(sample["stream_evidence"]["interval_join"].values())
        assert len(statuses) == 1
        for side in ("left", "right"):
            assert statuses[0][side]["retained_rows"] > 0
            assert statuses[0][side]["evicted_rows"] > 0
    finally:
        runner.close()


def test_replay_source_seeks_exact_next_data_and_replays_equal_watermark():
    async def exercise():
        data = workload(20)
        events = engine_stream.stream_events(data.table, data.entities, batch_rows=10)
        source = engine_stream._ReplaySource(events, batch_rows=10)
        capabilities = source.capabilities()
        assert (
            capabilities.replay_positioning
            == ReplayPositioning.EXACT_PAUSE_REPORT_AND_SEEK
        )
        assert capabilities.delivery == SourceDeliveryCapability.LOSSLESS
        await source.open(None)
        await source.push(events[0])
        first = await source.next()
        assert isinstance(first, Data)
        await source.push(events[1])
        watermark = await source.next()
        assert isinstance(watermark, Watermark)
        resumed = engine_stream._ReplaySource(events, batch_rows=10)
        await resumed.open(first.cursor)
        await resumed.push(events[1])
        assert await resumed.next() == watermark
        await resumed.push(events[2])
        second = await resumed.next()
        assert second.batch.to_pyarrow().equals(data.table.slice(10, 10))
        assert second.cursor.order > first.cursor.order
        assert resumed.position == 3

    asyncio.run(exercise())


def test_replay_source_rejects_unknown_or_tampered_positions():
    async def exercise():
        from calc_flow import Cursor

        events = engine_stream.stream_events(workload(20).table, 1, batch_rows=10)
        for cursor in (
            Cursor(b"unknown", {"event_index": 1}),
            Cursor((3).to_bytes(8, "big"), {"event_index": 1}),
        ):
            source = engine_stream._ReplaySource(events, batch_rows=10)
            with pytest.raises(ValueError, match="cursor"):
                await source.open(cursor)

    asyncio.run(exercise())


def test_replay_source_can_reopen_at_origin():
    async def exercise():
        events = engine_stream.stream_events(workload(20).table, 1, batch_rows=10)
        source = engine_stream._ReplaySource(events, batch_rows=10)
        await source.open(None)
        for event in events[:2]:
            await source.push(event)
            await source.next()
        await source.close()
        await source.open(None)
        assert source.position == 0
        await source.push(events[0])
        assert await source.next() == events[0]

    asyncio.run(exercise())


def test_checkpoint_cut_cancels_pending_work_on_runtime_failure():
    from types import SimpleNamespace

    async def exercise():
        cancelled = asyncio.Event()

        async def work():
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def failed():
            return SimpleNamespace(
                state="failed", errors=("injected checkpoint failure",)
            )

        with pytest.raises(RuntimeError, match="injected checkpoint failure"):
            await asyncio.wait_for(engine_stream._with_running_job(work(), failed()), 1)
        assert cancelled.is_set()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "scenario", ("projection", "join", "interval_join", "asof_join")
)
@pytest.mark.parametrize("rows", (10, 4097))
def test_checkpoint_duration_variants_publish_nonterminal_epoch(
    tmp_path, scenario, rows
):
    case = next(
        case
        for case in stream_variant_cases(rows, checkpoint_duration=True)
        if case["scenario"] == scenario
        and case.get("checkpoint_interval_millis") == 100
        and case.get("batch_rows") == 1024
    )
    runner = EngineCase(case, tmp_path)
    try:
        sample = runner.sample()
        assert sample["correctness"]["passed"]
        dimensions = sample["stream_evidence"]
        assert dimensions["batch_rows"] == 1024
        assert dimensions["checkpoint_interval_millis"] == 100
        assert dimensions["replay_mode"] == "exact-cursor"
        assert dimensions["workload"] == "checkpoint-duration"
        assert dimensions["nonterminal_epochs"]
        assert dimensions["rows_before_checkpoint"] < case["rows"]
        assert sample["seconds"] >= 0.1
        if scenario == "join":
            assert dimensions["lookup_join"]["left"]["retained_rows"] == 0
            assert dimensions["lookup_join"]["left"]["evicted_rows"] == 0
    finally:
        runner.close()


def test_interval_stream_100k_rows_matches_oracle_and_bounded_retained_state(tmp_path):
    case = next(
        case
        for case in engine_cases(100_000)
        if case["backend"] == "calc-flow-stream"
        and case["scenario"] == "interval_join"
        and not case.get("variant")
    )
    runner = EngineCase(case, tmp_path)
    try:
        sample = runner.sample()
        assert sample["correctness"]["passed"]
        assert sample["correctness"]["rows"] > 1_000_000
        status = next(iter(sample["stream_evidence"]["interval_join"].values()))
        for side in ("left", "right"):
            assert 0 < status[side]["retained_rows"] <= 2 * case["batch_rows"] + 768
            assert status[side]["evicted_rows"] > 0
    finally:
        runner.close()


def _assert_bounded_interval_state(evidence, batch_rows):
    status = next(iter(evidence["interval_join"].values()))
    assert status["state_limit_failures"] == status["match_limit_failures"] == 0
    limits = engine_stream._interval_join_limits(batch_rows)
    for side in ("left", "right"):
        assert 0 < status[side]["retained_rows"] <= limits.max_state_rows_per_side
        assert status[side]["retained_bytes"] <= limits.max_state_bytes_per_side
        assert status[side]["evicted_rows"] > 0


@pytest.mark.parametrize("checkpoint", (False, True))
def test_interval_small_batches_cover_pipeline_skew_and_recovery(tmp_path, checkpoint):
    case = next(
        case
        for case in stream_variant_cases(10_000, checkpoint_duration=True)
        if case["scenario"] == "interval_join"
        and case["batch_rows"] == 1024
        and (case["checkpoint_interval_millis"] is not None) == checkpoint
    )
    runner = EngineCase(case, tmp_path)
    try:
        sample = runner.sample()
        assert sample["correctness"]["passed"]
        evidence = sample["stream_evidence"]
        _assert_bounded_interval_state(evidence, case["batch_rows"])
        if checkpoint:
            assert evidence["recovery"] == "verified"
            assert evidence["nonterminal_epochs"]
            assert 0 < evidence["rows_before_checkpoint"] < case["rows"]
            latest = evidence["resumed_last_completed_epoch"]
            assert type(latest) is int and latest >= evidence["nonterminal_epochs"][0]
    finally:
        runner.close()


def test_recovery_rejects_an_older_epoch_before_replaying_events(monkeypatch, tmp_path):
    checkpoint_cut = engine_stream._checkpoint_cut

    async def later_cut(*args):
        started, epoch, tables, rows = await checkpoint_cut(*args)
        return started, epoch + 1000, tables, rows

    async def unexpected_replay(sources):
        pytest.fail("recovery fed a source before verifying the acknowledged cut")

    monkeypatch.setattr(engine_stream, "_checkpoint_cut", later_cut)
    monkeypatch.setattr(engine_stream, "_recovery_pending_events", unexpected_replay)
    case = next(
        case
        for case in stream_variant_cases(10, checkpoint_duration=True)
        if case["scenario"] == "projection" and case["checkpoint_interval_millis"]
    )
    runner = EngineCase(case, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="checkpoint"):
            runner.sample()
    finally:
        runner.close()


def test_interval_recovery_can_checkpoint_between_watermarks(monkeypatch, tmp_path):
    # Scale down the capture budget with the fixture to exercise a large
    # retained side without materializing the million-row benchmark in CI.
    monkeypatch.setattr(
        engine_stream,
        "StreamRuntimeConfig",
        partial(
            engine_stream.StreamRuntimeConfig, checkpoint_inflight_max_bytes=40 << 20
        ),
    )
    case = next(
        case
        for case in stream_variant_cases(100_000, backend="calc-flow-stream-1t")
        if case["scenario"] == "interval_join" and case["batch_rows"] == 1_000_000
    )
    runner = EngineCase(case, tmp_path)
    measure = engine_stream._measure_ready
    replay_epochs = []

    async def checkpoint_before_right_watermark(sources, sink, streams, job):
        pending = {**streams, "right": streams["right"][:-1]}
        result = await measure(sources, sink, pending, job)
        await asyncio.wait_for(
            engine_stream._interval_observation(job, {"left": runner.events}), 30
        )
        replay_epochs.append(await job.trigger_checkpoint_async())
        await sources["right"].push(streams["right"][-1])
        return result

    monkeypatch.setattr(
        engine_stream, "_measure_ready", checkpoint_before_right_watermark
    )
    try:
        assert len(runner.events) == 5  # Two data/watermark pairs and EOF.
        sample = runner.sample()
        assert sample["correctness"]["passed"]
        evidence = sample["stream_evidence"]
        assert evidence["recovery"] == "verified"
        restored = evidence["resumed_last_completed_epoch"]
        assert evidence["nonterminal_epochs"][0] <= restored < replay_epochs[0]
        _assert_bounded_interval_state(evidence, case["batch_rows"])
    finally:
        runner.close()


def test_checkpoint_ack_remains_valid_after_a_later_epoch_completes(
    monkeypatch, tmp_path
):
    from calc_flow import StreamingJob

    original = StreamingJob.status

    def later_epoch(job):
        status = original(job)
        checkpoint = status["checkpoint"]
        epoch = checkpoint["last_completed_epoch"]
        return {
            **status,
            "checkpoint": {
                **checkpoint,
                "last_completed_epoch": epoch + 1 if epoch is not None else None,
            },
        }

    monkeypatch.setattr(StreamingJob, "status", later_epoch)
    case = next(
        case
        for case in stream_variant_cases(10, checkpoint_duration=True)
        if case["scenario"] == "projection"
        and case.get("checkpoint_interval_millis") == 100
        and case["batch_rows"] == 1024
    )
    runner = EngineCase(case, tmp_path)
    try:
        assert runner.sample()["correctness"]["passed"]
    finally:
        runner.close()
