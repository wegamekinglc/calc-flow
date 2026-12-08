"""Pair managed Window execution with an exact v4 cut and ordered Arrow oracle."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa

import calc_flow as cf
from benchmarks.engine_stream import (
    _CollectSink,
    _ReplaySource,
    _require_checkpoint_ack,
)

ROWS = 262_144
GROUPS = 64
DEMOTION_WINDOWS = 64
TIMESTAMP = pa.timestamp("us", "UTC")
INPUT = pa.schema([("time", TIMESTAMP), ("key", pa.string()), ("value", pa.float64())])
OUTPUT = pa.schema(
    [
        pa.field("window_start", TIMESTAMP, nullable=False),
        pa.field("window_end", TIMESTAMP, nullable=False),
        INPUT.field("key"),
        ("total", pa.float64()),
    ]
)


def _input(index: int, fragment: bool, windows: int) -> cf.Data:
    ordinals = np.arange(ROWS, dtype=np.int64)
    group = ordinals % GROUPS
    times = 10 * (ordinals // (ROWS // windows)) + index
    if fragment:
        group[-2:] = group[-2:][::-1]
    labels = pa.array([f"k{key:02d}" for key in range(GROUPS)]).take(group)
    table = pa.table(
        [pa.array(times, type=TIMESTAMP), labels, group + index],
        schema=INPUT,
    )
    cursor = cf.Cursor(index.to_bytes(8, "big"), {"event_index": index})
    return cf.Data(cf.Batch.from_pyarrow(table), cursor)


def _expected(windows: int) -> pa.Table:
    groups = np.tile(np.arange(GROUPS, dtype=np.int64), windows)
    starts = np.repeat(np.arange(windows, dtype=np.int64) * 10, GROUPS)
    return pa.table(
        [
            pa.array(starts, type=TIMESTAMP),
            pa.array(starts + 10, type=TIMESTAMP),
            [f"k{group:02d}" for group in groups],
            (groups * 3 + 6) * (ROWS // windows // GROUPS),
        ],
        schema=OUTPUT,
    )


def _program() -> cf.Program:
    source = cf.table_input("events", schema=INPUT, event_time="time")
    totals = cf.window.tumbling(
        source,
        event_time="time",
        size_micros=10,
        group_by=("key",),
        aggregates=(cf.window.sum("value", output="total"),),
    )
    return (
        cf.Program("managed-window", mode="stream")
        .with_input(source)
        .output("output", totals)
    )


async def _await_updates(job, count: int) -> None:
    while True:
        status = job.status()
        if status["state"] != "running":
            raise RuntimeError(f"managed Window failed before settling {count} updates")
        (metrics,) = (
            item
            for name, item in status["operators"].items()
            if name.startswith("cf_window_")
        )
        if metrics["input_batches"] >= count and metrics["processing_duration_micros"]:
            return
        await asyncio.sleep(0.001)


def _read_v4_epoch(root: Path, epoch: int, *, terminal: bool) -> dict:
    file = root / "manifests" / "lineage" / "manifests" / f"epoch-{epoch}.json"
    manifest = json.loads(file.read_bytes())
    (source,) = manifest["sources"].values()
    if manifest["format_version"] != 4 or source["ended"] is not terminal:
        raise ValueError("invalid managed v4 Window cut")
    return manifest


def _verify_open_cut(root: Path, epoch: int) -> int:
    manifest = _read_v4_epoch(root, epoch, terminal=False)
    (window,) = (
        value
        for value in manifest["operators"].values()
        if "segment_inventory" in value.get("inline_metadata", {})
    )
    if (
        window["kind"] != "opaque"
        or window["inline_metadata"]["state_layout_version"] != 2
    ):
        raise ValueError("missing the canonical nonterminal v4 Window cut")
    return sum(
        entry["handle"]["byte_len"]
        for entry in window["inline_metadata"]["segment_inventory"]
    )


class _BoundedReplaySource(_ReplaySource):
    def capabilities(self) -> cf.SourceCapabilities:
        return replace(super().capabilities(), boundedness=cf.SourceBoundedness.BOUNDED)


class ManagedWindowShardingCase:
    """Run a deterministic finite source with ordinary and optional split execution."""

    def __init__(self, case: dict, root: Path) -> None:
        self.root = root
        self.mode = case["scenario"]
        self.mode_sharded = (
            os.environ.get("CALC_FLOW_BENCHMARK_WINDOW_MANAGED_SHARDS") == "1"
        )
        self.checkpointing = self.mode != "checkpoint-off"
        self.program = _program()
        windows = DEMOTION_WINDOWS if self.mode == "demotion" else 1
        self.expected = _expected(windows)
        end = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
            microseconds=10 * windows
        )
        self.events = (
            *(
                _input(i, self.mode == "demotion" and i == 3, windows)
                for i in (1, 2, 3)
            ),
            cf.Watermark(end),
            None,
        )
        self.loop = asyncio.new_event_loop()

    async def _start(self, root: Path, sharded: bool):
        source = _BoundedReplaySource(self.events, batch_rows=ROWS)
        sink = _CollectSink(self.expected.num_rows)
        plan = self.program.compile_stream(cf.Runtime())
        (input_id,) = plan.source_binding_ids
        (output_id,) = plan.sink_binding_ids
        job = await cf.StreamingRunner(
            plan,
            {
                input_id: cf.SourceBinding(
                    source, watermark_policy=cf.SourceProvidedWatermarks()
                )
            },
            {output_id: [cf.SinkBinding.ordinary("managed-window", sink)]},
            cf.ManagedCheckpointRuntime(root) if self.checkpointing else None,
            config=cf.StreamRuntimeConfig(
                checkpointing=self.checkpointing,
                checkpoint_interval=timedelta(hours=24),
                edge_budget=cf.EdgeBudget(max_rows=ROWS, max_bytes=32 << 20),
            ),
            window_key_sharding=sharded,
        ).start_async()
        return job, source, sink

    @staticmethod
    async def _checkpoint(job) -> tuple[int, float]:
        before = perf_counter()
        epoch = await job.trigger_checkpoint_async()
        seconds = perf_counter() - before
        _require_checkpoint_ack(job, epoch)
        return epoch, seconds

    async def _write_serial_prefix(self, root: Path) -> None:
        job, source, _sink = await self._start(root, False)
        try:
            await source.ready.wait()
            await source.push(self.events[0])
            await _await_updates(job, 1)
            epoch, _ = await self._checkpoint(job)
            _verify_open_cut(root, epoch)
        finally:
            await job.cancel_async()

    async def _observe(self, root: Path) -> dict:
        resumed = self.mode == "restore"
        if resumed:
            await self._write_serial_prefix(root)
        started = perf_counter()
        job, source, sink = await self._start(root, self.mode_sharded)
        try:
            await source.ready.wait()
            offset = int(resumed)
            if source.position != offset:
                raise ValueError(
                    "managed Window resumed from a different source cursor"
                )
            ready = perf_counter()
            proof = await self._deliver(job, source, sink, root, offset)
            seconds = proof.pop("delivered_at") - (started if resumed else ready)
            actual = pa.concat_tables(sink.tables)
            if not actual.equals(self.expected, check_metadata=True):
                raise ValueError(
                    "managed Window differs from the complete Arrow oracle"
                )
            return {
                **proof,
                "seconds": seconds,
                "startup_seconds": ready - started,
                "correctness": {"passed": True, "rows": self.expected.num_rows},
            }
        finally:
            await job.cancel_async()

    async def _push_updates(self, job, source, offset: int) -> list[tuple[int, float]]:
        cuts = []
        for index in range(offset, 3):
            await source.push(self.events[index])
            if self.checkpointing and (
                index == 1 or self.mode == "demotion" and index == 2
            ):
                await _await_updates(job, index + 1 - offset)
                cuts.append(await self._checkpoint(job))
        return cuts

    async def _deliver(self, job, source, sink, root: Path, offset: int) -> dict:
        cuts = await self._push_updates(job, source, offset)
        await source.push(self.events[3])
        await sink.complete.wait()
        delivered_at = perf_counter()
        checkpoint_bytes = [_verify_open_cut(root, epoch) for epoch, _ in cuts]
        await source.push(None)
        outcome = await job.wait_async()
        if outcome.state != "completed" or sink.rows != self.expected.num_rows:
            raise ValueError(f"managed Window terminal output failed: {outcome}")
        terminal_epoch = job.status()["checkpoint"]["last_completed_epoch"]
        if self.checkpointing:
            _read_v4_epoch(root, terminal_epoch, terminal=True)
        elif terminal_epoch is not None or any(root.iterdir()):
            raise ValueError("checkpoint-off Window produced persisted state")
        return {
            "delivered_at": delivered_at,
            "checkpoint_evidence": cuts,
            "checkpoint_bytes": checkpoint_bytes,
            "terminal_epoch": terminal_epoch,
            "source_offset": offset,
        }

    def sample(self) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root) as directory:
            return self.loop.run_until_complete(
                asyncio.wait_for(self._observe(Path(directory)), timeout=60)
            )

    def finish(self) -> dict:
        return {"state": "completed"}

    def close(self) -> None:
        self.loop.close()
