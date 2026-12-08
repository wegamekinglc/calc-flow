"""Measure a complete batch suffix after a verified paged Rolling checkpoint."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa

import calc_flow as cf
from benchmarks.engine_lifecycle import run_with_completion
from benchmarks.engine_stream import (
    QUOTE_FIELDS,
    _checkpoint_cut,
    _CollectSink,
    _ReplaySource,
    stream_events,
)
from benchmarks.warm_stream import _segment

WINDOWS = (5, 20)


def _dual_mean_plan():
    quotes = cf.table_input(
        "quotes",
        schema=QUOTE_FIELDS,
        entity_by=("symbol",),
        event_time="event_time",
        sequence_by=("sequence",),
    )
    result = quotes.with_columns(
        {
            f"mean{window}": cf.ts.mean(
                quotes["price"], window=cf.rows(window), min_periods=window
            )
            for window in WINDOWS
        }
    )
    program = cf.Program("rolling-paged-ticks", mode="stream")
    return (
        program.with_input(quotes).output("output", result).compile_stream(cf.Runtime())
    )


def _fixture(entities: int, batch_rows: int):
    table = _segment(0, 3 * batch_rows, entities)
    sequence = table["sequence"].to_numpy()
    values = 100.0 + (sequence % 257) / 8.0
    table = table.set_column(
        table.num_columns - 1, table.schema.field("price"), pa.array(values)
    )
    prices = values.reshape(-1, entities)
    cumulative = np.vstack((np.zeros((1, entities)), np.cumsum(prices, axis=0)))
    expected = table
    for window in WINDOWS:
        means = np.full(prices.shape, np.nan)
        means[window - 1 :] = (cumulative[window:] - cumulative[:-window]) / window
        flat = means.ravel()
        expected = expected.append_column(
            f"mean{window}", pa.array(flat, mask=np.isnan(flat))
        )
    return stream_events(table, entities, batch_rows=batch_rows), expected


def _table_partition_root(manifest: dict) -> dict:
    partitions = [
        partition
        for node in manifest["operators"].values()
        if node["kind"] == "table"
        for partition in node["partitions"]
    ]
    if manifest["format_version"] != 4 or len(partitions) != 1:
        raise ValueError("expected one managed v4 table partition")
    if any(source["ended"] for source in manifest["sources"].values()):
        raise ValueError("checkpoint must precede source EOF")
    return partitions[0]["root"]


def _verify_paged_cut(root: Path, epoch: int) -> None:
    manifest_root = root / "manifests"
    path = manifest_root / "lineage" / "manifests" / f"epoch-{epoch}.json"
    handle = _table_partition_root(json.loads(path.read_bytes()))
    contents = (manifest_root / handle["relative_path"]).read_bytes()
    if not contents.startswith(b"CFST4\0\x02"):
        raise ValueError("expected a native partition index")
    index = json.loads(contents[15:])
    if index["rolling"]["metadata"]["state_layout_version"] != 7 or not index["pages"]:
        raise ValueError("expected a populated Rolling state table with layout 7")


class RollingPagedCase:
    """Warm a dual-mean Rolling runner and verify ordered Arrow output."""

    def __init__(self, case: dict, root: Path) -> None:
        self.root = root
        self.batch_rows = case["batch_rows"]
        self.checkpointing = case["checkpointing"]
        self.events, self.expected = _fixture(case["entities"], self.batch_rows)
        self.samples = 0
        self.loop = asyncio.new_event_loop()

    async def _sample(self, root: Path):
        source = _ReplaySource(self.events, batch_rows=self.batch_rows)
        sink = _CollectSink(self.expected.num_rows)
        plan = _dual_mean_plan()
        (input_id,) = plan.source_binding_ids
        sources = {input_id: source}
        job = await cf.StreamingRunner(
            plan,
            {
                input_id: cf.SourceBinding(
                    source, watermark_policy=cf.SourceProvidedWatermarks()
                )
            },
            {"output": [cf.SinkBinding.ordinary("paged-benchmark", sink)]},
            cf.ManagedCheckpointRuntime(root) if self.checkpointing else None,
            config=cf.StreamRuntimeConfig(
                checkpointing=self.checkpointing,
                checkpoint_interval=timedelta(hours=24),
                edge_budget=cf.EdgeBudget(max_rows=self.batch_rows, max_bytes=64 << 20),
            ),
        ).start_async()
        try:
            return await run_with_completion(
                self._feed(root, job, sources, sink), job.wait_async()
            )
        finally:
            await job.cancel_async()

    async def _feed(self, root: Path, job, sources: dict, sink: _CollectSink):
        ((input_id, source),) = sources.items()
        if self.checkpointing:
            _, epoch, _, _ = await _checkpoint_cut(
                job,
                sources,
                sink,
                {input_id: self.events},
                {"scenario": "dual-mean"},
            )
            _verify_paged_cut(root, epoch)
        else:
            await asyncio.wait_for(source.ready.wait(), 30)
            for event in self.events[:2]:
                await source.push(event)
            await asyncio.wait_for(sink.wait_for_rows(self.batch_rows), 600)
            epoch = None

        first = len(sink.tables)
        started = time.perf_counter()
        for event in self.events[2:-1]:
            await source.push(event)
        await asyncio.wait_for(sink.complete.wait(), 600)
        suffix = pa.concat_tables(sink.tables[first:])
        seconds = time.perf_counter() - started
        await source.push(None)
        return seconds, epoch, suffix, pa.concat_tables(sink.tables[:first])

    def sample(self) -> dict:
        self.samples += 1
        seconds, epoch, suffix, prefix = self.loop.run_until_complete(
            self._sample(self.root / f"sample-{self.samples}")
        )
        expected = self.expected
        result = pa.concat_tables((prefix, suffix))
        if not result.equals(expected, check_metadata=True):
            raise ValueError("dual-mean output differs from the ordered Arrow oracle")
        return {
            "seconds": seconds,
            "correctness": {"passed": True, "rows": suffix.num_rows},
            "checkpoint_epoch": epoch,
            "state_layout": 7 if epoch is not None else None,
        }

    def finish(self) -> dict:
        return {"state": "completed"}

    def close(self) -> None:
        self.loop.close()
