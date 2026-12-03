"""Workers for the production connector comparison."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.json as paj
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedOK

import calc_flow as cf
from calc_flow import _native
from calc_flow.runtime import _runner_sinks, _runner_sources

ARMS = ("python-both", "native-source", "native-sink", "native-both", "project")
MAX_BYTES = 64 * 1024
MAX_ROWS = 512
FIELDS = ("id", "k", "x")
SCHEMA = pa.schema([(name, pa.int64()) for name in FIELDS])


def project(state: Path) -> cf.ProjectDocument:
    source = cf.table_input("events", schema=SCHEMA)
    selected = source.filter(source["k"] < 8)
    output = selected.select("id", y=selected["x"] * 2 + 1)
    program = cf.Program("ndjson-benchmark", mode="stream", outputs={"result": output})
    return cf.ProjectDocument.model_validate(
        {
            **program.to_project().model_dump(),
            "sources": [
                {
                    "binding": "input",
                    "connector": {
                        "provider": "calc-flow-connectors",
                        "name": "websocket-fixed",
                        "version": "1.0.0",
                    },
                    "options": {
                        "max_frame_bytes": MAX_BYTES,
                        "max_batch_rows": MAX_ROWS,
                        "max_batch_bytes": MAX_BYTES,
                    },
                    "secrets": {
                        "url": {"resolver": "environment", "key": "DAL_591_WS_URL"}
                    },
                    "schema": [{"name": name, "data_type": "int64"} for name in FIELDS],
                    "watermark": {"policy": "disabled"},
                }
            ],
            "sinks": [
                {
                    "binding": "output",
                    "connector": {
                        "provider": "calc-flow-connectors",
                        "name": "ndjson-stdout",
                        "version": "1.0.0",
                    },
                    "delivery": "best_effort",
                }
            ],
            "runtime": {
                "mode": "stream",
                "options": {
                    "checkpoint_interval_ms": 3_600_000,
                    "max_batch_rows": MAX_ROWS,
                    "max_batch_bytes": MAX_BYTES,
                },
            },
            "state": {"root": str(state), "retention": 2},
        }
    )


class PythonSource:
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self.sequence = 0
        self.socket = None

    def capabilities(self) -> cf.SourceCapabilities:
        return cf.SourceCapabilities(
            cf.ReplayPositioning.UNSUPPORTED,
            cf.SourceDeliveryCapability.LOSSY,
            MAX_ROWS,
            MAX_BYTES,
            SCHEMA,
            cf.NativeWatermarkCapability.NEVER_EMITS,
        )

    async def open(self, cursor) -> None:
        self.socket = await connect(self.endpoint, max_size=MAX_BYTES, compression=None)

    async def next(self) -> cf.Data | None:
        try:
            frame = await self.socket.recv()
        except ConnectionClosedOK:
            return None
        table = paj.read_json(
            io.BytesIO(frame),
            read_options=paj.ReadOptions(use_threads=False),
            parse_options=paj.ParseOptions(explicit_schema=SCHEMA),
        )
        self.sequence += 1
        return cf.Data(
            cf.Batch.from_pyarrow(table),
            cf.Cursor(self.sequence.to_bytes(8, "big"), {}),
        )

    async def close(self) -> None:
        if self.socket is not None:
            await self.socket.close()


class PythonSink:
    async def open(self) -> None:
        pass

    async def write(self, batch: cf.Batch) -> None:
        await asyncio.to_thread(self.write_rows, batch.to_pyarrow())

    @staticmethod
    def write_rows(table) -> None:
        data = "".join(
            json.dumps(row, separators=(",", ":")) + "\n" for row in table.to_pylist()
        )
        sys.stdout.write(data)
        sys.stdout.flush()

    async def close(self) -> None:
        pass


def benchmark_runner(plan, arm: str, endpoint: str) -> cf.StreamingRunner:
    sources = {}
    if arm in ("python-both", "native-sink"):
        sources["input"] = cf.SourceBinding(
            PythonSource(endpoint), watermark_policy=cf.DisabledWatermarks()
        )
    sinks = {}
    if arm in ("python-both", "native-source"):
        sinks["output"] = [cf.SinkBinding.ordinary("output-0", PythonSink())]
    config = cf.StreamRuntimeConfig(
        edge_budget=cf.EdgeBudget(MAX_ROWS, MAX_BYTES), checkpointing=False
    )
    runner = object.__new__(cf.StreamingRunner)
    runner._inner = _native._StreamingRunner(
        plan._inner,
        _runner_sources(sources),
        _runner_sinks(sinks),
        None,
        {**config._native(), "benchmark_project_overrides": True},
        {},
    )
    return runner


async def run(arm: str, endpoint: str, state: Path) -> None:
    plan = cf.Runtime().compile_stream_project(project(state).canonical_json())
    runner = (
        cf.StreamingRunner(plan)
        if arm == "project"
        else benchmark_runner(plan, arm, endpoint)
    )
    job = await runner.start_async()
    outcome = await job.wait_async()
    if outcome.state != "completed":
        raise RuntimeError(f"production connector comparison failed: {outcome}")
