"""Exercise the installed native connectors with the public project API."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

import calc_flow as cf

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/native_websocket_ndjson.py"
WHEN = {"name": "ts", "data_type": "timestamp[us, UTC]", "nullable": False}
PRICE = {"name": "price", "data_type": "int64", "nullable": False}


def require_connectors():
    names = {c.name for c in cf.Runtime().capabilities().connectors}
    if not {"websocket-fixed", "ndjson-stdout"} <= names:
        pytest.skip("requires Linux with connector-websocket")


def window_project(state: Path) -> dict:
    trades = cf.table_input(
        "trades",
        schema=[
            cf.Field("ts", "timestamp[us, UTC]", nullable=False),
            cf.Field("price", "int64", nullable=False),
        ],
    )
    total = cf.window.tumbling(
        trades,
        event_time="ts",
        size_micros=1_000_000,
        aggregates=[cf.window.sum("price", output="total")],
    )
    graph = cf.Program("pipe-window", mode="stream", outputs={"total": total})
    return {
        **graph.to_project().model_dump(),
        "sources": [
            {
                "binding": "input",
                "connector": {
                    "provider": "calc-flow-connectors",
                    "name": "websocket-fixed",
                    "version": "1.0.0",
                },
                "schema": [WHEN, PRICE],
                "secrets": {
                    "url": {"resolver": "environment", "key": "TEST_NDJSON_WS"}
                },
                "watermark": {
                    "policy": "bounded_out_of_orderness",
                    "column": "ts",
                    "delay_ms": 150,
                },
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
        "state": {"root": str(state), "retention": 2},
    }


def test_window_project_rejects_timed_coalescing(tmp_path: Path) -> None:
    require_connectors()
    project = window_project(tmp_path / "state")
    project["sources"][0]["options"] = {"batch_linger_ms": 5}
    with pytest.raises(cf.ConfigError, match="batch_linger_ms requires"):
        cf.Runtime().compile_stream_project(json.dumps(project))


def test_fixed_websocket_project_can_opt_in_to_stateless_coalescing() -> None:
    require_connectors()
    fixture = EXAMPLE.parent / "data/native_websocket_ndjson.json"
    project = json.loads(fixture.read_text(encoding="utf-8"))
    project["sources"][0]["options"]["batch_linger_ms"] = 5
    assert cf.Runtime().compile_stream_project(
        json.dumps(project)
    ).source_binding_ids == ("input",)


def test_window_output_is_visible_before_websocket_eof(tmp_path: Path) -> None:
    require_connectors()
    websocket = pytest.importorskip("websockets.asyncio.server")
    path = tmp_path / "project.json"
    path.write_text(json.dumps(window_project(tmp_path / "state")), encoding="utf-8")

    async def run() -> None:
        release = asyncio.Event()

        async def publish(connection):
            rows = (
                ("00.000", 7),
                ("00.400", 11),
                ("00.400", 3),
                ("00.300", 5),
                ("02.000", 21),
            )
            for second, price in rows:
                await connection.send(
                    json.dumps({"ts": f"2026-01-01T00:00:{second}Z", "price": price})
                )
            await release.wait()

        async with websocket.serve(publish, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            process = await asyncio.create_subprocess_exec(  # nosec B603  # nosemgrep
                sys.executable,
                str(EXAMPLE),
                str(path),
                env={**os.environ, "TEST_NDJSON_WS": f"ws://127.0.0.1:{port}"},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                line = await asyncio.wait_for(process.stdout.readline(), 10)
                if not line:
                    raise AssertionError((await process.stderr.read()).decode())
                assert json.loads(line)["total"] == 26
                release.set()
                output, errors = await asyncio.wait_for(process.communicate(), 10)
                assert process.returncode == 0, errors.decode()
                assert [json.loads(row)["total"] for row in output.splitlines()] == [21]
            finally:
                release.set()
                if process.returncode is None:
                    process.kill()
                    await process.communicate()

    asyncio.run(run())
