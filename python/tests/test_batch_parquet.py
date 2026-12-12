from __future__ import annotations

import asyncio
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import calc_flow as cf


def _orders(tmp_path: Path) -> tuple[cf.Program, Path]:
    path = tmp_path / "orders.parquet"
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("quantity", pa.int64()),
            pa.field("price", pa.float64(), nullable=False),
            pa.field("unused", pa.string(), nullable=False),
        ]
    )
    quantities = [2] * 16
    quantities[8:12] = [2, 0, None, 3]
    pq.write_table(
        pa.Table.from_arrays(
            [list(range(16)), quantities, [i / 2 for i in range(16)], ["data"] * 16],
            schema=schema,
        ),
        path,
        row_group_size=4,
    )
    orders = cf.table_input("orders", schema=schema)
    selected = orders.filter(
        (orders["id"] >= 8) & (orders["id"] < 12) & (orders["quantity"] > 0)
    ).select("id", "price")
    return cf.Program(
        "local-orders", mode="batch", outputs={"selected": selected}
    ), path


def test_collect_batches_from_parquet_using_logical_input_name(tmp_path):
    program, path = _orders(tmp_path)
    sources = {"orders": cf.io.parquet_source(path, max_batch_rows=1)}

    async def collect():
        pending = program.collect_async(sources)
        sources.clear()
        with pytest.raises(RuntimeError, match="cannot run inside an event loop"):
            program.collect({"orders": cf.io.parquet_source(path)})
        return await pending

    assert {
        name: table.to_pydict() for name, table in asyncio.run(collect()).items()
    } == {"selected": {"id": [8, 11], "price": [4.0, 5.5]}}
    assert (
        program.collect({"orders": cf.io.parquet_source(path)})["selected"].num_rows
        == 2
    )


def test_write_parquet_and_reopen_exported_project(tmp_path):
    program, path = _orders(tmp_path)
    target = tmp_path / "selected.parquet"
    sources = {"orders": cf.io.parquet_source(path)}
    sinks = {"selected": cf.io.parquet_sink(target)}
    runtime = cf.Runtime()
    document = program.to_project(runtime, sources=sources, sinks=sinks)
    data = document.model_dump()
    assert data["data_sources"] == []
    assert data["sources"][0]["binding"] == "input"
    assert data["sinks"][0]["binding"] == "output"

    async def write_and_verify():
        high = await program.write_async(
            sources, sinks, operation_id="orders-selected", runtime=runtime
        )
        loaded = cf.ProjectDocument.model_validate_json(document.canonical_json())
        plan = runtime.compile_batch_project(loaded.canonical_json())
        physical = await plan.verify_async("orders-selected")
        return high, physical

    high, physical = asyncio.run(write_and_verify())
    assert high["binding"] == "selected"
    assert physical["binding"] == "output"
    assert high["content_digest"] == physical["content_digest"]
    assert high["rows"] == physical["rows"] == 2
    assert pq.read_table(target).to_pydict() == {"id": [8, 11], "price": [4.0, 5.5]}


def test_parquet_export_rejects_unknown_logical_name_without_opening(tmp_path):
    program, _ = _orders(tmp_path)
    missing = cf.io.parquet_source(tmp_path / "missing.parquet")
    with pytest.raises(ValueError, match=r"sources.unknown"):
        program.to_project(sources={"orders": missing, "unknown": missing})


def test_parquet_compile_checks_intermediate_port_schema():
    import json

    def port(name, dtype, field="a"):
        return {
            "name": name,
            "kind": "table",
            "schema": [{"name": field, "data_type": dtype, "nullable": False}],
        }

    project = {
        "format_version": 3,
        "id": "schema-check",
        "name": "schema-check",
        "runtime": {"mode": "batch", "options": {}},
        "graph": {
            "name": "schema-check",
            "nodes": [
                {
                    "id": "first",
                    "operator": {"kind": "expression", "select": ["a"]},
                    "input_ports": [port("input", "int64")],
                    "output_ports": [port("output", "string")],
                },
                {
                    "id": "later",
                    "operator": {"kind": "expression", "select": ["1 AS b"]},
                    "input_ports": [port("input", "string")],
                    "output_ports": [port("output", "int64", "b")],
                },
            ],
            "edges": [{"source_node": "first", "target_node": "later"}],
        },
        "sources": [
            {
                "binding": "input",
                "connector": {
                    "provider": "calc-flow-connectors",
                    "name": "file",
                    "version": "2.0.0",
                },
                "format": {"name": "parquet", "version": "1"},
                "options": {"path": "never-opened.parquet"},
                "schema": port("input", "int64")["schema"],
            }
        ],
    }
    report = cf.Runtime().validation_report(json.dumps(project))
    assert not report["valid"], report
    assert report["issues"][0]["path"] == "graph.nodes[0].output_ports[0].schema"
