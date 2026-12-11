"""Scan and publish a local Parquet snapshot through a compiled batch project."""

from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

import calc_flow as cf


async def main(directory: Path) -> None:
    source = directory / "orders.parquet"
    target = directory / "selected.parquet"
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("quantity", pa.int64(), nullable=False),
        ]
    )
    pq.write_table(
        pa.Table.from_arrays([[1, 2, 3], [2, 0, 3]], schema=schema),
        source,
        row_group_size=1,
    )

    orders = cf.table_input("orders", schema=schema)
    selected = orders.filter(orders["quantity"] > 0).select("id")
    program = cf.Program(
        "selected-orders", mode="batch", outputs={"selected": selected}
    )
    sources = {"orders": cf.io.parquet_source(source)}
    sinks = {"selected": cf.io.parquet_sink(target)}
    collected = await program.collect_async(sources)
    if collected["selected"].to_pydict() != {"id": [1, 3]}:
        raise RuntimeError("unexpected collected orders")

    runtime = cf.Runtime()
    document = program.to_project(runtime, sources=sources, sinks=sinks)
    plan = runtime.compile_batch_project(document.canonical_json())
    operation_id = "select-orders"
    receipt = await plan.write_async(operation_id)
    verified = await plan.verify_async(operation_id)
    if receipt != verified or receipt["rows"] != 2:
        raise RuntimeError("could not verify the published operation")
    if pq.read_table(target).to_pydict() != {"id": [1, 3]}:
        raise RuntimeError("unexpected published orders")
    print(f"Published {receipt['rows']} orders as operation {operation_id}.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="calc-flow-batch-parquet-") as directory:
        asyncio.run(main(Path(directory)))
