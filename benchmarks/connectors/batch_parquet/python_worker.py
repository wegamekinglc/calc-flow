"""Publish the shared finite file workload through the installed wheel."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import calc_flow as cf


def read_chars() -> int:
    for line in Path("/proc/self/io").read_text().splitlines():
        name, _, value = line.partition(":")
        if name == "rchar":
            return int(value)
    raise ValueError("missing Linux process read counter")


async def write(input_path: str, target: str, start: int, stop: int) -> dict:
    initial_reads = read_chars()
    started = time.monotonic()
    orders = cf.table_input(
        "orders",
        schema=[
            cf.Field("id", "int64", nullable=False),
            cf.Field("quantity", "int64"),
            cf.Field("price", "float64", nullable=False),
            cf.Field("payload", "string", nullable=False),
        ],
    )
    selected = orders.filter(
        (orders["id"] >= start) & (orders["id"] < stop) & (orders["quantity"] > 2)
    ).select("id", "price")
    program = cf.Program(
        "batch-parquet-benchmark", mode="batch", outputs={"selected": selected}
    )
    describe_source = {
        ".csv": cf.io.csv_source,
        ".ipc": cf.io.ipc_source,
        ".ndjson": cf.io.ndjson_source,
        ".parquet": cf.io.parquet_source,
    }[Path(input_path).suffix]
    receipt = await program.write_async(
        {
            "orders": describe_source(
                input_path, max_batch_rows=2048, max_batch_bytes=16_777_216
            )
        },
        {"selected": cf.io.parquet_sink(target)},
        operation_id="batch-parquet-benchmark",
    )
    return {
        **receipt,
        "api_seconds": time.monotonic() - started,
        "read_chars": read_chars() - initial_reads,
    }


def main() -> None:
    input_path, target, start, stop = sys.argv[1:]
    print(json.dumps(asyncio.run(write(input_path, target, int(start), int(stop)))))


if __name__ == "__main__":
    main()
