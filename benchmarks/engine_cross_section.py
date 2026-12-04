"""Profile one exact-time cross-section mean per isolated process."""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from benchmarks.engine_stream import stream_program
from benchmarks.native_memory_profile import read_memory_status
from calc_flow import DataFusionConfig, EdgeBudget, RunOptions, StreamRuntimeConfig
from calc_flow import _native as native
from scripts.benchmark_suite.process import ROOT, command
from scripts.toolkit import write_json

ENTITIES = 64
ORDERINGS = ("canonical", "disordered")
INPUT_SCHEMA = pa.schema(
    [
        pa.field("event_time", pa.timestamp("us", "UTC"), nullable=False),
        pa.field("sequence", pa.uint64(), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("price", pa.float64(), nullable=False),
    ]
)
OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("sequence", pa.uint64(), nullable=False),
        pa.field("value", pa.float64()),
    ]
)


def _validate_case(rows: int, ordering: str) -> None:
    if type(rows) is not int or rows <= 0 or rows % ENTITIES:
        raise ValueError("cross-section input must contain complete 64-row groups")
    if ordering not in ORDERINGS:
        raise ValueError("unsupported cross-section ordering")


def _fixture(rows: int, ordering: str) -> pa.Table:
    sequence = np.arange(rows, dtype=np.uint64)
    entity = sequence % ENTITIES
    event_time = (sequence // ENTITIES).astype(np.int64) * 1_000_000
    price = 100 + (sequence % 257) / 8 + entity / 8
    names = [f"S{index:03d}" for index in range(ENTITIES)]
    if ordering == "disordered":
        names[0], names[1] = names[1], names[0]
    symbol = pc.take(pa.array(names), pa.array(entity))
    table = pa.Table.from_arrays(
        [pa.array(event_time, type=INPUT_SCHEMA[0].type), sequence, symbol, price],
        schema=INPUT_SCHEMA,
    )
    if len(table.to_batches()) != 1:
        raise ValueError("cross-section input must contain exactly one Arrow batch")
    return table


def _validate_output(output: pa.Table, rows: int, ordering: str) -> str:
    if not output.schema.equals(OUTPUT_SCHEMA, check_metadata=True):
        raise ValueError("cross-section output schema differs from the expected schema")
    if output.num_rows != rows:
        raise ValueError("cross-section output row count differs from the input")
    sequence = np.arange(rows, dtype=np.uint64).reshape(-1, ENTITIES)
    # Prices are multiples of 1/8. The group sum and mean are exactly representable.
    prices = 100 + (sequence % 257) / 8 + (sequence % ENTITIES) / 8
    expected_values = np.repeat(prices.mean(axis=1), ENTITIES)
    if ordering == "disordered":
        sequence[:, [0, 1]] = sequence[:, [1, 0]]
    actual_sequence = output["sequence"].to_numpy()
    actual_values = output["value"].to_numpy()
    if not np.array_equal(actual_sequence, sequence.ravel()):
        raise ValueError("cross-section output order differs from canonical order")
    # The engine's running mean can round even when the exact mean is representable.
    if not np.allclose(actual_values, expected_values, rtol=0, atol=1e-10):
        raise ValueError("cross-section output values differ from the mean oracle")
    digest = hashlib.sha256()
    digest.update(memoryview(actual_sequence))
    digest.update(memoryview(actual_values))
    return digest.hexdigest()


async def _drain(table: pa.Table) -> tuple[pa.Table, dict]:
    program = stream_program("cs_mean")
    options = RunOptions(
        stream=StreamRuntimeConfig(
            checkpointing=False,
            edge_budget=EdgeBudget(max_rows=table.num_rows, max_bytes=256 << 20),
        ),
        datafusion=DataFusionConfig(target_partitions=4, batch_size=8192),
    )
    async with program.stream({"quotes": table}, options=options) as results:
        outputs = [output.table async for output in results]
        status = results.job.status()
    return pa.concat_tables(outputs), status


def _check_source(status: dict, rows: int) -> int:
    if status["state"] != "completed":
        raise ValueError("cross-section stream did not complete")
    sources = status["sources"]
    if len(sources) != 1:
        raise ValueError("cross-section stream must have exactly one source")
    source = next(iter(sources.values()))
    batches = source["data_batches"]
    if batches != 1 or source["data_rows"] != rows:
        raise ValueError(
            "cross-section source did not emit the full input in one batch"
        )
    return batches


def _sample(rows: int, ordering: str) -> dict:
    table = _fixture(rows, ordering)
    gc.collect()
    # Linux clears only this fresh worker's high-water mark, after input setup.
    proc = Path("/proc/self")
    (proc / "clear_refs").write_text("5\n", encoding="ascii")
    before = read_memory_status((proc / "status").read_text(encoding="ascii"))
    start = time.perf_counter()
    output, status = asyncio.run(_drain(table))
    seconds = time.perf_counter() - start
    peak = read_memory_status((proc / "status").read_text(encoding="ascii"))
    return {
        "seconds": seconds,
        "rss_peak_bytes": peak["lifetime_peak_rss_bytes"],
        "rss_before_bytes": before["rss_bytes"],
        "source_batches": _check_source(status, rows),
        "correctness": {
            "passed": True,
            "rows": output.num_rows,
            "output_sha256": _validate_output(output, rows, ordering),
        },
    }


class CrossSectionOrderCase:
    """Measure each sample in a fresh process with the worker's wheel and settings."""

    def __init__(self, case: dict, root: Path) -> None:
        self._rows = case["rows"]
        self._ordering = case["ordering"]
        _validate_case(self._rows, self._ordering)
        self._root = root.resolve()
        self._sample_number = 0

    def sample(self) -> dict:
        root = self._root / f"sample-{self._sample_number:02d}"
        self._sample_number += 1
        result = root / "result.json"
        asyncio.run(
            command(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.engine_cross_section",
                    str(self._rows),
                    self._ordering,
                    str(Path(native.__file__).resolve()),
                    str(result),
                ],
                cwd=ROOT,
                log=root / "sample.log",
                timeout=60,
            )
        )
        return json.loads(result.read_text(encoding="utf-8"))

    def finish(self) -> dict:
        return {"state": "completed"}

    def close(self) -> None:
        """Each synchronous sample settles its own child before returning."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=int)
    parser.add_argument("ordering", choices=ORDERINGS)
    parser.add_argument("expected_native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _validate_case(args.rows, args.ordering)
    if Path(native.__file__).resolve() != args.expected_native.resolve():
        raise ValueError(
            "cross-section benchmark child loaded a different native module"
        )
    pa.set_cpu_count(4)
    write_json(args.output, _sample(args.rows, args.ordering))


if __name__ == "__main__":
    main()
