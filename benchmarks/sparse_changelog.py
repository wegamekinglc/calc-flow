"""Measure the public async changelog stream on the grouped SUM sparse fixture."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from time import perf_counter_ns

import pyarrow as pa

import calc_flow as cf
from benchmarks.native_release_identity import file_hash, release_identity
from scripts.toolkit import worker_environment, write_json

FIXTURE_SHA256 = "641effd7042bd3d0cd1be8f3fef6e6b5d7d726b47c71eaf761a6ec76f10ff3e0"
OUTPUT = pa.schema(
    [
        ("account", pa.string()),
        ("stock", pa.string()),
        ("position", pa.int64()),
        pa.field("_cf_op", pa.string(), nullable=False),
    ]
)


COUNT_OUTPUT = OUTPUT.insert(3, pa.field("trade_count", pa.int64(), nullable=False))


def load_fixture(path: Path) -> tuple[pa.Table, ...]:
    if file_hash(path) != FIXTURE_SHA256:
        raise ValueError("expected grouped_sum_state_benchmark sparse.arrow")
    with pa.memory_map(str(path), "r") as source:
        batches = tuple(
            pa.Table.from_batches([batch]) for batch in pa.ipc.open_stream(source)
        )
    if [batch.num_rows for batch in batches] != [10_000, *([100] * 20)]:
        raise ValueError("unexpected sparse fixture batch boundaries")
    return batches


async def observe(
    batches: tuple[pa.Table, ...], *, with_count: bool = False
) -> tuple[int, list[pa.Table]]:
    async def source():
        for batch in batches:
            yield batch

    started = perf_counter_ns()
    flows = cf.table_input("trades", schema=batches[0].schema)
    trades = flows.filter(flows["flow_type"] == "trade")
    deltas = trades.select(
        "account",
        "stock",
        delta=cf.row.where(
            trades["side"] == "buy", trades["quantity"], -trades["quantity"]
        ),
    )
    count = ", COUNT(*) AS trade_count" if with_count else ""
    positions = deltas.changelog_sql(
        f"SELECT account, stock, SUM(delta) AS position{count} "
        "FROM input GROUP BY account, stock"
    )
    config = cf.StreamRuntimeConfig(
        checkpointing=False, sql_compact_state_budget=cf.StateBudget(10_000, 2**53 - 1)
    )
    async with positions.stream(source(), config=config) as stream:
        outputs = [table async for table in stream]
    return perf_counter_ns() - started, outputs


def _positions_after(
    previous: dict[tuple[str, str], tuple[int, int]],
    batch: pa.Table,
    *,
    with_count: bool,
) -> dict[tuple[str, str], tuple[int, int]]:
    positions = previous.copy()
    columns = ["account", "stock", "side", "quantity", "flow_type"]
    for account, stock, side, quantity, kind in zip(
        *batch.select(columns).to_pydict().values()
    ):
        if kind == "trade":
            key = (account, stock)
            position, trades = positions.get(key, (0, 0))
            delta = quantity if side == "buy" else -quantity
            positions[key] = (position + delta, trades + int(with_count))
    return positions


def _ordered_changes(previous, positions, *, with_count):
    width = 2 if with_count else 1
    for key, values in positions.items():
        if key not in previous or values != previous[key]:
            if key in previous:
                yield (*key, *previous[key][:width], "retract")
            yield (*key, *values[:width], "upsert")


def _checked_changes(table: pa.Table, expected, index: int, schema: pa.Schema):
    if not table.schema.equals(schema, check_metadata=True):
        raise ValueError(f"unexpected output schema at batch {index}: {table.schema}")
    changes = list(zip(*table.to_pydict().values()))
    if changes != list(expected):
        raise ValueError(f"incorrect ordered changelog at batch {index}")
    return changes


def validate(
    batches: tuple[pa.Table, ...], outputs: list[pa.Table], *, with_count: bool = False
) -> list[int]:
    if len(batches) != len(outputs):
        raise ValueError(f"expected {len(batches)} outputs, got {len(outputs)}")
    positions = {}
    reconstructed = {}
    schema = COUNT_OUTPUT if with_count else OUTPUT
    for index, (batch, table) in enumerate(zip(batches, outputs)):
        previous = positions
        positions = _positions_after(previous, batch, with_count=with_count)
        ordered = _ordered_changes(previous, positions, with_count=with_count)
        for account, stock, value, *tail in _checked_changes(
            table, ordered, index, schema
        ):
            key = (account, stock)
            if tail[-1] == "retract":
                del reconstructed[key]
            else:
                reconstructed[key] = (value, tail[0] if with_count else 0)
        if reconstructed != positions:
            raise ValueError(f"incorrect reconstructed positions at batch {index}")
    return [table.num_rows for table in outputs]


class SparseChangelogCase:
    """Own the isolated benchmark worker's event loop and sealed input."""

    def __init__(self, case: dict, _root: Path):
        batches = load_fixture(Path(case["fixture"]))
        self.batches = batches[:1] if case.get("bootstrap_only") else batches
        self.with_count = case.get("with_count", False)
        self.loop = asyncio.new_event_loop()

    def sample(self) -> dict:
        elapsed, outputs = self.loop.run_until_complete(
            observe(self.batches, with_count=self.with_count)
        )
        rows = validate(self.batches, outputs, with_count=self.with_count)
        return {
            "seconds": elapsed / 1e9,
            "verified_output_rows": rows,
            "correctness": {"passed": True, "rows": sum(rows)},
        }

    def finish(self) -> dict:
        return {"state": "completed"}

    def close(self) -> None:
        self.loop.close()


async def collect(batches: tuple[pa.Table, ...], metadata: dict, output: Path) -> None:
    report = {**metadata, "observations": []}
    write_json(output, report, exclusive=True)
    for round_number in (1, 2):
        for sample in range(11):
            elapsed, outputs = await observe(batches)
            rows = validate(batches, outputs)
            report["observations"].append(
                {
                    "round": round_number,
                    "sample": sample,
                    "warmup": sample == 0,
                    "elapsed_ns": elapsed,
                    "verified_output_rows": rows,
                }
            )
            write_json(output, report)
            del outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "contract": "calc-flow.public-sparse-changelog.v1",
        "build": release_identity(args.build),
        "environment": worker_environment(),
        "fixture_sha256": FIXTURE_SHA256,
        "harness_sha256": file_hash(Path(__file__)),
    }
    batches = load_fixture(args.fixture)
    asyncio.run(collect(batches, report, args.output))


if __name__ == "__main__":
    main()
