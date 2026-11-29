"""Check each cumulative grouped snapshot against batch collection."""

from __future__ import annotations

import asyncio

import pyarrow as pa

from examples._paired import check_equal, check_groups, grouped_prefixes, grouped_totals


async def snapshots() -> list[pa.Table]:
    result, batches = grouped_totals()
    async with result.stream(batches) as stream:
        return [table.sort_by("account") async for table in stream]


def main() -> None:
    result, batches = grouped_totals()
    expected = [
        result.collect(prefix).sort_by("account")
        for prefix in grouped_prefixes(batches)
    ]
    for table, totals in zip(expected, ([1, 2], [8, 1])):
        check_groups(table, totals)
    observed = asyncio.run(snapshots())
    check_equal(observed, expected, "Streaming group snapshots")
    print([table.to_pydict() for table in observed])


if __name__ == "__main__":
    main()
