"""Drain a bounded union and preserve duplicates and nulls."""

from __future__ import annotations

import asyncio

import pyarrow as pa

from examples._paired import check_union, union_all


async def main() -> None:
    result, inputs = union_all()
    async with result.stream(
        {name: [table] for name, table in inputs.items()}
    ) as stream:
        table = pa.concat_tables([table async for table in stream])
    check_union(table)
    print(table.to_pydict())


if __name__ == "__main__":
    asyncio.run(main())
