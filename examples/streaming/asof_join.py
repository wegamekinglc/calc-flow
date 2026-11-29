"""Drain a bounded backward ASOF and check ties and unmatched rows."""

from __future__ import annotations

import asyncio

import pyarrow as pa

from examples._paired import asof_join, check_asof


async def main() -> None:
    result, inputs = asof_join()
    async with result.stream(
        {name: [table] for name, table in inputs.items()}
    ) as stream:
        table = pa.concat_tables([table async for table in stream])
    check_asof(table)
    print(table.to_pydict())


if __name__ == "__main__":
    asyncio.run(main())
