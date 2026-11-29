"""Emit a projection of incoming orders and drain it through EOF."""

from __future__ import annotations

import asyncio

import pyarrow as pa

from examples._paired import check_orders, order_totals


async def main() -> None:
    result, batches = order_totals()
    async with result.stream(batches) as stream:
        totals = pa.concat_tables([table async for table in stream])
    check_orders(totals)
    print(totals.sort_by("order_id").to_pydict())


if __name__ == "__main__":
    asyncio.run(main())
