"""Finalize the same fixed-width windows on real EOF."""

from __future__ import annotations

import asyncio

import pyarrow as pa

import calc_flow as cf
from examples._paired import check_windows, tumbling_window


async def main() -> None:
    result, batches = tumbling_window()
    options = cf.RunOptions(watermarks=cf.DisabledWatermarks())
    async with result.stream(batches, options=options) as stream:
        bars = pa.concat_tables([table async for table in stream])
    check_windows(bars)
    print(bars.to_pydict())


if __name__ == "__main__":
    asyncio.run(main())
