"""Calculate and filter order totals synchronously."""

from __future__ import annotations

import pyarrow as pa

import calc_flow as cf
from examples._paired import check_orders, order_totals


def main() -> None:
    result, batches = order_totals()
    options = cf.RunOptions(datafusion=cf.DataFusionConfig(target_partitions=1))
    totals = result.collect(pa.concat_tables(batches), options=options)
    check_orders(totals)
    print(totals.sort_by("order_id").to_pydict())


if __name__ == "__main__":
    main()
