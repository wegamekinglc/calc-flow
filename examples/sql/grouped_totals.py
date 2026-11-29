"""Collect grouped trade totals over a complete input table."""

from __future__ import annotations

import pyarrow as pa

from examples._paired import check_groups, grouped_totals


def main() -> None:
    result, batches = grouped_totals()
    totals = result.collect(pa.concat_tables(batches))
    check_groups(totals, [8, 1])
    print(totals.sort_by("account").to_pydict())


if __name__ == "__main__":
    main()
