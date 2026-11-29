"""Collect a bounded backward ASOF and check ties and unmatched rows."""

from __future__ import annotations

from examples._paired import asof_join, check_asof


def main() -> None:
    result, inputs = asof_join()
    table = result.collect(inputs)
    check_asof(table)
    print(table.to_pydict())


if __name__ == "__main__":
    main()
