"""Collect a bounded union and preserve duplicates and nulls."""

from __future__ import annotations

from examples._paired import check_union, union_all


def main() -> None:
    result, inputs = union_all()
    table = result.collect(inputs)
    check_union(table)
    print(table.to_pydict())


if __name__ == "__main__":
    main()
