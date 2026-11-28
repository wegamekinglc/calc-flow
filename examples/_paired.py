"""Shared Arrow inputs and result checks for the paired examples."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from datetime import timedelta

import pyarrow as pa

import calc_flow as cf


def order_totals() -> tuple[cf.TableExpr, tuple[pa.Table, ...]]:
    orders = pa.table(
        {
            "order_id": [1, 2, 3, 4],
            "quantity": [2, 1, 3, 4],
            "price": [10.0, 5.0, 10.0, None],
        }
    )
    source = cf.table_input("orders", schema=orders.schema)
    gross = source.with_columns(
        gross=cf.row.cast(source["quantity"], "float64") * source["price"]
    )
    result = gross.filter(gross["gross"] >= 20.0).select(
        "order_id", net=gross["gross"] * 0.9
    )
    return result, (orders.slice(0, 2), orders.slice(2))


def check_orders(result: pa.Table) -> None:
    assert result.schema == pa.schema([("order_id", pa.int64()), ("net", pa.float64())])
    assert result.sort_by("order_id").to_pydict() == {
        "order_id": [1, 3],
        "net": [18.0, 27.0],
    }


def grouped_totals() -> tuple[cf.TableExpr, tuple[pa.Table, ...]]:
    first = pa.table({"account": ["b", "a"], "quantity": [2, 1]})
    second = pa.table({"account": ["a", "b", "a"], "quantity": [4, -1, 3]})
    source = cf.table_input("trades", schema=first.schema)
    result = source.sql(
        "SELECT account, SUM(quantity) AS total FROM input GROUP BY account"
    )
    return result, (first, second)


def check_groups(result: pa.Table, totals: list[int]) -> None:
    assert result.schema == pa.schema([("account", pa.string()), ("total", pa.int64())])
    assert result.sort_by("account").to_pydict() == {
        "account": ["a", "b"],
        "total": totals,
    }


def tumbling_window() -> tuple[cf.TableExpr, tuple[pa.Table, ...]]:
    trades = pa.table(
        {
            "ts": pa.array([-1, 0, 9, 10], type=pa.timestamp("us")),
            "q": pa.array([2, 3, None, 5], type=pa.int8()),
        }
    )
    source = cf.table_input("trades", schema=trades.schema)
    result = cf.window.tumbling(
        source,
        event_time="ts",
        size_micros=10,
        aggregates=[
            cf.window.count("q", output="n"),
            cf.window.sum("q", output="volume"),
        ],
    )
    return result, (trades.slice(0, 2), trades.slice(2))


def check_windows(result: pa.Table) -> None:
    assert result.schema.types == [
        pa.timestamp("us", tz="UTC"),
        pa.timestamp("us", tz="UTC"),
        pa.uint64(),
        pa.int64(),
    ]
    result = result.sort_by("window_start")
    assert result["window_start"].cast(pa.int64()).to_pylist() == [-10, 0, 10]
    assert result["window_end"].cast(pa.int64()).to_pylist() == [0, 10, 20]
    assert result["n"].to_pylist() == [1, 1, 1]
    assert result["volume"].to_pylist() == [2, 3, 5]


def union_all() -> tuple[cf.TableExpr, dict[str, pa.Table]]:
    schema = pa.schema([("x", pa.int64())])
    left = cf.table_input("a", schema=schema)
    right = cf.table_input("b", schema=schema)
    return left.union_all(right), {
        "a": pa.table({"x": [1, None, 1]}, schema=schema),
        "b": pa.table({"x": [1, 2]}, schema=schema),
    }


def check_union(result: pa.Table) -> None:
    assert result.schema == pa.schema([("x", pa.int64())])
    assert Counter(result["x"].to_pylist()) == Counter([1, None, 1, 1, 2])


def asof_join() -> tuple[cf.TableExpr, dict[str, pa.Table]]:
    schema = pa.schema(
        [
            pa.field("k", pa.int64(), False),
            pa.field("ts", pa.timestamp("us", tz="UTC"), False),
            pa.field("seq", pa.uint64(), False),
        ]
    )
    left, right = (
        cf.table_input(
            name, schema=schema, entity_by=["k"], event_time="ts", sequence_by=["seq"]
        )
        for name in ("a", "b")
    )
    result = left.stream_asof_join(
        right,
        tolerance=timedelta(microseconds=2),
        limits=cf.AsofStateLimits(100, 1_048_576),
    )
    return result, {
        "a": pa.table({"k": [1, 1], "ts": [10, 20], "seq": [1, 2]}, schema=schema),
        "b": pa.table(
            {"k": [1, 1, 1], "ts": [8, 9, 9], "seq": [1, 2, 10]}, schema=schema
        ),
    }


def check_asof(result: pa.Table) -> None:
    result = result.sort_by("left__seq")
    assert result["right__seq"].type == pa.uint64()
    assert result["right__seq"].to_pylist() == [10, None]
    assert result["right__ts"].cast(pa.int64()).to_pylist() == [9, None]


def grouped_prefixes(batches: tuple[pa.Table, ...]) -> Iterable[pa.Table]:
    for end in range(1, len(batches) + 1):
        yield pa.concat_tables(batches[:end])
