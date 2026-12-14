"""Check ordered finite SQL against the public result and telemetry contract."""

from __future__ import annotations

import pyarrow as pa
import pytest

import calc_flow as cf

_AVG = """
    SELECT seq, AVG(x) OVER (PARTITION BY code ORDER BY ts, seq
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS mean
    FROM input
"""
_ASOF = """
    SELECT input.seq, ref.x AS price FROM input LEFT JOIN
      (SELECT code, ts, x, ROW_NUMBER() OVER
        (PARTITION BY code, ts ORDER BY seq DESC) AS pos FROM ref) AS ref
    ON input.code = ref.code AND input.ts = ref.ts AND ref.pos = 1
"""


def _batch(times, keys, values, *, chunk=2):
    table = pa.table(
        {
            "ts": pa.array(times, type=pa.timestamp("us", tz="UTC")),
            "seq": pa.array(range(len(times)), type=pa.uint64()),
            "code": pa.array(keys, type=pa.string()),
            "x": pa.array(values, type=pa.float64()),
        }
    )
    return cf.Batch.from_pyarrow(
        pa.Table.from_batches(table.to_batches(max_chunksize=chunk))
    )


def test_average_rechecks_order_and_state_with_one_compiled_plan():
    plan = cf.PipelineBuilder("prefix").sql("avg", _AVG).compile_batch()
    inputs = [
        ([1, 1, 2, 3], [1.0, 4.0, 3.0, 6.0], [1.0, 4.0, 2.0, 10.0 / 3.0], True),
        ([2, 1, 1, 3], [1.0, 4.0, 3.0, 6.0], [2.0, 4.0, 3.0, 10.0 / 3.0], False),
        ([1, 1, 2, 3], [None, 4.0, 3.0, 6.0], [None, 4.0, 3.0, 4.5], False),
        ([1, 1, 2, 3], [2.0, 8.0, 6.0, 12.0], [2.0, 8.0, 4.0, 20.0 / 3.0], True),
    ]
    for times, values, expected, eligible in inputs:
        data = _batch(times, ["A", "B", "A", "A"], values)
        result = plan.execute({"input": data})
        table = result.outputs["output"].to_pyarrow()
        assert table.sort_by("seq")["mean"].to_pylist() == expected
        metric = result.datafusion_metrics[0]
        assert ("CalcFlowOrderedAvgExec" in metric["physical_plan"]) == eligible
        if eligible:
            assert metric["rolling_rewritten_windows"] == 1
            assert metric["window_partition_rows"] == [4]
            assert metric["sort_operator_count"] == 0


@pytest.mark.parametrize("downstream", [True, False])
def test_average_preserves_downstream_and_disabled_rewrite_paths(downstream):
    builder = (
        cf.PipelineBuilder("guard")
        .with_datafusion_config(enable_rolling_rewrite=downstream)
        .sql("avg", _AVG)
    )
    if downstream:
        builder = builder.sql("out", "SELECT * FROM input").connect("avg", "out")
    data = _batch([1, 1, 2], ["a", "b", "a"], [1.0, 2.0, 4.0])
    result = builder.compile_batch().execute({"input": data})
    assert "CalcFlowOrderedAvgExec" not in result.datafusion_metrics[0]["physical_plan"]
    assert result.outputs["output"].to_pyarrow().sort_by("seq")["mean"].to_pylist() == [
        1.0,
        2.0,
        2.5,
    ]


def test_ordered_asof_matches_across_blocks_without_reordering_left_rows():
    plan = (
        cf.PipelineBuilder("matches")
        .with_datafusion_config(
            target_partitions=4, min_rows_per_partition=1, batch_size=2
        )
        .sql("prices", _ASOF, aliases=("input", "ref"))
        .compile_batch()
    )
    left = _batch([1, 1, 1, 2, 3], ["a", None, "a", "b", "b"], [0.0] * 5)
    right = _batch([1, 1, 1, 2], ["a", None, "a", "b"], [1.0, 2.0, 3.0, 4.0])
    result = plan.execute({"input": left, "ref": right})
    table = result.outputs["output"].to_pyarrow()
    assert table["seq"].to_pylist() == list(range(5))
    assert table["price"].to_pylist() == [3.0, None, 3.0, 4.0, None]
    metric = result.datafusion_metrics[0]
    assert "CalcFlowOrderedAsofExec" in metric["physical_plan"]
    assert metric["output_partition_rows"] == [5]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([-0.0, 0.0, -0.0], [0.0, 0.0, 0.0]),
        ([1e308, 1e308, -1e308], [1e308, float("inf"), float("inf")]),
        ([1e19, 1.0, -1e19, 1.0], [1e19, 5e18, 0.0, 0.25]),
    ],
)
def test_average_preserves_prefix_rounding_and_overflow(values, expected):
    plan = cf.PipelineBuilder("prefix").sql("avg", _AVG).compile_batch()
    data = _batch(range(len(values)), ["A"] * len(values), values)
    result = plan.execute({"input": data})
    assert "CalcFlowOrderedAvgExec" in result.datafusion_metrics[0]["physical_plan"]
    actual = result.outputs["output"].to_pyarrow().sort_by("seq")["mean"]
    assert [x.hex() for x in actual.to_pylist()] == [x.hex() for x in expected]
