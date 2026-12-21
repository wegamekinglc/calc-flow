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


def _periodic_rolling_table(rows: int, entities: int) -> pa.Table:
    schema = pa.schema(
        [
            pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("seq", pa.uint64(), nullable=False),
            pa.field("code", pa.string(), nullable=False),
            pa.field("x", pa.float64(), nullable=False),
        ]
    )
    return pa.table(
        {
            "ts": [i // entities * 1_000_000 for i in range(rows)],
            "seq": list(range(rows)),
            "code": [f"S{i % entities:02d}" for i in range(rows)],
            "x": [100.0 + (i % 19) * 0.25 for i in range(rows)],
        },
        schema=schema,
    )


def _hex_values(values: list[float | None]) -> list[str | None]:
    return [None if v is None else v.hex() for v in values]


def test_ordered_cs_mean_and_rolling_windows_emit_expected_telemetry_and_values():
    cs_sql = "SELECT seq, AVG(x) OVER (PARTITION BY ts) AS value FROM input"
    sma_sql = (
        "SELECT ts, seq, code, x, "
        "CASE WHEN COUNT(x) OVER w = 3 THEN AVG(x) OVER w END AS value "
        "FROM input WINDOW w AS (PARTITION BY code ORDER BY ts, seq "
        "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)"
    )
    dual_sql = (
        "SELECT ts, seq, code, x, "
        "CASE WHEN COUNT(x) OVER slow = 3 "
        "THEN AVG(x) OVER fast - AVG(x) OVER slow END AS value "
        "FROM input WINDOW slow AS (PARTITION BY code ORDER BY ts, seq "
        "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), "
        "fast AS (PARTITION BY code ORDER BY ts, seq "
        "ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)"
    )
    data = _batch(
        [1, 1, 2, 2, 3, 3, 4, 4],
        ["A", "B", "A", "B", "A", "B", "A", "B"],
        [1.0, 3.0, 2.0, 6.0, 3.0, 9.0, 4.0, 12.0],
        chunk=4,
    )
    cs_res = (
        cf.PipelineBuilder("cs")
        .sql("q", cs_sql)
        .compile_batch()
        .execute({"input": data})
    )
    cs_metric = cs_res.datafusion_metrics[0]
    assert "CalcFlowOrderedCsMeanExec" in cs_metric["physical_plan"]
    assert cs_metric["sort_operator_count"] == 0
    assert cs_metric["rolling_rewritten_windows"] == 1
    assert cs_res.outputs["output"].to_pyarrow().sort_by("seq")[
        "value"
    ].to_pylist() == [
        2.0,
        2.0,
        4.0,
        4.0,
        6.0,
        6.0,
        8.0,
        8.0,
    ]

    sma_res = (
        cf.PipelineBuilder("sma")
        .sql("q", sma_sql)
        .compile_batch()
        .execute({"input": data})
    )
    sma_metric = sma_res.datafusion_metrics[0]
    assert "CalcFlowOrderedRollingExec" in sma_metric["physical_plan"]
    assert sma_metric["sort_operator_count"] == 0
    assert sma_metric["rolling_rewritten_windows"] == 2
    assert sma_res.outputs["output"].to_pyarrow().sort_by("seq")[
        "value"
    ].to_pylist() == [
        None,
        None,
        None,
        None,
        2.0,
        6.0,
        3.0,
        9.0,
    ]

    dual_res = (
        cf.PipelineBuilder("dual")
        .sql("q", dual_sql)
        .compile_batch()
        .execute({"input": data})
    )
    dual_metric = dual_res.datafusion_metrics[0]
    assert "CalcFlowOrderedRollingExec" in dual_metric["physical_plan"]
    assert dual_metric["sort_operator_count"] == 0
    assert dual_metric["rolling_rewritten_windows"] == 3
    assert dual_res.outputs["output"].to_pyarrow().sort_by("seq")[
        "value"
    ].to_pylist() == [
        None,
        None,
        None,
        None,
        0.5,
        1.5,
        0.5,
        1.5,
    ]


def test_program_batch_sql_routes_through_ordered_avg():
    data = _batch(
        [1, 1, 2, 2, 3, 3],
        ["A", "B", "A", "B", "A", "B"],
        [1.0, 4.0, 3.0, 8.0, 5.0, 12.0],
    )
    table = data.to_pyarrow()
    quotes = cf.table_input(
        "input",
        schema=table.schema,
        entity_by=("code",),
        event_time="ts",
        sequence_by=("seq",),
    )
    prog = cf.Program(
        "prog-avg",
        mode="batch",
        inputs=(quotes,),
        outputs=(("out", cf.sql(_AVG, input=quotes)),),
    )
    plan = prog.compile_batch()
    (in_key,) = plan.external_inputs
    (out_key,) = plan.external_outputs
    result = plan.execute({in_key: data})
    metric = result.datafusion_metrics[0]
    assert "CalcFlowOrderedAvgExec" in metric["physical_plan"]
    assert metric["sort_operator_count"] == 0
    out = result.outputs[out_key].to_pyarrow().sort_by("seq")["mean"].to_pylist()
    assert out == [1.0, 4.0, 2.0, 6.0, 3.0, 8.0]


def test_program_batch_symbolic_rolling_periodic_parity():
    table = _periodic_rolling_table(259, 8)
    chunked = pa.Table.from_batches(table.to_batches(max_chunksize=32))
    quotes = cf.table_input(
        "input",
        schema=table.schema,
        entity_by=("code",),
        event_time="ts",
        sequence_by=("seq",),
    )
    exprs = [
        quotes.with_columns(
            v=cf.ts.mean(quotes["x"], window=cf.rows(5), min_periods=5)
        ),
        quotes.with_columns(
            v=cf.ts.mean(quotes["x"], window=cf.rows(3), min_periods=3)
            - cf.ts.mean(quotes["x"], window=cf.rows(7), min_periods=7)
        ),
        quotes.with_columns(v=cf.ts.ewma(quotes["x"], span=5, min_periods=1)),
        quotes.select("seq", v=cf.ts.average(quotes["x"])),
    ]
    for idx, expr in enumerate(exprs):
        prog = cf.Program(
            f"sym-{idx}", mode="batch", inputs=(quotes,), outputs=(("out", expr),)
        )
        actual = prog.collect({"input": chunked})["out"].sort_by("seq")["v"].to_pylist()
        expected = (
            prog.collect({"input": table.combine_chunks()})["out"]
            .sort_by("seq")["v"]
            .to_pylist()
        )
        assert _hex_values(actual) == _hex_values(expected)
