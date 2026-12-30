from __future__ import annotations

import pyarrow as pa
import pytest

import calc_flow.symbolic.lower.segments as segments
from calc_flow import Batch, Runtime, compute
from calc_flow.symbolic import (
    ColumnExpr,
    FeatureSet,
    Field,
    Program,
    TableExpr,
    rows,
    table,
    table_input,
    ts,
)
from calc_flow.symbolic.lower import lower_program_document


def _ordered() -> TableExpr:
    return table_input(
        "quotes",
        schema=[
            Field("ts", "timestamp[us, UTC]", nullable=False),
            Field("symbol", "string", nullable=False),
            Field("seq", "uint64", nullable=False),
            Field("x", "float64", nullable=True),
        ],
        entity_by=["symbol"],
        event_time="ts",
        sequence_by=["seq"],
    )


def _xy() -> TableExpr:
    return table_input(
        "quotes",
        schema=[
            Field("x", "float64", nullable=False),
            Field("y", "float64", nullable=False),
        ],
    )


def _xy_batch() -> pa.Table:
    schema = pa.schema(
        [
            pa.field("x", pa.float64(), nullable=False),
            pa.field("y", pa.float64(), nullable=False),
        ]
    )
    return pa.table(
        {
            "x": pa.array([1.0, 2.0, 3.0], type=pa.float64()),
            "y": pa.array([4.0, 5.0, 6.0], type=pa.float64()),
        },
        schema=schema,
    )


def _nodes(document: dict) -> list[dict]:
    return document["graph"]["nodes"]


def test_twenty_independent_outputs_form_one_fused_node() -> None:
    quotes = _xy()
    features = [
        (f"feature_{index}", (quotes["x"] + float(index)) * quotes["y"])
        for index in range(20)
    ]
    signals = quotes.with_columns(FeatureSet(features))
    program = Program(
        "p", engine="sql", inputs=[quotes], outputs=[("signals", signals)]
    )

    document = lower_program_document(program, Runtime(), "batch")

    nodes = _nodes(document)
    assert len(nodes) == 1
    operator = nodes[0]["operator"]
    assert operator["kind"] == "expression"
    assert len(operator["select"]) == 22


def test_shared_subexpression_is_computed_once() -> None:
    quotes = _xy()
    shared = quotes["x"] * quotes["y"]
    signals = quotes.with_columns(
        FeatureSet(
            [
                ("a", shared + 1.0),
                ("b", shared + 2.0),
                ("c", shared + 3.0),
            ]
        )
    )
    program = Program(
        "p", engine="sql", inputs=[quotes], outputs=[("signals", signals)]
    )

    document = lower_program_document(program, Runtime(), "batch")

    nodes = _nodes(document)
    assert [node["id"] for node in nodes] == ["signals__cf_cse_1", "signals"]
    tier, final = nodes
    assert tier["operator"]["select"] == [
        '"x"',
        '"y"',
        '("x" * "y") AS "__cf_cse_0"',
    ]
    assert final["operator"]["select"] == [
        '"x"',
        '"y"',
        '("__cf_cse_0" + 1.0) AS "a"',
        '("__cf_cse_0" + 2.0) AS "b"',
        '("__cf_cse_0" + 3.0) AS "c"',
    ]
    assert document["graph"]["edges"] == [
        {
            "source_node": "signals__cf_cse_1",
            "source_port": "output",
            "target_node": "signals",
            "target_port": "input",
        }
    ]

    plan = program.compile_batch(Runtime())
    result = plan.execute({"input": Batch.from_pyarrow(_xy_batch())})
    output = result.outputs["output"].to_pyarrow().to_pydict()
    assert output["a"] == [5.0, 11.0, 19.0]
    assert output["b"] == [6.0, 12.0, 20.0]
    assert output["c"] == [7.0, 13.0, 21.0]


def _run_cse_outputs(program: Program, data: pa.Table) -> dict:
    if program.mode == "batch":
        result = program.collect({"src": data})
    else:
        with program.session() as session:
            result = session.push({"src": data})
    return {name: table.to_pydict() for name, table in result.items()}


@pytest.mark.parametrize("mode", ["batch", "stream"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("identical", [False, True])
def test_cse_preserves_declared_output_named_like_a_tier(
    mode: str, reverse: bool, identical: bool
) -> None:
    data = pa.table({"x": [1, 2]})
    source = table_input("src", schema=data.schema)
    shared = source["x"] + 1
    other = source.select(__cf_cse_0=shared) if identical else source.select("x")
    outputs = [("out", source.select(a=shared, b=shared)), ("out__cf_cse_1", other)]

    program = Program("p", mode=mode, outputs=outputs[::-1] if reverse else outputs)
    assert _run_cse_outputs(program, data) == {
        "out": {"a": [2, 3], "b": [2, 3]},
        "out__cf_cse_1": {"__cf_cse_0": [2, 3]} if identical else {"x": [1, 2]},
    }


@pytest.mark.parametrize("mode", ["batch", "stream"])
@pytest.mark.parametrize(("name", "suffix"), [("out", "1_1"), ("o" * 54, "3")])
def test_nested_cse_avoids_occupied_suffixes_and_other_tiers(
    mode: str, name: str, suffix: str
) -> None:
    data = pa.table({"x": [1, 2]})
    source = table_input("src", schema=data.schema)
    inner = source["x"] + 1
    outer = inner * 2
    # At 64 characters a suffix can replace the tier number itself.
    first = f"{name}__cf_cse_1"
    occupied = f"{name}__cf_cse_{suffix}"
    outputs = [
        (name, source.select(a=outer, b=outer, c=inner)),
        (first, source.select("x")),
        (occupied, source.select(y=inner)),
    ]

    program = Program("p", mode=mode, outputs=outputs)
    graph = lower_program_document(program, Runtime(), mode)["graph"]
    parents = {edge["target_node"]: edge["source_node"] for edge in graph["edges"]}
    assert parents[name] == f"{name}__cf_cse_2"
    assert _run_cse_outputs(program, data) == {
        name: {"a": [4, 6], "b": [4, 6], "c": [2, 3]},
        first: {"x": [1, 2]},
        occupied: {"y": [2, 3]},
    }


def test_cse_preserves_plan_fingerprints_when_only_input_matches_tier() -> None:
    source = table_input("out__cf_cse_1", schema=pa.table({"x": [1, 2]}).schema)
    shared = source["x"] + 1
    program = Program(
        "p",
        mode="batch",
        outputs={"out": source.select(a=shared, b=shared), "other": source.select("x")},
    )

    assert program.compile_batch(Runtime()).fingerprint == (
        "a2d847b370d8bb2766900c263beb807b17719fc35e1b18953e33f331ca65754d"
    )
    assert program.for_mode("stream").compile_stream(Runtime()).fingerprint == (
        "e74604933fb3cdaa355b26b221d4d425217b4d3a5222e45698473204ddd5ddef"
    )


def test_cse_preserves_aliased_input_column() -> None:
    data = pa.table({"x": [2.0, 3.0], "__cf_cse_0": [101.0, 102.0]})

    def build(source: TableExpr) -> TableExpr:
        shared = source["x"] * 2.0
        return source.select(orig=source["__cf_cse_0"], a=shared + 1.0, b=shared + 2.0)

    assert compute(data, build).to_pydict() == {
        "orig": [101.0, 102.0],
        "a": [5.0, 7.0],
        "b": [6.0, 8.0],
    }

    source = table_input("input", schema=data.schema)
    program = Program("p", mode="batch", outputs={"signals": build(source)})
    tier, final = _nodes(lower_program_document(program, Runtime(), "batch"))
    assert tier["operator"]["select"] == [
        '"__cf_cse_0"',
        '("x" * 2.0) AS "__cf_cse_1"',
    ]
    assert final["operator"]["select"] == [
        '"__cf_cse_0" AS "orig"',
        '("__cf_cse_1" + 1.0) AS "a"',
        '("__cf_cse_1" + 2.0) AS "b"',
    ]


def test_cse_preserves_input_column_used_only_by_filter() -> None:
    data = pa.table({"x": [2.0, 3.0], "__cf_cse_0": [101.0, -1.0]})

    def build(source: TableExpr) -> TableExpr:
        filtered = source.filter(source["__cf_cse_0"] > 0.0)
        shared = filtered["x"] * 2.0
        return filtered.select(a=shared + 1.0, b=shared + 2.0)

    result = compute(data, build)
    assert result.num_rows == 1
    assert result.to_pydict() == {"a": [5.0], "b": [6.0]}


def test_unused_input_with_cse_name_preserves_plan_fingerprint() -> None:
    source = table_input(
        "input", schema=[Field("x", "float64"), Field("__cf_cse_0", "float64")]
    )
    shared = source["x"] * 2.0
    signals = source.select(a=shared + 1.0, b=shared + 2.0)
    program = Program("p", mode="batch", outputs={"signals": signals})

    assert program.compile_batch(Runtime()).fingerprint == (
        "fedc87c61699bf8436764c1b8c176a49959605095913b86589994e459b1c5b78"
    )


def test_nested_cse_passes_through_reused_input_name_once() -> None:
    data = pa.table({"__cf_cse_0": [2.0, 3.0], "__cf_cse_2": [101.0, 102.0]})

    def build(source: TableExpr) -> TableExpr:
        inner = source["__cf_cse_0"] * 2.0
        outer = inner + 1.0
        return source.select(a=outer * 4.0, b=outer * 3.0, c=inner + 5.0)

    expected = {"a": [20.0, 28.0], "b": [15.0, 21.0], "c": [9.0, 11.0]}
    assert compute(data, build).to_pydict() == expected

    source = table_input("input", schema=data.schema)
    program = Program("p", mode="stream", outputs={"signals": build(source)})
    with program.session() as session:
        assert session.push({"input": data})["signals"].to_pydict() == expected

    _, second, _ = _nodes(lower_program_document(program, Runtime(), "stream"))
    assert second["operator"]["select"] == [
        '"__cf_cse_2"',
        '("__cf_cse_2" + 1.0) AS "__cf_cse_1"',
    ]


def test_nested_sharing_materializes_deeply_first() -> None:
    quotes = _xy()
    inner = quotes["x"] * quotes["y"]
    middle = inner + 1.0
    signals = quotes.with_columns(
        FeatureSet(
            [
                ("a", middle * 2.0),
                ("b", middle * 3.0),
                ("c", inner + 5.0),
            ]
        )
    )
    program = Program(
        "p", engine="sql", inputs=[quotes], outputs=[("signals", signals)]
    )

    document = lower_program_document(program, Runtime(), "batch")

    nodes = _nodes(document)
    assert [node["id"] for node in nodes] == [
        "signals__cf_cse_1",
        "signals__cf_cse_2",
        "signals",
    ]
    first, second, final = nodes
    assert first["operator"]["select"] == [
        '"x"',
        '"y"',
        '("x" * "y") AS "__cf_cse_1"',
    ]
    assert second["operator"]["select"] == [
        '"x"',
        '"y"',
        '"__cf_cse_1"',
        '("__cf_cse_1" + 1.0) AS "__cf_cse_0"',
    ]
    assert final["operator"]["select"] == [
        '"x"',
        '"y"',
        '("__cf_cse_0" * 2.0) AS "a"',
        '("__cf_cse_0" * 3.0) AS "b"',
        '("__cf_cse_1" + 5.0) AS "c"',
    ]

    plan = program.compile_batch(Runtime())
    result = plan.execute({"input": Batch.from_pyarrow(_xy_batch())})
    output = result.outputs["output"].to_pyarrow().to_pydict()
    assert output["a"] == [10.0, 22.0, 38.0]
    assert output["b"] == [15.0, 33.0, 57.0]
    assert output["c"] == [9.0, 15.0, 23.0]


def test_filter_predicate_shares_the_materialized_subexpression() -> None:
    quotes = _xy()
    shared = quotes["x"] * quotes["y"]
    derived = quotes.with_columns(
        FeatureSet([("a", shared + 1.0), ("b", shared + 2.0)])
    )
    filtered = table.filter(derived, shared > 5.0)
    program = Program(
        "p", engine="sql", inputs=[quotes], outputs=[("signals", filtered)]
    )

    document = lower_program_document(program, Runtime(), "batch")

    nodes = _nodes(document)
    assert [node["id"] for node in nodes] == ["signals__cf_cse_1", "signals"]
    tier, final = nodes
    assert tier["operator"]["select"] == [
        '"x"',
        '"y"',
        '("x" * "y") AS "__cf_cse_0"',
    ]
    assert final["operator"]["filter"] == '("__cf_cse_0" > 5.0)'
    assert final["operator"]["select"] == [
        '"x"',
        '"y"',
        '("__cf_cse_0" + 1.0) AS "a"',
        '("__cf_cse_0" + 2.0) AS "b"',
    ]

    plan = program.compile_batch(Runtime())
    result = plan.execute({"input": Batch.from_pyarrow(_xy_batch())})
    output = result.outputs["output"].to_pyarrow().to_pydict()
    assert output["x"] == [2.0, 3.0]
    assert output["a"] == [11.0, 19.0]


def test_trivial_subexpressions_are_never_materialized() -> None:
    quotes = _xy()
    signals = quotes.with_columns(
        FeatureSet([("a", quotes["x"] + quotes["y"]), ("b", quotes["x"] - quotes["y"])])
    )
    program = Program(
        "p", engine="sql", inputs=[quotes], outputs=[("signals", signals)]
    )

    document = lower_program_document(program, Runtime(), "batch")

    nodes = _nodes(document)
    assert len(nodes) == 1
    assert nodes[0]["operator"]["select"] == [
        '"x"',
        '"y"',
        '("x" + "y") AS "a"',
        '("x" - "y") AS "b"',
    ]


def test_identical_features_share_one_materialized_column() -> None:
    quotes = _xy()
    signals = quotes.with_columns(
        FeatureSet([("a", quotes["x"] * quotes["y"]), ("b", quotes["x"] * quotes["y"])])
    )
    program = Program(
        "p", engine="sql", inputs=[quotes], outputs=[("signals", signals)]
    )

    document = lower_program_document(program, Runtime(), "batch")

    nodes = _nodes(document)
    assert [node["id"] for node in nodes] == ["signals__cf_cse_1", "signals"]
    tier, final = nodes
    assert tier["operator"]["select"] == [
        '"x"',
        '"y"',
        '("x" * "y") AS "__cf_cse_0"',
    ]
    assert final["operator"]["select"] == [
        '"x"',
        '"y"',
        '"__cf_cse_0" AS "a"',
        '"__cf_cse_0" AS "b"',
    ]


def _diamond(expr: ColumnExpr, depth: int) -> ColumnExpr:
    for _ in range(depth):
        expr = expr + expr
    return expr


def test_inlining_builds_each_shared_subexpression_once(monkeypatch) -> None:
    calls = 0
    original = segments.build

    def counting_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(segments, "build", counting_build)
    quotes = _xy()
    signals = quotes.with_columns(FeatureSet([("z", _diamond(quotes["x"], 16))]))

    segments._resolve_table(signals._node, "signals")

    assert calls <= 2 * 16


def test_primitive_search_yields_each_shared_subtree_once() -> None:
    quotes = _ordered()
    mean = ts.mean(quotes["x"], window=rows(3))

    found = list(segments._find_rolling(_diamond(mean, 16)._node))

    assert [node.digest for node in found] == [mean._node.digest]


def test_deep_shared_subexpression_diamond_lowers_and_computes() -> None:
    depth = 64
    table = pa.table({"x": [1.0, 2.0]})

    result = compute(
        table, lambda source: source.select(y=_diamond(source["x"], depth))
    )

    assert result.column("y").to_pylist() == [2.0**depth, 2.0 ** (depth + 1)]
