from __future__ import annotations

import asyncio
import gc
import threading
from datetime import datetime, timedelta, timezone

import pyarrow as pa
import pytest

import calc_flow as cf
from calc_flow import _native
from calc_flow.symbolic import (
    FeatureSet,
    Field,
    Program,
    parameter,
    rows,
    table_input,
    ts,
)

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
CONFIG = cf.StreamRuntimeConfig(checkpointing=False)
SCHEMA = pa.schema(
    [
        pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("seq", pa.uint64(), nullable=False),
        pa.field("x", pa.float64()),
    ]
)


def _quotes() -> cf.TableExpr:
    return table_input(
        "quotes",
        schema=[
            Field("ts", "timestamp[us, UTC]", nullable=False),
            Field("symbol", "string", nullable=False),
            Field("seq", "uint64", nullable=False),
            Field("x", "float64"),
        ],
        entity_by=["symbol"],
        event_time="ts",
        sequence_by=["seq"],
    )


def _signals(quotes: cf.TableExpr | None = None) -> cf.TableExpr:
    quotes = _quotes() if quotes is None else quotes
    return quotes.with_columns(
        FeatureSet([("avg", ts.mean(quotes["x"], window=rows(2)))])
    )


def _at(seconds: int) -> datetime:
    return BASE + timedelta(seconds=seconds)


def _rows(*entries: tuple[int, str, int, float]) -> pa.Table:
    return pa.table(
        {
            "ts": pa.array(
                [_at(seconds) for seconds, *_ in entries],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "symbol": [symbol for _, symbol, _, _ in entries],
            "seq": pa.array([seq for _, _, seq, _ in entries], type=pa.uint64()),
            "x": pa.array([x for *_, x in entries], type=pa.float64()),
        },
        schema=SCHEMA,
    )


def _explicit_session() -> cf.StreamSession[pa.Table]:
    return _signals().session(config=CONFIG, watermarks=cf.SourceProvidedWatermarks())


def test_session_lowers_the_program_once(monkeypatch) -> None:
    import calc_flow.symbolic.lower.program as lowering

    calls = 0
    original = lowering.lower_program_document

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(lowering, "lower_program_document", counting)
    with _explicit_session() as session:
        session.push(_rows((0, "a", 0, 1.0)), watermark=_at(0))
    assert calls == 1


def test_repeated_sessions_reuse_the_lowered_document(monkeypatch) -> None:
    import calc_flow.symbolic.lower.program as lowering

    calls = 0
    original = lowering.lower_program_document

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(lowering, "lower_program_document", counting)
    runtime = cf.Runtime()
    for _ in range(2):
        with _signals().session(
            runtime=runtime,
            config=CONFIG,
            watermarks=cf.SourceProvidedWatermarks(),
        ) as session:
            session.push(_rows((0, "a", 0, 1.0)), watermark=_at(0))
    assert calls == 1


def test_durable_session_checkpoint_restore(tmp_path) -> None:
    storage = cf.ManagedCheckpointRuntime(tmp_path / "managed")
    config = cf.StreamRuntimeConfig(checkpointing=True)
    with _signals().session(
        config=config,
        watermarks=cf.SourceProvidedWatermarks(),
        checkpoints=storage,
    ) as session:
        session.push(_rows((0, "a", 0, 1.0), (0, "b", 1, 2.0)), watermark=_at(0))
        assert session.checkpoint() == 1

    with _signals().session(
        config=config,
        watermarks=cf.SourceProvidedWatermarks(),
        checkpoints=cf.ManagedCheckpointRuntime(tmp_path / "managed"),
        restore=True,
    ) as restored:
        emitted = restored.push(_rows((1, "a", 2, 3.0)), watermark=_at(1))
        assert emitted["avg"][0].as_py() == 2.0
        assert restored.checkpoint() == 2


@pytest.mark.parametrize(
    ("statistic", "expected"),
    [
        (ts.all_true, [False, True, None, True]),
        (ts.any_true, [True, True, None, True]),
        (ts.count_positive, [1, 1, None, 1]),
    ],
)
def test_session_restores_indicator_with_unretained_required_column(
    tmp_path, statistic, expected
) -> None:
    schema = SCHEMA.append(pa.field("unused", pa.uint64(), nullable=False))
    source = table_input(
        "quotes",
        schema=schema,
        entity_by=["symbol"],
        event_time="ts",
        sequence_by=["seq"],
    )
    result = source.select("seq", value=statistic(source["x"], window=rows(2)))
    table = pa.table(
        {
            "ts": [_at(i) for i in range(6)],
            "seq": list(range(6)),
            "symbol": ["a"] * 6,
            "x": [1.0, 0.0, 2.0, None, float("nan"), 3.0],
            "unused": [42] * 6,
        },
        schema=schema,
    )
    options = {
        "config": cf.StreamRuntimeConfig(checkpointing=True),
        "watermarks": cf.SourceProvidedWatermarks(),
    }
    path = tmp_path / "managed"
    with result.session(
        **options, checkpoints=cf.ManagedCheckpointRuntime(path)
    ) as session:
        session.push(table.slice(0, 2), watermark=_at(1))
        assert session.checkpoint() == 1
    with result.session(
        **options, checkpoints=cf.ManagedCheckpointRuntime(path), restore=True
    ) as restored:
        output = restored.push(table.slice(2), watermark=_at(5))
        assert output["seq"].to_pylist() == [2, 3, 4, 5]
        assert output["value"].to_pylist() == expected
        assert restored.checkpoint() == 2


def test_session_rejects_invalid_checkpoint_controls(tmp_path) -> None:
    with pytest.raises(TypeError, match="session.checkpoints"):
        _signals().session(
            config=cf.StreamRuntimeConfig(checkpointing=True),
            checkpoints=tmp_path,
        )
    with pytest.raises(TypeError, match="session.restore"):
        _signals().session(
            config=cf.StreamRuntimeConfig(checkpointing=False),
            restore=1,
        )


def test_checkpoint_rejects_running_loop(tmp_path) -> None:
    session = _signals().session(
        config=cf.StreamRuntimeConfig(checkpointing=True),
        checkpoints=cf.ManagedCheckpointRuntime(tmp_path / "managed"),
    )

    async def run() -> None:
        with pytest.raises(RuntimeError, match="cannot run inside an event loop"):
            session.checkpoint()

    asyncio.run(run())
    session.close()


def test_table_session_matches_stream_under_source_provided_watermarks() -> None:
    pushes = [
        (_rows((0, "a", 0, 1.0), (0, "b", 1, 2.0)), _at(0)),
        (_rows((1, "a", 2, 3.0)), _at(1)),
        (_rows((2, "b", 3, 4.0), (3, "a", 4, 5.0)), _at(2)),
    ]
    with _explicit_session() as session:
        emitted = [session.push(table, watermark=at) for table, at in pushes]
        emitted.append(session.finish())

    async def feed():
        for table, at in pushes:
            yield table
            yield cf.Watermark(at)

    async def collect() -> list[pa.Table]:
        async with _signals().stream(
            feed(), config=CONFIG, watermarks=cf.SourceProvidedWatermarks()
        ) as results:
            return [table async for table in results]

    expected = asyncio.run(collect())
    assert [table.num_rows for table in emitted] == [2, 1, 1, 1]
    assert [
        row
        for table in emitted
        for row in table.select(["symbol", "seq", "avg"]).to_pylist()
    ] == [
        row
        for table in expected
        for row in table.select(["symbol", "seq", "avg"]).to_pylist()
    ]


def test_indicator_session_matches_stream_under_source_provided_watermarks() -> None:
    quotes = _quotes()
    macd = ts.macd_components(quotes["x"], fast_span=1, slow_span=2, signal_span=1)
    signals = quotes.with_columns(
        FeatureSet(
            [
                ("rsi", ts.rsi(quotes["x"], period=2)),
                ("histogram", macd.histogram),
            ]
        )
    )
    pushes = [
        (_rows((0, "a", 0, 1.0)), _at(0)),
        (_rows((1, "a", 1, 2.0)), _at(1)),
        (_rows((2, "a", 2, 4.0)), _at(2)),
    ]
    with signals.session(
        config=CONFIG, watermarks=cf.SourceProvidedWatermarks()
    ) as session:
        emitted = [session.push(table, watermark=at) for table, at in pushes]
        emitted.append(session.finish())

    async def feed():
        for table, at in pushes:
            yield table
            yield cf.Watermark(at)

    async def collect() -> list[pa.Table]:
        async with signals.stream(
            feed(), config=CONFIG, watermarks=cf.SourceProvidedWatermarks()
        ) as results:
            return [table async for table in results]

    expected = asyncio.run(collect())
    assert [
        row
        for table in emitted
        for row in table.select(["symbol", "seq", "rsi", "histogram"]).to_pylist()
    ] == [
        row
        for table in expected
        for row in table.select(["symbol", "seq", "rsi", "histogram"]).to_pylist()
    ]


def test_native_array_sequence_session_accepts_native_and_numpy_backed_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    import calc_flow.array as cfa

    runtime = cf.Runtime()
    cfa.register_native(runtime)
    plan = (
        cf.PipelineBuilder("native-sequence-session")
        .external(
            "sequence",
            "native",
            "array_sequence",
            "1",
            {
                "ir_version": 1,
                "input_dtype": "float64",
                "kernel": {"function": "rolling_mean", "window": 2},
            },
        )
        .compile_stream(runtime=runtime)
    )
    session = _native._StreamSession(plan._inner, CONFIG._native(), {})
    (input_id,) = session.input_ids
    (output_id,) = session.output_ids
    wrapped = cf.Batch.from_array(
        cfa.from_numpy(np.asarray([3.0], dtype=np.float64)), backend="native"
    )

    def unexpected_numpy_conversion(values: object) -> None:
        raise AssertionError(f"unexpected Python NumPy conversion: {values}")

    monkeypatch.setattr(cfa, "from_numpy", unexpected_numpy_conversion)
    for value, expected, wrap in [
        (1.0, 1.0, False),
        (3.0, 2.0, True),
        (5.0, 4.0, False),
    ]:
        values = np.asarray([value], dtype=np.float64)
        batch = wrapped if wrap else values
        emitted = session.push(input_id, batch)
        assert len(emitted[output_id]) == 1
        assert emitted[output_id][0].to_numpy().tolist() == [expected]
    reversed = np.asarray([3.0, 4.0])[::-1]
    emitted = session.push(input_id, reversed)
    assert emitted[output_id][0].to_numpy().tolist() == [4.5, 3.5]
    for invalid in (
        np.asarray([1.0], dtype=">f8"),
        np.asarray([1], dtype=np.int64),
        np.ones((1, 1, 1)),
        np.asarray([1.0]).view(type("ArraySubclass", (np.ndarray,), {})),
    ):
        with pytest.raises((cf.ConfigError, TypeError)):
            session.push(input_id, invalid)
    assert session.finish() == {}
    session.close()


def test_program_session_returns_every_declared_output() -> None:
    quotes = _quotes()
    program = Program(
        "outputs",
        engine="streaming",
        inputs=[quotes],
        outputs=[
            ("signals", _signals(quotes)),
            ("large", quotes.filter(quotes["x"] > 100.0)),
        ],
    )
    schemas = program.collect_schema()
    with program.session(config=CONFIG) as session:
        first = session.push({"quotes": _rows((0, "a", 0, 1.0))})
        second = session.push(
            {"quotes": _rows((1, "a", 1, 2.0))}, watermark={"quotes": _at(1)}
        )
    assert set(first) == set(second) == {"signals", "large"}
    for name, table in first.items():
        assert table.num_rows == 0
        assert table.schema.equals(schemas[name])
    assert second["signals"].column("avg").to_pylist() == [1.0, 1.5]
    assert second["large"].num_rows == 0
    assert second["large"].schema.equals(schemas["large"])


def test_multi_output_session_normalizes_native_batches_and_rejects_arrays() -> None:
    import numpy as np

    quotes = _quotes()
    program = Program(
        "batch_inputs",
        mode="stream",
        outputs={"signals": _signals(quotes), "raw": quotes},
    )
    table = _rows((0, "a", 0, 1.0))
    metadata = {b"origin": b"caller"}
    wrapped = cf.Batch.from_pyarrow(table.replace_schema_metadata(metadata))
    with program.session(
        config=CONFIG, watermarks=cf.SourceProvidedWatermarks()
    ) as session:
        with pytest.raises(
            TypeError, match="expected a mapping by declared input name"
        ):
            session.push(wrapped)
        with pytest.raises(
            TypeError,
            match=r"session\.inputs\.quotes: expected table input, got array Batch",
        ):
            session.push(
                {"quotes": cf.Batch.from_array(np.array([1.0]), backend="numpy")}
            )
        result = session.push(
            {"quotes": wrapped}, watermark={"quotes": cf.Watermark(_at(0))}
        )
    assert result["raw"].equals(table, check_metadata=True)
    assert result["signals"]["avg"].to_pylist() == [1.0]
    assert wrapped.to_pyarrow().schema.metadata == metadata


def test_program_session_rejects_invalid_watermarks_without_advancing() -> None:
    quotes = _quotes()
    program = Program(
        "watermark_errors", mode="stream", outputs={"signals": _signals(quotes)}
    )
    with program.session(
        config=CONFIG, watermarks=cf.SourceProvidedWatermarks()
    ) as session:
        assert (
            session.push({"quotes": _rows((0, "a", 0, 3.0))})["signals"].num_rows == 0
        )
        with pytest.raises(
            ValueError, match=r"session\.watermark\.quotes: expected one entry"
        ):
            session.advance({"other": _at(1)})
        with pytest.raises(
            TypeError,
            match=r"session\.watermark\.quotes: expected a timezone-aware datetime",
        ):
            session.advance({"quotes": "now"})
        with pytest.raises(
            ValueError,
            match=r"session\.watermark\.quotes: datetime must be timezone-aware",
        ):
            session.advance({"quotes": _at(1).replace(tzinfo=None)})
        emitted = session.advance({"quotes": cf.Watermark(_at(0))})
    assert emitted["signals"]["avg"].to_pylist() == [3.0]


def test_table_output_session_requires_a_result_binding() -> None:
    program = Program("named", mode="stream", outputs={"signals": _signals()})
    with program.session(config=CONFIG) as named:
        table_session = cf.StreamSession(
            named._native, named._input, named._outputs, named._empty, table_output=True
        )
        with pytest.raises(KeyError) as error:
            table_session.finish()
        assert error.value.args == ("result",)


def test_program_session_preserves_mapping_lookup_and_input_errors() -> None:
    class CustomMapping(dict):
        def get(self, key, default=None):
            raise AssertionError("a custom mapping must retain indexed lookup")

    source = table_input("quotes", schema=SCHEMA)
    program = Program("input_errors", mode="stream", outputs={"out": source})
    table = _rows((0, "a", 0, 1.0))
    with program.session(config=CONFIG) as session:
        with pytest.raises(ValueError, match="quotes: missing table input"):
            session.push({})
        with pytest.raises(ValueError, match="bad: unexpected input name"):
            session.push({"extra": table, "bad": table})
        with pytest.raises(TypeError, match="session.inputs.quotes: expected"):
            session.push({"quotes": None})
        assert session.push(CustomMapping(quotes=table))["out"].equals(table)


def test_single_program_input_looks_up_its_declared_name_once() -> None:
    comparisons = 0

    class SuppliedName(str):
        __hash__ = str.__hash__

        def __eq__(self, other: object) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__eq__(other)

    source = table_input("quotes", schema=SCHEMA)
    program = Program("one_input", mode="stream", outputs={"out": source})
    table = _rows((0, "a", 0, 1.0))
    supplied = {SuppliedName("quotes"): cf.Batch.from_pyarrow(table)}
    with program.session(config=CONFIG) as session:
        result = session.push(supplied)
    assert result["out"].equals(table)
    assert comparisons == 1


def test_single_program_output_uses_one_physical_name_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quotes = _quotes()
    program = Program("named", mode="stream", outputs={"signals": _signals(quotes)})
    hashes = 0

    class CountedName(str):
        def __hash__(self) -> int:
            nonlocal hashes
            hashes += 1
            return super().__hash__()

    with program.session(config=CONFIG) as session:
        ((logical, physical),) = session._outputs
        monkeypatch.setattr(session, "_outputs", ((logical, CountedName(physical)),))
        result = session.push({"quotes": _rows((0, "a", 0, 1.0))}, watermark=_at(0))
        assert list(result) == ["signals"]
        assert result["signals"].column("avg").to_pylist() == [1.0]
        assert hashes <= 1
        assert session.finish() is not result


@pytest.mark.parametrize("named", [False, True])
def test_single_session_output_keeps_emitted_empty_batch(named: bool) -> None:
    quotes = _quotes()
    expr = quotes.filter(quotes["x"] > 100.0)
    owner = (
        Program("empty", mode="stream", outputs={"filtered": expr}) if named else expr
    )
    data = _rows((0, "a", 0, 1.0))
    with owner.session(config=CONFIG) as session:
        waiting = session.advance(_at(-1))
        output = session.push({"quotes": data} if named else data)
        finished = session.finish()
    emitted = output["filtered"] if named else output
    absent = finished["filtered"] if named else finished
    assert emitted.num_rows == absent.num_rows == 0
    assert emitted.schema.equals(absent.schema, check_metadata=True)
    assert absent is (waiting["filtered"] if named else waiting)
    assert emitted is not absent


def test_default_ordered_watermark_keeps_latest_timestamp_open() -> None:
    with _signals().session(config=CONFIG) as session:
        assert session.push(_rows((0, "a", 0, 1.0))).num_rows == 0
        closed = session.push(_rows((1, "a", 1, 2.0)), watermark=_at(1))
        assert closed.column("avg").to_pylist() == [1.0, 1.5]
        with pytest.raises(cf.ConfigError, match="event_time"):
            session.push(_rows((1, "a", 2, 3.0)))
        assert session.push(_rows((2, "a", 2, 3.0))).num_rows == 0
        assert session.finish().column("avg").to_pylist() == [2.5]


def test_concurrent_push_raises_runtime_error_while_a_call_runs() -> None:
    entered = threading.Event()
    release = threading.Event()

    def slow(values: pa.Array) -> pa.Array:
        entered.set()
        release.wait(10)
        return values

    runtime = cf.Runtime()
    runtime.register_scalar_udf(
        provider="python",
        name="slow",
        version="1",
        input_types=("int64",),
        return_type="int64",
        volatility="immutable",
        function=slow,
    )
    plan = (
        cf.PipelineBuilder("slow")
        .expression("query", "result = slow(value)", udfs=(("python", "slow", "1"),))
        .compile_stream(runtime=runtime)
    )
    session = _native._StreamSession(plan._inner, CONFIG._native(), {})
    (input_id,) = session.input_ids
    (output_id,) = session.output_ids
    batch = pa.table({"value": pa.array([1, 2], type=pa.int64())})
    outcome: dict[str, object] = {}

    def first_push() -> None:
        outcome["first"] = session.push(input_id, batch)

    worker = threading.Thread(target=first_push)
    worker.start()
    try:
        assert entered.wait(10)
        with pytest.raises(RuntimeError, match="busy"):
            session.push(input_id, batch)
    finally:
        release.set()
        worker.join(10)
    first = outcome["first"]
    assert isinstance(first, dict)
    assert [record.num_rows for record in first[output_id]] == [2]
    assert session.push(input_id, batch)[output_id][0].num_rows == 2
    session.close()


def test_close_is_idempotent_and_context_manager_does_not_flush() -> None:
    session = _explicit_session()
    session.close()
    session.close()
    for call in (
        lambda: session.push(_rows((0, "a", 0, 1.0))),
        lambda: session.advance(_at(5)),
        session.finish,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            call()
    with _explicit_session() as session:
        assert session.push(_rows((0, "a", 0, 1.0))).num_rows == 0
    with pytest.raises(RuntimeError, match="closed"):
        session.finish()


def test_exact_session_input_uses_arrow_schema_comparison() -> None:
    from unittest.mock import MagicMock

    from calc_flow import session as session_module

    batch = pa.record_batch([[7]], names=["value"])
    schema = MagicMock(wraps=batch.schema)
    schema.metadata = None
    arrow_input = MagicMock(spec=pa.RecordBatch)
    arrow_input.schema = schema
    schema.__iter__.side_effect = AssertionError("exact schema iterated Python fields")
    result = session_module._session_batch(
        arrow_input, batch.schema, "session.inputs.events"
    )
    assert result is arrow_input
    schema.equals.assert_called_once_with(batch.schema, check_metadata=True)


@pytest.mark.parametrize(
    ("as_table", "schema_metadata"), [(False, None), (True, {b"origin": b"caller"})]
)
def test_session_normalizes_input_and_preserves_caller_metadata(
    as_table: bool, schema_metadata: dict[bytes, bytes] | None
) -> None:
    source = _rows((0, "a", 0, 1.0))
    fields = [field.with_metadata({b"unit": b"sample"}) for field in source.schema]
    schema = pa.schema(fields, metadata=schema_metadata)
    record = pa.RecordBatch.from_arrays(
        [col.combine_chunks() for col in source.columns], schema=schema
    )
    data = pa.Table.from_batches([record]) if as_table else record
    with _explicit_session() as session:
        output = session.push(data, watermark=_at(0))
    assert output.column("avg").to_pylist() == [1.0]
    assert data.schema.equals(schema, check_metadata=True)


def test_schema_mismatch_raises_value_error_and_session_stays_usable() -> None:
    wrong = pa.table({"x": pa.array([1.0], type=pa.float64())})
    with _explicit_session() as session:
        with pytest.raises(ValueError, match=r"session\.inputs\.quotes\.schema"):
            session.push(wrong)
        with pytest.raises(ValueError, match=r"session\.inputs\.quotes\.schema"):
            session.push(cf.Batch.from_pyarrow(wrong))
        prepared = cf.Batch.from_pyarrow(_rows((0, "a", 0, 1.0)))
        emitted = session.push(prepared, watermark=_at(0))
        assert emitted.column("avg").to_pylist() == [1.0]


def test_push_runs_inside_event_loop_but_construction_does_not() -> None:
    session = _explicit_session()

    async def run() -> pa.Table:
        with pytest.raises(RuntimeError, match="event loop"):
            _explicit_session()
        return session.push(_rows((0, "a", 0, 1.0)), watermark=_at(0))

    try:
        assert asyncio.run(run()).column("avg").to_pylist() == [1.0]
    finally:
        session.close()


def test_static_parameters_and_idle_timeouts_are_rejected() -> None:
    quotes = _quotes()
    reference = parameter(
        "reference",
        kind="table",
        schema=[Field("symbol", "string", nullable=False)],
    )
    program = Program(
        "static",
        engine="streaming",
        inputs=[quotes, reference],
        outputs=[("signals", _signals(quotes))],
    )
    with pytest.raises(ValueError, match=r"session\.inputs\.reference: static"):
        program.session(config=CONFIG)
    for policy in (
        cf.BoundedOutOfOrderness(
            "ts",
            timedelta(seconds=1),
            timedelta(seconds=1),
            idle_timeout=timedelta(seconds=5),
        ),
        cf.DisabledWatermarks(idle_timeout=timedelta(seconds=5)),
    ):
        with pytest.raises(ValueError, match="idle_timeout"):
            _signals().session(config=CONFIG, watermarks=policy)


def test_operator_failure_raises_execution_error_then_fails_session() -> None:
    with _explicit_session() as session:
        session.push(_rows((0, "a", 0, 1.0)), watermark=_at(0))
        assert any(
            isinstance(obj, pa.Schema) for obj in gc.get_referents(session._native)
        )
        with pytest.raises(cf.ExecutionError, match="late"):
            session.push(_rows((0, "a", 1, 2.0)))
        assert not any(
            isinstance(obj, pa.Schema) for obj in gc.get_referents(session._native)
        )
        for call in (
            lambda: session.push(_rows((1, "a", 2, 3.0))),
            lambda: session.advance(_at(5)),
            session.finish,
        ):
            # The binding's failed state names the original failure.
            with pytest.raises(RuntimeError, match=r"failed earlier \(.*late"):
                call()


def test_session_returns_arrow_output_without_generic_record_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    data = cf.Batch.from_pyarrow(_rows((0, "a", 0, 1.0)))
    factory = Mock(wraps=pa.record_batch)
    with _explicit_session() as session:
        monkeypatch.setattr(pa, "record_batch", factory)
        emitted = session.push(data, watermark=_at(0))
        assert emitted["avg"].to_pylist() == [1.0]
        assert session.finish().num_rows == 0
    assert emitted["avg"].to_pylist() == [1.0]
    factory.assert_not_called()


def test_empty_program_results_copy_declared_tables_without_physical_lookups() -> None:
    class EmptyEmissions(dict):
        def get(self, *args):
            raise AssertionError("looked up an output in an empty native emission")

    quotes = _quotes()
    outputs = [("later", _signals(quotes)), ("first", quotes)]
    program = Program("empty", mode="stream", inputs=[quotes], outputs=outputs)
    schemas = program.collect_schema()
    with program.session(
        config=CONFIG, watermarks={"quotes": cf.SourceProvidedWatermarks()}
    ) as session:
        first = session.advance({"quotes": _at(0)})
        second = session._result(EmptyEmissions())
        assert list(first) == [name for name, _ in session._outputs]
        assert first is not second
        for name, table in second.items():
            assert table is first[name]
            assert table.num_rows == 0
            assert table.schema.equals(schemas[name], check_metadata=True)
        first.clear()
        assert list(second) == [name for name, _ in session._outputs]

        reordered = dict(reversed(session._empty.items()))
        reordered["extra"] = second["first"]
        manual = cf.StreamSession(
            session._native,
            session._input,
            session._outputs,
            reordered,
            table_output=False,
        )
        assert list(manual._result({})) == list(second)


def test_single_output_session_direct_table_path_handles_fallback_and_errors() -> None:
    import numpy as np

    schema = pa.schema(
        [
            pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("symbol", pa.string(), nullable=False),
            pa.field("sequence", pa.uint64(), nullable=False),
            pa.field("price", pa.float64(), nullable=False),
        ]
    )
    source = cf.table_input(
        "quotes",
        schema=schema,
        entity_by=("symbol",),
        event_time="ts",
        sequence_by=("sequence",),
    )
    out_expr = source.select(
        "ts",
        "symbol",
        "price",
        avg=cf.ts.mean(source["price"], window=cf.rows(2)),
    )
    program = Program("single", mode="stream", outputs={"signal": out_expr})

    def make_table(
        ts: int, seq: int, price: float, *, extra_meta: bool = False
    ) -> pa.Table:
        s = schema.with_metadata({b"origin": b"caller"}) if extra_meta else schema
        return pa.table(
            {
                "ts": pa.array([_at(ts)], type=pa.timestamp("us", tz="UTC")),
                "symbol": pa.array(["S0"], type=pa.string()),
                "sequence": pa.array([seq], type=pa.uint64()),
                "price": pa.array([price], type=pa.float64()),
            },
            schema=s,
        )

    with program.session(
        config=CONFIG, watermarks={"quotes": cf.SourceProvidedWatermarks()}
    ) as session:
        assert session._use_single_table
        # Array Batch rejected with exact TypeError message.
        arr_batch = cf.Batch.from_array(np.array([1.0]), backend="numpy")
        with pytest.raises(
            TypeError,
            match=r"session\.inputs\.quotes: expected table input, got array Batch",
        ):
            session.push({"quotes": arr_batch})
        # Push without a watermark buffers the row and returns an empty table.
        first = session.push({"quotes": cf.Batch.from_pyarrow(make_table(10, 0, 2.0))})
        assert first["signal"].num_rows == 0
        # Advance closes row via _advance_table.
        closed = session.advance({"quotes": _at(10)})
        assert closed["signal"]["avg"].to_pylist() == [2.0]
        assert closed["signal"].schema.equals(
            first["signal"].schema, check_metadata=True
        )
        # Push Batch with caller schema metadata exercises normalization fallback.
        second = session.push(
            {"quotes": cf.Batch.from_pyarrow(make_table(11, 1, 4.0, extra_meta=True))},
            watermark=cf.Watermark(_at(11)),
        )
        assert second["signal"]["avg"].to_pylist() == [3.0]
        # Push mismatched schema Batch raises ValueError without failing session.
        wrong = cf.Batch.from_pyarrow(pa.table({"other": [1]}))
        with pytest.raises(ValueError, match=r"session\.inputs\.quotes\.schema"):
            session.push({"quotes": wrong})
        # Session stays usable after rejected input and finishes via _finish_table.
        third = session.push(
            {"quotes": make_table(12, 2, 6.0)},
            watermark=cf.Watermark(_at(12)),
        )
        assert third["signal"]["avg"].to_pylist() == [5.0]
        ended = session.finish()
        assert ended["signal"].num_rows == 0


def test_datetime_micros_handles_utc_offsets_and_pre_epoch() -> None:
    from datetime import datetime, timedelta, timezone

    from calc_flow.runtime import _datetime_micros

    assert _datetime_micros(datetime(1970, 1, 1, tzinfo=timezone.utc)) == 0
    assert (
        _datetime_micros(
            datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
        )
        == -1
    )
    utc_dt = datetime(2026, 12, 7, 1, 2, 3, 456789, tzinfo=timezone.utc)
    plus8 = utc_dt.astimezone(timezone(timedelta(hours=8)))
    minus530 = utc_dt.astimezone(timezone(timedelta(hours=-5, minutes=-30)))
    expected = _datetime_micros(utc_dt)
    assert _datetime_micros(plus8) == expected
    assert _datetime_micros(minus530) == expected


def test_schema_cache_export_does_not_deadlock_on_gc_reentrancy() -> None:
    ext_name = "calc_flow.test.gc_reentrant_session_schema"
    gc_triggers = 0

    class GcReentrantInt64(pa.ExtensionType):
        def __init__(self) -> None:
            super().__init__(pa.int64(), ext_name)

        def __arrow_ext_serialize__(self) -> bytes:
            return b"v1"

        @classmethod
        def __arrow_ext_deserialize__(
            cls, storage_type: pa.DataType, serialized: bytes
        ) -> GcReentrantInt64:
            nonlocal gc_triggers
            gc_triggers += 1
            gc.collect()
            return cls()

    pa.register_extension_type(GcReentrantInt64())
    try:
        ext_type = GcReentrantInt64()
        arr = pa.ExtensionArray.from_storage(
            ext_type, pa.array([1, 2], type=pa.int64())
        )
        batch = cf.Batch.from_pyarrow(pa.table({"x": arr}))
        plan = (
            cf.PipelineBuilder("gc_reentrant")
            .expression("keep", "", select=("x",))
            .compile_stream()
        )
        session = _native._StreamSession(plan._inner, CONFIG._native(), {})
        (input_id,) = session.input_ids
        (output_id,) = session.output_ids
        try:
            first = session._push_table(input_id, batch, output_id)
            assert first is not None
            assert first.num_rows == 2
            assert first.schema.field("x").type == ext_type
            assert gc_triggers >= 1
            pa.unregister_extension_type(ext_name)
            try:
                plain = session._push_table(input_id, batch, output_id)
                assert plain is not None
                assert plain.equals(batch.to_pyarrow(), check_metadata=True)
                assert plain.schema.field("x").type == pa.int64()
            finally:
                pa.register_extension_type(ext_type)

            second = session._push_table(input_id, batch, output_id)
            assert second is not None
            assert second.num_rows == 2
            assert second.schema.field("x").type == ext_type
            assert session._finish_table(output_id) is None
        finally:
            session.close()
    finally:
        pa.unregister_extension_type(ext_name)


def _cross_features():
    quotes = _quotes()
    group = cf.exact_time(quotes["ts"])
    x = quotes["x"]
    return quotes.select(
        "seq",
        mean=cf.cs.mean(x, group=group),
        demean=cf.cs.demean(x, group=group),
        zscore=cf.cs.zscore(x, group=group),
        filled=cf.cs.mean_fill(x, group=group),
        rank=cf.cs.rank(x, group=group),
        percentile=cf.cs.percentile(x, group=group),
        top=cf.cs.top(x, group=group, count=1),
        bottom=cf.cs.bottom(x, group=group, count=1),
        upper=cf.cs.top_quantile(x, group=group, fraction=0.5),
        lower=cf.cs.bottom_quantile(x, group=group, fraction=0.5),
        winsorized=cf.cs.winsorize(x, group=group, lower=0.1, upper=0.9),
        residual=cf.cs.residual(x, quotes["seq"], group=group),
    )


@pytest.mark.parametrize("lifecycle", ["batch", "session"])
def test_cross_section_mean_and_winsorize_finite_extremes(lifecycle):
    quotes = _quotes()
    group = cf.exact_time(quotes["ts"])
    x = quotes["x"]
    expr = quotes.select(
        "seq",
        winsorized=cf.cs.winsorize(x, group=group, lower=0.25, upper=0.75),
        mean=cf.cs.mean(x, group=group),
    )
    data = _rows((0, "a", 1, -1e308), (0, "b", 2, 1e308))
    if lifecycle == "batch":
        result = expr.collect({"quotes": data})
    else:
        with expr.session() as session:
            result = pa.concat_tables([session.push(data), session.finish()])
    assert result["mean"].to_pylist() == [0.0, 0.0]
    assert result["winsorized"].to_pylist() == [-5e307, 5e307]


def test_cross_section_session_restores_shared_group_before_watermark(tmp_path):
    expr = _cross_features()
    data = _rows((0, "b", 2, 3.0), (0, "a", 1, 1.0), (1, "a", 3, 6.0))
    expected = expr.collect({"quotes": data})
    path = tmp_path / "cs"
    policy = cf.SourceProvidedWatermarks()
    with expr.session(
        watermarks=policy, checkpoints=cf.ManagedCheckpointRuntime(path)
    ) as session:
        assert session.push(data.slice(0, 1)).num_rows == 0
        assert session.checkpoint() == 1
    with expr.session(
        watermarks=policy, checkpoints=cf.ManagedCheckpointRuntime(path), restore=True
    ) as session:
        assert session.push(data.slice(1)).num_rows == 0
        first = session.advance(_at(0))
        assert first["seq"].to_pylist() == [1, 2]
        assert first["demean"].to_pylist() == [-1.0, 1.0]
        assert session.checkpoint() == 2
        assert pa.concat_tables([first, session.finish()]).equals(expected)


def test_cross_section_session_preserves_open_tick_with_generated_watermarks():
    expr = _cross_features()
    data = _rows((0, "a", 1, 1.0), (0, "b", 2, 3.0), (1, "a", 3, 6.0))
    with expr.session() as session:
        assert session.push(data.slice(0, 1)).num_rows == 0
        first = session.push(data.slice(1))
        assert first["mean"].to_pylist() == [2.0, 2.0]
        assert session.finish()["seq"].to_pylist() == [3]


def test_single_worker_runtime_does_not_change_process_defaults(monkeypatch):
    monkeypatch.setenv("TOKIO_WORKER_THREADS", "2")
    import os

    runtime = cf.Runtime.single_worker()
    assert runtime.worker_threads == 1
    assert cf.Runtime().worker_threads == 2
    assert os.environ["TOKIO_WORKER_THREADS"] == "2"


def test_complete_ticks_pack_arrow_chunks_and_emit_exact_watermarks():
    expr = _cross_features()
    data = _rows(
        (0, "b", 2, 3.0),
        (0, "a", 1, 1.0),
        (1, "a", 3, 6.0),
        (2, "a", 4, 7.0),
        (2, "b", 5, 9.0),
    )
    chunked = pa.concat_tables([data.slice(i, 1) for i in range(data.num_rows)])
    source = cf.SourceBinding.from_complete_ticks(
        chunked, event_time="ts", budget=cf.EdgeBudget(max_rows=4, max_bytes=4096)
    )
    runtime = cf.Runtime.single_worker()

    async def read():
        async with expr.stream({"quotes": source}, runtime=runtime) as stream:
            return [part async for part in stream]

    for _ in range(2):
        parts = asyncio.run(read())
        assert [part.num_rows for part in parts] == [3, 2]
        assert pa.concat_tables(parts).equals(expr.collect({"quotes": data}))
    assert chunked["ts"].num_chunks == 5


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_rows((1, "a", 1, 1.0), (0, "b", 2, 3.0)), "nondecreasing"),
        (_rows((1, "a", 1, 1.0), (1, "b", 2, 3.0)), "budget"),
    ],
)
def test_complete_ticks_reject_invalid_order_or_oversized_group(data, message):
    with pytest.raises(ValueError, match=message):
        cf.SourceBinding.from_complete_ticks(
            data, event_time="ts", budget=cf.EdgeBudget(max_rows=1, max_bytes=4096)
        )


def test_cross_section_session_routes_late_rows_after_watermark():
    q = _quotes()
    pair = cf.with_late_output(
        q.with_columns(avg=cf.cs.mean(q["x"], group=cf.exact_time(q["ts"])))
    )
    program = cf.Program(
        "cs_late", mode="stream", outputs={"normal": pair.output, "late": pair.late}
    )
    with program.session(watermarks=cf.SourceProvidedWatermarks()) as session:
        session.advance(_at(0))
        output = session.push(
            {"quotes": _rows((0, "a", 1, 1.0), (1, "a", 2, 3.0))},
            watermark=_at(1),
        )
        assert output["normal"]["avg"].to_pylist() == [3.0]
        assert output["late"]["seq"].to_pylist() == [1]
        assert output["late"]["_cf_late_row_index"].to_pylist() == [0]
