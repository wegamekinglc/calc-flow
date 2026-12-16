from __future__ import annotations

import math

import pyarrow as pa
import pytest

import calc_flow as cf


def test_compute_quickstart():
    data = pa.table({"a": [1, 3], "b": [2, 4]})
    result = cf.compute(data, lambda t: t.select(total=t["a"] + t["b"]))
    assert result.to_pydict() == {"total": [3, 7]}


@pytest.mark.parametrize(("value", "expected"), [(-2, 2), (-2.5, 2.5), (-0.0, 0.0)])
def test_compute_negates_negative_literals(value, expected):
    data = pa.table({"v": [1, 2]})
    result = cf.compute(data, lambda t: t.select(y=-cf.lit(value)))
    schema = pa.schema([pa.field("y", pa.scalar(expected).type, nullable=False)])
    assert result.equals(pa.table({"y": [expected, expected]}, schema=schema))
    if expected == 0.0:
        assert all(math.copysign(1.0, y) == 1.0 for y in result["y"].to_pylist())


@pytest.mark.parametrize("entry", [cf.compute, cf.compute_async])
@pytest.mark.parametrize(
    "ordering",
    [{"entity_by": ("symbol",)}, {"event_time": "ts"}, {"sequence_by": ("ts",)}],
)
def test_compute_rejects_declaration_ordering_before_building(entry, ordering):
    data, _ = _rolling_program()

    def build(t):
        pytest.fail("unexpected ordering keyword reached the expression builder")

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        entry(data, build, **ordering)


def test_collection_binds_logical_names_across_distinct_inputs_and_shared_outputs():
    left_data = pa.table({"x": [2, 3]})
    right_data = pa.table({"x": [20, 30]})
    left = cf.table_input("left_input", schema=left_data.schema)
    right = cf.table_input("right", schema=right_data.schema)
    shared = (left["x"] + 1) * (left["x"] + 1)
    program = cf.Program(
        "p",
        engine="sql",
        outputs={
            "right-output": right.select("x"),
            "first": left.select(v=shared + 1),
            "second": left.select(v=shared + 2),
        },
    )
    result = program.collect({"right": right_data, "left_input": left_data})
    assert list(result) == ["right-output", "first", "second"]
    assert {name: table.to_pydict() for name, table in result.items()} == {
        "right-output": {"x": [20, 30]},
        "first": {"v": [10, 17]},
        "second": {"v": [11, 18]},
    }
    assert left.select("x").collect(left_data).equals(left_data)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        pytest.param(lambda x: 10 - x, [9, 3], id="arithmetic"),
        pytest.param(lambda x: cf.lit(5) < x, [False, True], id="comparison"),
        pytest.param(lambda x: cf.lit(True) & (x > 5), [False, True], id="boolean"),
    ],
)
def test_literal_left_expression_preserves_column_lineage(expression, expected):
    data = {"a": pa.table({"x": [1, 7]}), "b": pa.table({"x": [7, 1]})}
    a = cf.table_input("a", schema=data["a"].schema)
    b = cf.table_input("b", schema=data["b"].schema)
    local = a.select(y=expression(a["x"]))
    assert local.collect(data["a"]).to_pydict() == {"y": expected}

    # Consume both inputs so an unused-input error cannot mask a wrong binding.
    program = cf.Program(
        "p",
        mode="batch",
        outputs={"out": a.select(y=expression(b["x"])), "ref": b.select("x")},
    )
    for mode in ("batch", "stream"):
        issues = program.analyze(mode=mode).issues
        assert [(issue.path, issue.code) for issue in issues] == [
            ("outputs.out.project.value.y.lineage", "schema_mismatch")
        ]
    with pytest.raises(cf.CompileError, match="schema_mismatch"):
        program.collect(data)
    with pytest.raises(cf.CompileError, match="schema_mismatch"):
        program.for_mode("stream").compile_stream()


def test_async_collection_snapshots_mapping_and_forwards_options(monkeypatch):
    import asyncio
    from datetime import datetime, timedelta, timezone

    data = pa.table({"x": [3]})
    t = cf.table_input("quotes", schema=data.schema)
    p = cf.Program("p", engine="sql", outputs={"answer": t.select(v=t["x"] + 1)})
    inputs = {"quotes": data}
    options = cf.ExecutionOptions(
        settings={"label": "public"},
        deadline=datetime.now(timezone.utc) + timedelta(minutes=1),
    )
    seen = []
    execute = cf.BatchExecutionPlan.execute_async

    def record(self, inputs, *, options=None):
        seen.append(options)
        return execute(self, inputs, options=options)

    monkeypatch.setattr(cf.BatchExecutionPlan, "execute_async", record)
    pending = p.collect_async(inputs, options=options)
    inputs.clear()

    async def run():
        assert (await pending)["answer"].to_pydict() == {"v": [4]}
        assert (
            await cf.compute_async(data, lambda q: q.select(v=q["x"] + 1))
        ).to_pydict() == {"v": [4]}
        assert (await t.select("x").collect_async(data)).equals(data)

    asyncio.run(run())
    assert seen[0] is options


def test_async_compute_compiles_off_the_event_loop(monkeypatch):
    import asyncio
    import threading

    data = pa.table({"x": [1]})
    runtime = cf.Runtime()
    seen = []
    compile_project = cf.Runtime.compile_batch_project

    def record(self, document):
        seen.append(threading.get_ident())
        return compile_project(self, document)

    monkeypatch.setattr(cf.Runtime, "compile_batch_project", record)

    async def run():
        event_loop_thread = threading.get_ident()
        result = await cf.compute_async(data, lambda t: t.select("x"), runtime=runtime)
        assert result.equals(data)
        assert len(seen) == 1
        assert seen[0] != event_loop_thread

    asyncio.run(run())


@pytest.mark.parametrize("fail_compile", [False, True])
def test_async_compute_cancellation_waits_for_compile_worker(monkeypatch, fail_compile):
    import asyncio
    import threading

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    compile_project = cf.Runtime.compile_batch_project

    def blocked(self, document):
        started.set()
        try:
            assert release.wait(5)
            if fail_compile:
                raise ValueError("compile failed after cancellation")
            return compile_project(self, document)
        finally:
            finished.set()

    monkeypatch.setattr(cf.Runtime, "compile_batch_project", blocked)

    async def run():
        task = asyncio.create_task(cf.compute_async(pa.table({"x": [1]}), lambda t: t))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert finished.is_set()

    asyncio.run(run())


def test_compute_rejects_invalid_builders_and_preserves_original_exception():
    import pytest

    data = pa.table({"x": [1]})
    with pytest.raises(TypeError, match=r"compute.build.*expected TableExpr.*int"):
        cf.compute(data, lambda t: 1)

    async def async_build(t):
        return t

    with pytest.raises(TypeError, match=r"compute.build.*TableExpr"):
        cf.compute(data, async_build)
    error = LookupError("builder failed")

    def broken(t):
        raise error

    with pytest.raises(LookupError) as caught:
        cf.compute(data, broken)
    assert caught.value is error


def test_blocking_convenience_rejects_loop_before_builder():
    import asyncio

    import pytest

    calls = []
    data = pa.table({"x": [1]})

    async def run():
        with pytest.raises(RuntimeError, match=r"compute_async"):
            cf.compute(data, lambda t: calls.append(t))
        t = cf.table_input("q", schema=data.schema)
        with pytest.raises(RuntimeError, match=r"collect_async"):
            t.collect(data)
        with pytest.raises(RuntimeError, match=r"collect_async"):
            cf.Program("p", engine="sql", outputs={"o": t}).collect({"q": data})
        assert calls == []

    asyncio.run(run())


def test_orders_literals_and_input_immutability():
    data = pa.table(
        {"order_id": ["A", "B", "C"], "quantity": [3, 1, 4], "unit_price": [10, 12, 10]}
    )
    before = data.to_pydict()
    calls = []

    def build(t):
        calls.append(t)
        gross = t["quantity"] * t["unit_price"]
        enriched = t.with_columns(gross=gross, fee=cf.row.cast(gross, "float64") / 10.0)
        return enriched.filter(
            (enriched["gross"] >= 20) & ~(enriched["quantity"] == 1)
        ).select("order_id", "gross", label=cf.lit("x'; DROP TABLE t; --"))

    result = cf.compute(data, build)
    assert result.to_pydict() == {
        "order_id": ["A", "C"],
        "gross": [30, 40],
        "label": ["x'; DROP TABLE t; --"] * 2,
    }
    assert len(calls) == 1 and isinstance(calls[0], cf.TableExpr)
    assert data.to_pydict() == before
    assert cf.compute(data.to_batches()[0], lambda t: t.select("quantity"))[
        "quantity"
    ].to_pylist() == [3, 1, 4]


def test_collect_checks_names_kinds_lineage_and_ordering():
    import numpy as np
    import pytest

    data = pa.table({"x": [1]})
    t = cf.table_input("q", schema=data.schema)
    p = cf.Program("p", engine="sql", outputs={"o": t})
    with pytest.raises(ValueError, match=r"inputs.q.*missing table input"):
        p.collect({})
    with pytest.raises(ValueError, match=r"inputs.typo.*unexpected input"):
        p.collect({"q": data, "typo": data})
    with pytest.raises(TypeError, match=r"inputs.q.*table input"):
        p.collect({"q": cf.Batch.from_array(np.array([1]), backend="numpy")})
    with pytest.raises(TypeError, match="Arrow Table"):
        cf.compute({"x": [1]}, lambda q: q)
    with pytest.raises(cf.CompileError, match="duplicate|collision"):
        t.with_columns(x=t["x"] + 1).collect(data)
    other = cf.table_input("other", schema=data.schema)
    with pytest.raises(cf.CompileError, match="lineage|schema_mismatch"):
        t.select(v=t["x"] + other["x"]).collect({"q": data, "other": data})
    with pytest.raises(cf.CompileError, match="ordering|sequence|event_time"):
        t.select(v=cf.ts.lag(t["x"])).collect(data)
    with pytest.raises(TypeError, match="&|identical"):
        bool(t["x"] > 0)


def _rolling_program():
    data = pa.table(
        {
            "symbol": ["a", "a", "a"],
            "ts": pa.array([1, 2, 3], type=pa.timestamp("us", tz="UTC")),
            "price": [2.0, 4.0, 8.0],
        },
        schema=pa.schema(
            [
                pa.field("symbol", pa.string(), nullable=False),
                pa.field("ts", pa.timestamp("us", tz="UTC"), nullable=False),
                pa.field("price", pa.float64()),
            ]
        ),
    )
    t = cf.table_input(
        "quotes",
        schema=data.schema,
        entity_by=("symbol",),
        event_time="ts",
        sequence_by=("ts",),
    )
    output = t.select("price", previous=cf.ts.lag(t["price"]))
    return data, cf.Program("rolling", engine="sql", outputs={"signals": output})


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("temporal", [False, True], ids=["compute", "ordered-collect"])
def test_convenience_forwards_runtime_and_options(asynchronous, temporal, monkeypatch):
    import asyncio
    from datetime import datetime, timedelta, timezone

    data, program = _rolling_program()
    expression = program.outputs[0][1]
    runtime = cf.Runtime()
    options = cf.ExecutionOptions(
        deadline=datetime.now(timezone.utc) + timedelta(minutes=1)
    )
    runtimes = []
    executions = []
    compile_project = cf.Runtime.compile_batch_project
    execute_name = "execute_async" if asynchronous else "execute"
    execute = getattr(cf.BatchExecutionPlan, execute_name)

    def record_compile(self, document):
        runtimes.append(self)
        return compile_project(self, document)

    def record_execute(self, inputs, *, options=None):
        executions.append(options)
        return execute(self, inputs, options=options)

    monkeypatch.setattr(cf.Runtime, "compile_batch_project", record_compile)
    monkeypatch.setattr(cf.BatchExecutionPlan, execute_name, record_execute)

    def collect():
        if temporal:
            entry = expression.collect_async if asynchronous else expression.collect
            return entry(data, runtime=runtime, options=options)
        entry = cf.compute_async if asynchronous else cf.compute
        return entry(
            data, lambda t: t.select("price"), runtime=runtime, options=options
        )

    async def run():
        return await collect()

    result = asyncio.run(run()) if asynchronous else collect()
    assert result["price"].to_pylist() == [2.0, 4.0, 8.0]
    if temporal:
        assert result["previous"].to_pylist() == [None, 2.0, 4.0]
    assert len(runtimes) == 1 and runtimes[0] is runtime
    assert len(executions) == 1 and executions[0] is options


def test_collect_owns_fresh_state_and_does_not_reset_cached_plan():
    import asyncio

    data, program = _rolling_program()
    runtime = cf.Runtime()
    cached = program.compile_batch(runtime)
    cached.execute({"input": cf.Batch.from_pyarrow(data)})
    snapshot = cached.snapshot()
    for _ in range(2):
        assert program.collect({"quotes": data}, runtime=runtime)["signals"][
            "previous"
        ].to_pylist() == [None, 2.0, 4.0]
    assert cached.snapshot() == snapshot
    assert program.compile_batch(runtime) is cached

    async def run():
        first, second = await asyncio.gather(
            program.collect_async({"quotes": data}, runtime=runtime),
            program.collect_async({"quotes": data}, runtime=runtime),
        )
        assert first["signals"].equals(second["signals"])
        assert first["signals"]["previous"].to_pylist() == [None, 2.0, 4.0]

    asyncio.run(run())
    assert cached.snapshot() == snapshot


def test_matrix_collect_discovers_and_binds_static_parameter():
    import numpy as np
    import pytest

    data = pa.table({"x": [1.0, 2.0], "y": [10.0, 20.0]})
    t = cf.table_input("quotes", schema=data.schema)
    weights = cf.parameter(
        "weights", kind="array", backend="numpy", dtype="float64", shape=(2, 1)
    )
    matrix = cf.linalg.from_columns(t, columns=("y", "x"), backend="numpy")
    output = cf.table.attach_columns(
        t, cf.linalg.matmul(matrix * 2.0 + 1.0, weights), names=("score",)
    )
    program = cf.Program("matrix", engine="sql", outputs={"scores": output})
    runtime = cf.Runtime()
    cf.register_numpy(runtime)
    array = np.array([[1.0], [10.0]])
    inputs = {"quotes": data, "weights": cf.Batch.from_array(array, backend="numpy")}
    result = program.collect(inputs, runtime=runtime)
    assert result["scores"]["score"].to_pylist() == [51.0, 91.0]
    assert array.tolist() == [[1.0], [10.0]]
    with pytest.raises(TypeError, match=r"inputs.weights.*array Batch"):
        program.collect({"quotes": data, "weights": data}, runtime=runtime)
    with pytest.raises(ValueError, match="mapping"):
        output.collect(data, runtime=runtime)


def test_unsupported_schema_names_preserve_native_validation():
    import pytest

    data = pa.table({'order "id"': [1]})
    with pytest.raises(cf.ConfigError, match="portable SQL identifier"):
        cf.compute(data, lambda t: t.select('order "id"'))


def test_async_cancellation_before_start_does_not_leak_coroutines():
    import asyncio
    import gc
    import warnings
    from contextlib import suppress

    data = pa.table({"x": [1]})
    t = cf.table_input("q", schema=data.schema)

    async def run():
        for pending in (cf.compute_async(data, lambda t: t), t.collect_async(data)):
            task = asyncio.create_task(pending)
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        asyncio.run(run())
        gc.collect()
    assert not [str(w.message) for w in caught if "was never awaited" in str(w.message)]


def test_async_cancellation_drains_native_bridge(monkeypatch):
    import asyncio

    import pytest

    async def run():
        started = asyncio.Event()
        cancelled = asyncio.Event()
        cleaned = asyncio.Event()

        class Cancellation:
            def cancel(self):
                cancelled.set()

        class NativePlan:
            def _execute_async_cancellable(self, inputs, *, options):
                async def work():
                    started.set()
                    await cancelled.wait()
                    cleaned.set()
                    raise cf.CancelledError("cancelled")

                return asyncio.create_task(work()), Cancellation()

        monkeypatch.setattr(
            cf.Runtime,
            "compile_batch_project",
            lambda self, document: cf.BatchExecutionPlan(NativePlan()),
        )
        task = asyncio.create_task(cf.compute_async(pa.table({"x": [1]}), lambda t: t))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cleaned.is_set()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_compute_preserves_batch_identity_metadata_and_sync_options(monkeypatch):
    from datetime import datetime, timedelta, timezone

    batch = cf.Batch.from_pyarrow(
        pa.table({"x": [1.0]}), metadata={"source": "quotes", "sequence": 7}
    )
    options = cf.ExecutionOptions(
        deadline=datetime.now(timezone.utc) + timedelta(minutes=1)
    )
    captured = []
    execute = cf.BatchExecutionPlan.execute

    def record(self, inputs, *, options=None):
        captured.append((inputs["input"], options))
        return execute(self, inputs, options=options)

    monkeypatch.setattr(cf.BatchExecutionPlan, "execute", record)
    result = cf.compute(
        batch,
        lambda t: t.select(v=10.0 - t["x"], ratio=2.0 / t["x"], neg=-t["x"]),
        options=options,
    )
    assert result.to_pydict() == {"v": [9.0], "ratio": [2.0], "neg": [-1.0]}
    assert captured[0][0] is batch
    assert captured[0][1] is options
    assert batch.metadata["sequence"] == 7


def test_compute_strips_arrow_metadata_while_preserving_batch_metadata(monkeypatch):
    table = pa.table({"x": [1.0]}).replace_schema_metadata({"owner": "upstream"})
    batch = cf.Batch.from_pyarrow(table, metadata={"tag": "v"})
    captured = []
    execute = cf.BatchExecutionPlan.execute

    def record(self, inputs, *, options=None):
        captured.append(inputs["input"])
        return execute(self, inputs, options=options)

    monkeypatch.setattr(cf.BatchExecutionPlan, "execute", record)
    result = cf.compute(batch, lambda t: t.select(y=t["x"] + 1.0))
    assert result.to_pydict() == {"y": [2.0]}
    assert captured[0] is not batch
    assert captured[0].metadata == {"tag": "v"}
    assert captured[0].to_pyarrow().schema.metadata is None


def test_compute_expired_deadline_uses_native_cancellation():
    from datetime import datetime, timedelta, timezone

    import pytest

    options = cf.ExecutionOptions(
        deadline=datetime.now(timezone.utc) - timedelta(seconds=1)
    )
    with pytest.raises(cf.CancelledError):
        cf.compute(pa.table({"x": [1]}), lambda t: t, options=options)


def test_collect_rejects_unconsumed_explicit_input():
    import pytest

    data = pa.table({"x": [1]})
    t = cf.table_input("q", schema=data.schema)
    unused = cf.table_input("unused", schema=data.schema)
    program = cf.Program("p", engine="sql", inputs=(t, unused), outputs={"answer": t})
    with pytest.raises(cf.CompileError, match=r"inputs.unused.*unconsumed"):
        program.collect({"q": data, "unused": data})


def test_sync_collect_rejects_non_execution_options():
    data = pa.table({"x": [1]})
    t = cf.table_input("q", schema=data.schema)
    program = cf.Program("p", engine="sql", inputs=(t,), outputs={"answer": t})
    with pytest.raises(TypeError, match="options must be a calc_flow.ExecutionOptions"):
        program.collect({"q": data}, options=object())
    with pytest.raises(TypeError, match="options must be a calc_flow.ExecutionOptions"):
        cf.compute(data, lambda table: table, options=object())


def test_multi_output_conversion_reads_native_outputs_once() -> None:
    from calc_flow.compute import _tables

    batches = {
        f"port_{index}": cf.Batch.from_pyarrow(pa.table({"x": [index]}))
        for index in range(3)
    }

    class CountingResult:
        reads = 0

        @property
        def outputs(self) -> dict[str, cf.Batch]:
            CountingResult.reads += 1
            return dict(batches)

    tables = _tables(CountingResult(), {f"out_{i}": f"port_{i}" for i in range(3)})

    assert CountingResult.reads == 1
    assert [table.column("x").to_pylist() for table in tables.values()] == [
        [0],
        [1],
        [2],
    ]


def test_default_convenience_calls_share_the_process_runtime(monkeypatch) -> None:
    import calc_flow.symbolic.lower.program as lowering
    from calc_flow.symbolic import program as program_module

    monkeypatch.setattr(program_module, "_DEFAULT_RUNTIME", None)
    calls = 0
    original = lowering.lower_program_document

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(lowering, "lower_program_document", counting)
    table = pa.table({"a": [1, 2], "b": [3, 4]})
    first = cf.compute(table, lambda t: t.select(total=t["a"] + t["b"]))
    second = cf.compute(table.slice(1), lambda t: t.select(total=t["a"] + t["b"]))
    assert calls == 1
    assert first.column("total").to_pylist() == [4, 6]
    assert second.column("total").to_pylist() == [6]
    assert program_module._selected_runtime(None) is program_module._DEFAULT_RUNTIME
    explicit = cf.Runtime()
    assert program_module._selected_runtime(explicit) is explicit


def test_repeated_collect_reuses_the_lowered_document(monkeypatch) -> None:
    import calc_flow.symbolic.lower.program as lowering

    calls = 0
    original = lowering.lower_program_document

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(lowering, "lower_program_document", counting)
    runtime = cf.Runtime()
    table = pa.table({"a": [1, 2], "b": [3, 4]})

    first = cf.compute(
        table, lambda t: t.select(total=t["a"] + t["b"]), runtime=runtime
    )
    second = cf.compute(
        table.slice(1), lambda t: t.select(total=t["a"] + t["b"]), runtime=runtime
    )

    assert calls == 1
    assert first.column("total").to_pylist() == [4, 6]
    assert second.column("total").to_pylist() == [6]


def test_registration_invalidates_the_lowered_collect_document(monkeypatch) -> None:
    import calc_flow.symbolic.lower.program as lowering

    calls = 0
    original = lowering.lower_program_document

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(lowering, "lower_program_document", counting)
    runtime = cf.Runtime()
    table = pa.table({"a": [1, 2]})

    cf.compute(table, lambda t: t.select(double=t["a"] * 2), runtime=runtime)
    runtime._invalidate_symbolic_compile_cache()
    cf.compute(table, lambda t: t.select(double=t["a"] * 2), runtime=runtime)

    assert calls == 2
