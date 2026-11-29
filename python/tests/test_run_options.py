from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pytest

import calc_flow as cf


def test_batch_options_preserve_sync_and_async_contracts() -> None:
    data = pa.table({"value": [2, 3]})
    source = cf.table_input("input", schema=data.schema)
    result = source.select(doubled=source["value"] * 2)
    program = cf.Program("doubled", mode="batch", outputs={"result": result})
    options = cf.RunOptions(
        execution=cf.ExecutionOptions(), datafusion=cf.DataFusionConfig()
    )
    plan = program.compile_batch(options=cf.RunOptions(datafusion=options.datafusion))
    batches = {"input": cf.Batch.from_pyarrow(data)}

    def build(table: cf.TableExpr) -> cf.TableExpr:
        return table.select(doubled=table["value"] * 2)

    expected = {"doubled": [4, 6]}
    assert cf.compute(data, build, options=options).to_pydict() == expected
    assert result.collect(data, options=options).to_pydict() == expected
    assert (
        program.execute({"input": data}, options=options)["result"].to_pydict()
        == expected
    )
    assert (
        plan.execute(batches, options=cf.RunOptions(execution=options.execution))
        .outputs[plan.external_outputs[0]]
        .to_pyarrow()
        .to_pydict()
        == expected
    )

    async def collect() -> None:
        with pytest.raises(RuntimeError, match="event loop"):
            cf.compute(data, build, options=options)
        with pytest.raises(RuntimeError, match="event loop"):
            plan.execute(batches, options=cf.RunOptions())
        inputs = {"input": data}
        pending = program.collect_async(inputs, options=options)
        inputs.clear()
        assert (await pending)["result"].to_pydict() == expected
        assert (
            await cf.compute_async(data, build, options=options)
        ).to_pydict() == expected
        assert (
            await result.collect_async(data, options=options)
        ).to_pydict() == expected

    asyncio.run(collect())


def test_unified_execution_options_enforce_native_deadline() -> None:
    data = pa.table({"value": [2, 3]})
    options = cf.RunOptions(
        execution=cf.ExecutionOptions(
            deadline=datetime(2000, 1, 1, tzinfo=timezone.utc)
        )
    )
    with pytest.raises(cf.CancelledError):
        cf.compute(data, lambda source: source, options=options)


def test_rejects_duplicate_and_inapplicable_options() -> None:
    data = pa.table({"value": [2, 3]})
    source = cf.table_input("input", schema=data.schema)
    program = cf.Program("source", mode="batch", outputs={"result": source})
    runtime_config = cf.StreamRuntimeConfig(checkpointing=False)
    with pytest.raises(TypeError, match=r"options\.stream"):
        source.stream(
            data, config=runtime_config, options=cf.RunOptions(stream=runtime_config)
        )
    with pytest.raises(TypeError, match=r"options\.restore"):
        source.session(restore=False, options=cf.RunOptions(restore=False))
    with pytest.raises(ValueError, match=r"options\.execution"):
        source.session(options=cf.RunOptions(execution=cf.ExecutionOptions()))
    with pytest.raises(ValueError, match=r"options\.datafusion.*compile_batch"):
        program.compile_batch().execute(
            {}, options=cf.RunOptions(datafusion=cf.DataFusionConfig())
        )
    with pytest.raises(TypeError, match=r"options\.datafusion\.target_partitions"):
        cf.PipelineBuilder("options").with_datafusion_config(
            target_partitions=1, options=cf.DataFusionConfig()
        )


def test_session_options_restore_checkpoint_from_legacy_handle(tmp_path: Path) -> None:
    data = pa.table({"value": [2, 3]})
    source = cf.table_input("input", schema=data.schema)
    result = source.select(doubled=source["value"] * 2)
    checkpoint_directory = tmp_path / "session"
    with result.session(
        checkpoints=cf.ManagedCheckpointRuntime(checkpoint_directory)
    ) as session:
        assert session.push(data).to_pydict() == {"doubled": [4, 6]}
        assert session.checkpoint() == 1

    options = replace(
        cf.RunOptions(restore=True), checkpoint_directory=checkpoint_directory
    )
    with result.session(options=options) as session:

        async def push() -> None:
            with pytest.raises(RuntimeError, match="event loop"):
                result.session(options=cf.RunOptions())
            assert session.push(data).to_pydict() == {"doubled": [4, 6]}

        asyncio.run(push())
        assert session.checkpoint() == 2


def test_symbolic_compile_cache_distinguishes_datafusion_configuration() -> None:
    data = pa.table({"value": [2, 3, 4, 5]})
    source = cf.table_input("input", schema=data.schema)
    query = source.sql("SELECT SUM(value) AS total FROM input")
    program = cf.Program("total", mode="batch", outputs={"result": query})
    runtime = cf.Runtime()
    config = cf.DataFusionConfig(target_partitions=4, min_rows_per_partition=1)
    options = cf.RunOptions(datafusion=config)

    default = program.compile_batch(runtime)
    tuned = program.compile_batch(runtime, options=options)
    assert default.fingerprint != tuned.fingerprint
    assert program.compile_batch(runtime).fingerprint == default.fingerprint
    assert (
        program.compile_batch(runtime, options=options).fingerprint == tuned.fingerprint
    )
    for plan, target in ((default, 1), (tuned, 4)):
        result = plan.execute({plan.external_inputs[0]: cf.Batch.from_pyarrow(data)})
        assert result.outputs[plan.external_outputs[0]].to_pyarrow()[
            "total"
        ].to_pylist() == [14]
        assert result.datafusion_metrics[0]["configured_target_partitions"] == target
        assert result.datafusion_metrics[0]["effective_target_partitions"] == target

    original_stream = program.for_mode("stream").compile_stream(runtime)
    tuned_stream = program.for_mode("stream").compile_stream(runtime, options=options)
    assert original_stream.fingerprint != tuned_stream.fingerprint
    assert (
        program.for_mode("stream").compile_stream(runtime).fingerprint
        == original_stream.fingerprint
    )
    builder = cf.PipelineBuilder("datafusion")
    assert (
        builder.with_datafusion_config(options=config).project
        == builder.with_datafusion_config(
            target_partitions=4, min_rows_per_partition=1
        ).project
    )


def test_stream_options_capture_watermarks_before_async_use() -> None:
    data = pa.table({"value": [2, 3]})
    source = cf.table_input("input", schema=data.schema)
    program = cf.Program("copy", mode="stream", outputs={"result": source})
    watermarks = {"input": cf.DisabledWatermarks()}
    options = cf.RunOptions(watermarks=watermarks)
    watermarks["unexpected_input"] = cf.DisabledWatermarks()

    async def collect() -> None:
        async with program.execute({"input": [data]}, options=options) as stream:
            results = [event.table async for event in stream]
        assert pa.concat_tables(results).equals(data)

    asyncio.run(collect())


@pytest.mark.parametrize("explicit_none", [False, True])
def test_execute_preserves_legacy_stream_override(explicit_none: bool) -> None:
    class LegacyProgram(cf.Program):
        def stream(
            self,
            inputs,
            /,
            *,
            runtime=None,
            config=None,
            watermarks=None,
            portability=None,
        ):
            return super().stream(
                inputs,
                runtime=runtime,
                config=config,
                watermarks=watermarks,
                portability=portability,
            )

    data = pa.table({"value": [2, 3]})
    source = cf.table_input("input", schema=data.schema)
    program = LegacyProgram("copy", mode="stream", outputs={"result": source})
    options = {"options": None} if explicit_none else {}

    async def collect() -> None:
        async with program.execute(
            {"input": [data]}, watermarks=cf.DisabledWatermarks(), **options
        ) as stream:
            results = [event.table async for event in stream]
        assert pa.concat_tables(results).equals(data)

    asyncio.run(collect())


def test_replacing_options_preserves_omitted_restore() -> None:
    config = cf.DataFusionConfig()
    options = replace(cf.RunOptions(), datafusion=config)
    data = pa.table({"value": [2, 3]})
    assert cf.compute(data, lambda source: source, options=options).equals(data)
    assert options == cf.RunOptions(datafusion=config)
    assert options.restore is False


def test_explicit_false_survives_replacement_and_rejects_duplicate_restore() -> None:
    omitted = cf.RunOptions()
    config = cf.DataFusionConfig()
    explicit = replace(omitted, restore=False)
    copied = replace(explicit, datafusion=config)

    assert omitted.restore is explicit.restore is copied.restore is False
    assert explicit == cf.RunOptions(restore=False)
    assert omitted != explicit
    assert copied == cf.RunOptions(datafusion=config, restore=False)

    data = pa.table({"value": [2, 3]})
    source = cf.table_input("input", schema=data.schema).select("value")
    with pytest.raises(ValueError, match=r"options\.restore"):
        cf.compute(data, lambda table: table, options=copied)
    with pytest.raises(TypeError, match=r"options\.restore"):
        source.session(options=copied, restore=False)
    with source.session(
        options=replace(omitted, datafusion=config), restore=False
    ) as session:
        assert session.push(data).equals(data)
