"""Table and native-array collection through the single native runtime."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping
from enum import Enum
from typing import TypeVar, Union, cast

import pyarrow as pa

from calc_flow._compat import TypeAliasType, dataclass
from calc_flow._native import Batch, ExecutionOptions, NativeArray, RunResult
from calc_flow._native_array import ArrayExecutionOptions
from calc_flow.options import DataFusionConfig, RunOptions, _legacy_option, _run_options
from calc_flow.pipeline import (
    _SYMBOLIC_COMPILE_CACHE_MAX_ENTRIES,
    BatchExecutionPlan,
    Runtime,
    _canonical,
)
from calc_flow.symbolic import errors
from calc_flow.symbolic.expr import (
    ArrayExpr,
    Parameter,
    TableExpr,
    _single_output_batch_program,
    table_input,
)
from calc_flow.symbolic.lower.bindings import _BatchBindings
from calc_flow.symbolic.native_arrays import is_native_array
from calc_flow.symbolic.nodes import CDType, CInt, CSeq, CStr
from calc_flow.symbolic.program import Program, _node_name, _selected_runtime
from calc_flow.symbolic.query_analysis import PortabilityRequest, _gate

TableData = TypeAliasType("TableData", Union[pa.Table, pa.RecordBatch, Batch])
T = TypeVar("T")


def _require_blocking(entry: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    message = f"{entry}() cannot run inside an event loop"
    if entry not in (
        "collect_array",
        "collect_arrays",
        "session",
        "session.checkpoint",
    ):
        message += f"; use {entry}_async()"
    raise RuntimeError(message)


def _arrow_table(data: TableData, path: str) -> pa.Table | pa.RecordBatch:
    if isinstance(data, Batch):
        if data.kind != "table":
            raise TypeError(f"{path}: expected table input, got {data.kind} Batch")
        return data.to_pyarrow()
    if isinstance(data, (pa.Table, pa.RecordBatch)):
        return data
    raise TypeError(
        f"{path}: expected Arrow Table, RecordBatch or table Batch; "
        f"got {type(data).__name__}"
    )


def _has_arrow_metadata(schema: pa.Schema) -> bool:
    return schema.metadata is not None or any(
        field.metadata is not None for field in schema
    )


def _strip_batch_arrow_metadata(batch: Batch) -> Batch:
    stripped = batch._strip_arrow_metadata()
    if stripped is not None:
        return stripped
    return batch._replace_table(_without_arrow_metadata(batch.to_pyarrow()))


def _normalized_table_batch(data: TableData, table: pa.Table | pa.RecordBatch) -> Batch:
    if isinstance(data, Batch):
        return _strip_batch_arrow_metadata(data)
    normalized = (
        _without_arrow_metadata(table) if _has_arrow_metadata(table.schema) else table
    )
    return Batch.from_pyarrow(normalized)


def _table_batch(data: TableData, path: str) -> Batch:
    if isinstance(data, Batch):
        if data.kind != "table":
            raise TypeError(f"{path}: expected table input, got {data.kind} Batch")
        return _strip_batch_arrow_metadata(data)
    if isinstance(data, (pa.Table, pa.RecordBatch)):
        normalized = (
            _without_arrow_metadata(data) if _has_arrow_metadata(data.schema) else data
        )
        return Batch.from_pyarrow(normalized)
    raise TypeError(
        f"{path}: expected Arrow Table, RecordBatch or table Batch; "
        f"got {type(data).__name__}"
    )


def _without_arrow_metadata(table: pa.Table | pa.RecordBatch) -> pa.Table:
    # Symbolic schemas omit Arrow metadata; rewrap the same column buffers.
    schema = pa.schema([field.remove_metadata() for field in table.schema])
    if table.num_columns:
        return pa.Table.from_arrays(table.columns, schema=schema)
    # RecordBatch metadata replacement preserves zero-column row counts.
    batches = table.to_batches() if isinstance(table, pa.Table) else [table]
    return pa.Table.from_batches(
        [batch.replace_schema_metadata(None) for batch in batches], schema=schema
    )


def _input_kind(value: TableExpr | ArrayExpr | Parameter[object]) -> str:
    if isinstance(value, Parameter):
        return "static parameter"
    return "array input" if isinstance(value, ArrayExpr) else "table input"


def _check_input_names(
    provided: Mapping[str, object],
    expected: Mapping[str, T],
    root: str,
    describe: Callable[[T], str],
) -> None:
    for name, value in expected.items():
        if name not in provided:
            raise ValueError(f"{root}.{name}: missing {describe(value)}")
    for name in provided:
        if name not in expected:
            raise ValueError(f"{root}.{name}: unexpected input name")


def _validated_inputs(
    inputs: Mapping[str, TableData | NativeArray],
    expected: Mapping[str, TableExpr | ArrayExpr | Parameter[object]],
) -> dict[str, TableData | NativeArray]:
    if not isinstance(inputs, Mapping):
        raise TypeError("collect.inputs: expected a mapping by declared input name")
    copied = dict(inputs)
    _check_input_names(copied, expected, "inputs", _input_kind)
    return copied


def _input_batch(
    data: TableData | NativeArray,
    value: TableExpr | ArrayExpr | Parameter[object],
    path: str,
) -> Batch:
    if _is_native_declaration(value):
        return _native_input_batch(data, value, path)
    if isinstance(value, Parameter) and value.kind == "array":
        if not isinstance(data, Batch) or data.kind != "array":
            raise TypeError(
                f"{path}: expected array Batch; use Batch.from_array "
                "and register its provider"
            )
        return data
    return _table_batch(cast(TableData, data), path)


def _is_native_declaration(value: TableExpr | ArrayExpr | Parameter[object]) -> bool:
    if isinstance(value, ArrayExpr):
        return True
    backend = value._node.attr("backend")
    return (
        isinstance(value, Parameter)
        and value.kind == "array"
        and isinstance(backend, CStr)
        and backend.value == "native"
    )


def _native_input_batch(
    data: TableData | NativeArray,
    declaration: TableExpr | ArrayExpr | Parameter[object],
    path: str,
) -> Batch:
    if isinstance(data, NativeArray):
        batch = Batch.from_array(data, backend="native")
    elif isinstance(data, Batch):
        batch = data
    else:
        raise TypeError(f"{path}.backend: expected NativeArray or native array Batch")
    if batch.kind != "array" or batch.backend != "native":
        raise TypeError(f"{path}.backend: expected a native array payload")
    array = batch.array
    if not isinstance(array, NativeArray):
        raise TypeError(f"{path}.backend: expected an actual native array payload")
    _validate_native_descriptor(array, declaration, path)
    return batch


def _validate_native_descriptor(
    array: NativeArray,
    declaration: TableExpr | ArrayExpr | Parameter[object],
    path: str,
) -> None:
    dtype = declaration._node.attr("dtype")
    if not isinstance(dtype, CDType) or array.dtype != dtype.name:
        raise ValueError(f"{path}.dtype: native dtype differs from its declaration")
    shape = declaration._node.attr("shape")
    if not isinstance(shape, CSeq) or len(shape.items) != len(array.shape):
        raise ValueError(f"{path}.shape: native rank differs from its declaration")
    for index, dimension in enumerate(shape.items):
        if isinstance(dimension, CInt) and dimension.value != array.shape[index]:
            raise ValueError(
                f"{path}.shape: native extent differs from its declaration"
            )


def _collect_batches(
    program: Program, inputs: Mapping[str, TableData | NativeArray]
) -> dict[str, Batch]:
    expected = {_node_name(value._node): value for value in program.inputs}
    copied = _validated_inputs(inputs, expected)
    return {
        name: _input_batch(copied[name], value, f"inputs.{name}")
        for name, value in expected.items()
    }


def _prepare_collect(
    program: Program,
    inputs: Mapping[str, TableData | NativeArray],
    runtime: Runtime | None,
    portability: PortabilityRequest | None = None,
    datafusion: DataFusionConfig | None = None,
) -> tuple[BatchExecutionPlan, dict[str, Batch], dict[str, str]]:
    if portability is None and program.update_semantics == "legacy_append":
        batches = _collect_batches(program, inputs)
        return _prepare_collect_batches(
            program, batches, _selected_runtime(runtime), datafusion=datafusion
        )
    selected = _selected_runtime(runtime)
    with selected._registration_lock:
        _gate(program, selected, portability)
        batches = _collect_batches(program, inputs)
        return _prepare_collect_batches(
            program, batches, selected, datafusion=datafusion
        )


@dataclass(frozen=True, slots=True)
class _LoweredCollect:
    """Immutable lowering template shared by repeated collects of one program."""

    project_json: str
    input_names: tuple[tuple[str, tuple[str, ...]], ...]
    output_names: tuple[tuple[str, str], ...]


def _lower_collect(
    program: Program,
    selected: Runtime,
    array_options: ArrayExecutionOptions | None = None,
    *,
    datafusion: DataFusionConfig | None = None,
) -> _LoweredCollect:
    from calc_flow.symbolic.lower.program import lower_program_document

    bindings = _BatchBindings()
    document = lower_program_document(
        program,
        selected,
        "batch",
        _bindings=bindings,
        _array_options=array_options,
        datafusion=datafusion,
    )
    input_names, output_names = bindings.names()
    return _LoweredCollect(
        _canonical(document),
        tuple(input_names.items()),
        tuple(output_names.items()),
    )


def _lowered_collect(
    program: Program, selected: Runtime, datafusion: DataFusionConfig | None
) -> _LoweredCollect:
    # Registrations clear the runtime cache.
    from calc_flow.symbolic.inner_join_sql import cache_policy as join_cache_policy
    from calc_flow.symbolic.union import cache_policy

    key = (
        "collect",
        program.fingerprint,
        datafusion,
        tuple(value._node.node_bytes for value in program.inputs),
        *cache_policy(program, selected),
        *join_cache_policy(program),
    )

    def lower() -> _LoweredCollect:
        if datafusion is None:
            return _lower_collect(program, selected)
        return _lower_collect(program, selected, datafusion=datafusion)

    return cast(_LoweredCollect, selected._cached_symbolic_compile(key, lower))


@dataclass(frozen=True, slots=True)
class _CompiledCollectTemplate:
    """Stateless native execution plan template forked in O(1) per collect."""

    input_names: dict[str, tuple[str, ...]]
    output_names: dict[str, str]
    plan: BatchExecutionPlan


_ORIGINAL_COMPILE_BATCH_PROJECT = Runtime.compile_batch_project
_ORIGINAL_LOWER_COLLECT = _lower_collect


def _can_use_plan_template_cache(selected: Runtime) -> bool:
    return (
        Runtime.compile_batch_project is _ORIGINAL_COMPILE_BATCH_PROJECT
        and type(selected).compile_batch_project is _ORIGINAL_COMPILE_BATCH_PROJECT
        and _lower_collect is _ORIGINAL_LOWER_COLLECT
    )


def _collect_template_key(
    program: Program, datafusion: DataFusionConfig | None
) -> tuple[object, ...]:
    return (
        "collect_template",
        program.fingerprint,
        datafusion,
        tuple(value._node.digest for value in program.inputs),
    )


def _bind_collect_template(
    template: _CompiledCollectTemplate, batches: Mapping[str, Batch]
) -> tuple[BatchExecutionPlan, dict[str, Batch], dict[str, str]] | None:
    for name in batches:
        if name not in template.input_names:
            errors.raise_compile(
                f"inputs.{name}",
                errors.INVALID_LITERAL,
                "unconsumed explicit input; remove it from Program.inputs",
            )
    forked = template.plan._fork_stateless()
    if forked is None:
        return None
    physical = {
        endpoint: batches[name]
        for name, endpoints in template.input_names.items()
        for endpoint in endpoints
    }
    return forked, physical, template.output_names


def _collect_array_template_key(
    program: Program, limits: ArrayExecutionOptions
) -> tuple[object, ...]:
    return (
        "collect_array_template",
        program.fingerprint,
        tuple(value._node.digest for value in program.inputs),
        limits.max_elements,
        limits.max_allocation_bytes,
    )


def _try_warm_collect_key(
    key: tuple[object, ...],
    batches: Mapping[str, Batch],
    selected: Runtime,
) -> tuple[BatchExecutionPlan, dict[str, Batch], dict[str, str]] | None:
    if not _can_use_plan_template_cache(selected):
        return None
    cached = selected._collect_plan_cache.get(key)
    if not isinstance(cached, _CompiledCollectTemplate):
        return None
    return _bind_collect_template(cached, batches)


def _try_warm_collect(
    program: Program,
    batches: Mapping[str, Batch],
    selected: Runtime,
    datafusion: DataFusionConfig | None,
) -> tuple[BatchExecutionPlan, dict[str, Batch], dict[str, str]] | None:
    return _try_warm_collect_key(
        _collect_template_key(program, datafusion), batches, selected
    )


def _store_collect_template(
    selected: Runtime,
    key: tuple[object, ...],
    template: _CompiledCollectTemplate,
) -> None:
    cache = selected._collect_plan_cache
    if len(cache) >= _SYMBOLIC_COMPILE_CACHE_MAX_ENTRIES:
        del cache[next(iter(cache))]
    cache[key] = template


def _maybe_cache_collect_template(
    selected: Runtime,
    key: tuple[object, ...],
    generation: int,
    template: _CompiledCollectTemplate,
) -> BatchExecutionPlan:
    if generation != selected._symbolic_cache_generation:
        return template.plan
    forked = template.plan._fork_stateless()
    if forked is None:
        return template.plan
    _store_collect_template(selected, key, template)
    return forked


def _check_consumed_inputs(
    batches: Mapping[str, Batch], input_names: Mapping[str, tuple[str, ...]]
) -> None:
    for name in batches:
        if name not in input_names:
            errors.raise_compile(
                f"inputs.{name}",
                errors.INVALID_LITERAL,
                "unconsumed explicit input; remove it from Program.inputs",
            )


def _compile_collect_locked(
    program: Program,
    batches: Mapping[str, Batch],
    selected: Runtime,
    _lowered: _LoweredCollect | None,
    datafusion: DataFusionConfig | None,
) -> tuple[BatchExecutionPlan, dict[str, tuple[str, ...]], dict[str, str]]:
    use_cache = _lowered is None and _can_use_plan_template_cache(selected)
    generation = selected._symbolic_cache_generation
    lowered = (
        _lowered_collect(program, selected, datafusion)
        if _lowered is None
        else _lowered
    )
    input_names = dict(lowered.input_names)
    output_names = dict(lowered.output_names)
    _check_consumed_inputs(batches, input_names)
    plan: object = selected.compile_batch_project(lowered.project_json)
    resolved_outputs = {name: output_names[name] for name, _ in program.outputs}
    if use_cache and isinstance(plan, BatchExecutionPlan):
        plan = _maybe_cache_collect_template(
            selected,
            _collect_template_key(program, datafusion),
            generation,
            _CompiledCollectTemplate(input_names, resolved_outputs, plan),
        )
    return cast(BatchExecutionPlan, plan), input_names, resolved_outputs


def _prepare_collect_batches(
    program: Program,
    batches: Mapping[str, Batch],
    selected: Runtime,
    _lowered: _LoweredCollect | None = None,
    *,
    datafusion: DataFusionConfig | None = None,
) -> tuple[BatchExecutionPlan, dict[str, Batch], dict[str, str]]:
    if _lowered is None:
        warm = _try_warm_collect(program, batches, selected, datafusion)
        if warm is not None:
            return warm
    with selected._registration_lock:
        if _lowered is None:
            warm = _try_warm_collect(program, batches, selected, datafusion)
            if warm is not None:
                return warm
        plan, input_names, resolved_outputs = _compile_collect_locked(
            program, batches, selected, _lowered, datafusion
        )
    physical = {
        endpoint: batches[name]
        for name, endpoints in input_names.items()
        for endpoint in endpoints
    }
    return plan, physical, resolved_outputs


def _tables(result: RunResult, outputs: dict[str, str]) -> dict[str, pa.Table]:
    # Each RunResult.outputs read rebuilds every Batch wrapper; read it once.
    batches = result.outputs
    return {name: batches[port].to_pyarrow() for name, port in outputs.items()}


def _validate_collect_array_args(
    expression: ArrayExpr,
    runtime: Runtime,
    options: ExecutionOptions | None,
    array_options: ArrayExecutionOptions | None,
) -> ArrayExecutionOptions:
    _require_blocking("collect_array")
    if not is_native_array(expression._node):
        raise TypeError("collect_array requires a native ArrayExpr")
    _validate_options(options)
    if not isinstance(runtime, Runtime):
        raise TypeError("collect_array requires an explicit calc_flow Runtime")
    if array_options is not None and not isinstance(
        array_options, ArrayExecutionOptions
    ):
        raise TypeError("array_options must be ArrayExecutionOptions or None")
    return ArrayExecutionOptions() if array_options is None else array_options


def _compile_collect_array_locked(
    program: Program,
    batches: dict[str, Batch],
    runtime: Runtime,
    limits: ArrayExecutionOptions,
    template_key: tuple[object, ...],
) -> tuple[BatchExecutionPlan, dict[str, Batch], dict[str, str]]:
    warm = _try_warm_collect_key(template_key, batches, runtime)
    if warm is not None:
        return warm
    use_cache = _can_use_plan_template_cache(runtime)
    generation = runtime._symbolic_cache_generation
    key = (
        "collect_array",
        program.fingerprint,
        tuple(value._node.node_bytes for value in program.inputs),
        limits.max_elements,
        limits.max_allocation_bytes,
    )
    lowered = cast(
        _LoweredCollect,
        runtime._cached_symbolic_compile(
            key, lambda: _lower_collect(program, runtime, limits)
        ),
    )
    plan, input_names, outputs = _compile_collect_locked(
        program, batches, runtime, lowered, None
    )
    if use_cache and isinstance(plan, BatchExecutionPlan):
        plan = _maybe_cache_collect_template(
            runtime,
            template_key,
            generation,
            _CompiledCollectTemplate(input_names, outputs, plan),
        )
    bound = {
        endpoint: batches[name]
        for name, endpoints in input_names.items()
        for endpoint in endpoints
    }
    return plan, bound, outputs


def _collect_array(
    expression: ArrayExpr,
    inputs: Mapping[str, TableData | NativeArray],
    runtime: Runtime,
    options: ExecutionOptions | None,
    array_options: ArrayExecutionOptions | None,
) -> NativeArray:
    limits = _validate_collect_array_args(expression, runtime, options, array_options)
    program = Program("collect_array", engine="sql", outputs={"output": expression})
    batches = _collect_batches(program, inputs)
    template_key = _collect_array_template_key(program, limits)
    warm = _try_warm_collect_key(template_key, batches, runtime)
    if warm is None:
        with runtime._registration_lock:
            plan, bound, outputs = _compile_collect_array_locked(
                program, batches, runtime, limits, template_key
            )
    else:
        plan, bound, outputs = warm
    return _native_output(
        plan.execute(bound, options=options).outputs[outputs["output"]]
    )


def _native_output(output: Batch) -> NativeArray:
    if output.kind != "array" or output.backend != "native":
        raise TypeError("collect_array.output: expected a native array Batch")
    array = output.array
    if not isinstance(array, NativeArray):
        raise TypeError("collect_array.output: expected an actual native array payload")
    return array


class _Portability(Enum):
    UNAVAILABLE = "unavailable"


def _collect(
    program: Program,
    inputs: Mapping[str, TableData | NativeArray],
    runtime: Runtime | None,
    options: ExecutionOptions | RunOptions | None,
    portability: PortabilityRequest | _Portability | None = _Portability.UNAVAILABLE,
) -> dict[str, pa.Table]:
    _require_blocking("collect")
    _require_table_outputs(program)
    execution, datafusion, portability = _collect_options(
        options, portability, "collect"
    )
    plan, bound, outputs = _prepare_collect(
        program, inputs, runtime, portability, datafusion
    )
    return _tables(plan.execute(bound, options=execution), outputs)


def _as_input_mapping(
    program: Program, inputs: T | Mapping[str, T], error: str
) -> Mapping[str, T]:
    if isinstance(inputs, Mapping):
        return dict(inputs)
    if len(program.inputs) != 1 or not isinstance(program.inputs[0], TableExpr):
        raise ValueError(error)
    return {_node_name(program.inputs[0]._node): inputs}


def _table_inputs(
    program: Program, inputs: TableData | Mapping[str, TableData | NativeArray]
) -> Mapping[str, TableData | NativeArray]:
    return _as_input_mapping(
        program,
        inputs,
        "collect: multiple inputs require a mapping by declared input name",
    )


def compute(
    data: TableData,
    build: Callable[[TableExpr], TableExpr],
    /,
    *,
    runtime: Runtime | None = None,
    options: ExecutionOptions | RunOptions | None = None,
) -> pa.Table:
    """Build from Arrow fields and independently compute the result.

    The inferred input has no ordering. For temporal expressions, declare
    ordering with ``table_input`` and execute through ``TableExpr.collect``.
    """
    _require_blocking("compute")
    program, batch = _build_program(data, build)
    return _collect(program, {"input": batch}, runtime, options)["output"]


def _build_program(
    data: TableData,
    build: Callable[[TableExpr], TableExpr],
) -> tuple[Program, Batch]:
    if isinstance(data, (pa.Table, pa.RecordBatch)):
        normalized = (
            _without_arrow_metadata(data) if _has_arrow_metadata(data.schema) else data
        )
        schema = normalized.schema
        batch = Batch.from_pyarrow(normalized)
    elif isinstance(data, Batch):
        if data.kind != "table":
            raise TypeError(
                f"compute.data: expected table input, got {data.kind} Batch"
            )
        batch = _strip_batch_arrow_metadata(data)
        schema = batch._arrow_schema()
    else:
        raise TypeError(
            "compute.data: expected Arrow Table, RecordBatch or table Batch; "
            f"got {type(data).__name__}"
        )
    source = table_input("input", schema=schema)
    if not callable(build):
        raise TypeError("compute.build: expected a callable returning TableExpr")
    output = build(source)
    if not isinstance(output, TableExpr):
        if inspect.iscoroutine(output):
            output.close()
        raise TypeError(
            f"compute.build: expected TableExpr, got {type(output).__name__}; "
            "use a synchronous expression builder"
        )
    return _single_output_batch_program("compute", output), batch


def _collect_async(
    program: Program,
    inputs: Mapping[str, TableData | NativeArray],
    runtime: Runtime | None,
    options: ExecutionOptions | RunOptions | None,
    portability: PortabilityRequest | None = None,
) -> Awaitable[dict[str, pa.Table]]:
    _require_table_outputs(program)
    execution, datafusion, portability = _collect_options(
        options, portability, "collect_async"
    )
    if portability is not None or program.update_semantics == "latest_relation":
        selected = _selected_runtime(runtime)
        captured = dict(inputs)

        async def strict_execute() -> dict[str, pa.Table]:
            plan, bound, outputs = await _run_blocking_compile(
                _prepare_collect, program, captured, selected, portability, datafusion
            )
            return await _execute_collect(plan, bound, outputs, execution)

        return strict_execute()
    batches = _collect_batches(program, inputs)
    selected = _selected_runtime(runtime)
    warm = _try_warm_collect(program, batches, selected, datafusion)
    if warm is not None:
        plan, bound, outputs = warm
        return _execute_collect(plan, bound, outputs, execution)

    async def execute() -> dict[str, pa.Table]:
        plan, bound, outputs = await _run_blocking_compile(
            _prepare_collect_batches, program, batches, selected, datafusion=datafusion
        )
        return await _execute_collect(plan, bound, outputs, execution)

    return execute()


def _require_table_outputs(program: Program) -> None:
    if any(isinstance(value, ArrayExpr) for _, value in program.outputs):
        raise TypeError(
            "collect returns tables; use ArrayExpr.collect_array for one array result"
        )


async def _run_blocking_compile(
    compile_plan: Callable[..., T], *args: object, **kwargs: object
) -> T:
    task = asyncio.create_task(asyncio.to_thread(compile_plan, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        from calc_flow.runtime import _finish_cleanup

        async def drain() -> None:
            await asyncio.gather(task, return_exceptions=True)

        await _finish_cleanup(drain())
        raise


def _validate_options(options: ExecutionOptions | None) -> None:
    if options is not None and type(options) is not ExecutionOptions:
        raise TypeError("options must be a calc_flow.ExecutionOptions or None")


def _collect_options(
    options: ExecutionOptions | RunOptions | None,
    portability: PortabilityRequest | _Portability | None,
    entry: str,
) -> tuple[ExecutionOptions | None, DataFusionConfig | None, PortabilityRequest | None]:
    legacy = None if isinstance(portability, _Portability) else portability
    if not isinstance(options, RunOptions):
        _validate_options(options)
        return options, None, legacy
    allowed = () if isinstance(portability, _Portability) else ("portability",)
    _run_options(options, entry, "execution", "datafusion", *allowed)
    return (
        options.execution,
        options.datafusion,
        _legacy_option("portability", options.portability, legacy),
    )


async def _execute_collect(
    plan: BatchExecutionPlan,
    bound: dict[str, Batch],
    outputs: dict[str, str],
    options: ExecutionOptions | None,
) -> dict[str, pa.Table]:
    return _tables(await plan.execute_async(bound, options=options), outputs)


def _collect_table_async(
    program: Program,
    inputs: Mapping[str, TableData | NativeArray],
    runtime: Runtime | None,
    options: ExecutionOptions | RunOptions | None,
) -> Awaitable[pa.Table]:
    execution, datafusion, _ = _collect_options(
        options, _Portability.UNAVAILABLE, "collect_async"
    )
    batches = _collect_batches(program, inputs)
    selected = _selected_runtime(runtime)
    warm = _try_warm_collect(program, batches, selected, datafusion)
    if warm is not None:
        plan, bound, outputs = warm

        async def execute_warm() -> pa.Table:
            return (await _execute_collect(plan, bound, outputs, execution))["output"]

        return execute_warm()

    async def execute() -> pa.Table:
        plan, bound, outputs = await _run_blocking_compile(
            _prepare_collect_batches, program, batches, selected, datafusion=datafusion
        )
        return (await _execute_collect(plan, bound, outputs, execution))["output"]

    return execute()


def compute_async(
    data: TableData,
    build: Callable[[TableExpr], TableExpr],
    /,
    *,
    runtime: Runtime | None = None,
    options: ExecutionOptions | RunOptions | None = None,
) -> Awaitable[pa.Table]:
    """Capture the input Batch and await cancellation-aware native execution.

    Arrow buffers are shared. Keep their underlying storage read-only until
    execution completes; this does not copy the table contents.

    The inferred input has no ordering. For temporal expressions, declare
    ordering with ``table_input`` and await ``TableExpr.collect_async``.
    """
    program, batch = _build_program(data, build)
    return _collect_table_async(program, {"input": batch}, runtime, options)
