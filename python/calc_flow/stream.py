"""Owned asynchronous expression results from the native streaming runtime."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from dataclasses import fields, replace
from types import TracebackType
from typing import Any, Generic, TypeVar, cast

import pyarrow as pa
from typing_extensions import Unpack

from calc_flow._compat import dataclass
from calc_flow._native import (
    Batch,
    NativeArray,
    StreamingRuntimeError,
    _ArrowResultQueue,
    _ArrowResultSink,
    _ArrowSource,
)
from calc_flow._stream_inputs import (
    StreamInput as StreamInput,
)
from calc_flow._stream_inputs import (
    _capture_stream_inputs,
    _capture_watermarks,
    _IterableSource,
    _selected_policies,
    _source_binding,
)
from calc_flow._stream_io import NativeStreamSource, _source_entries
from calc_flow.compute import (
    TableData,
    _as_input_mapping,
    _check_input_names,
    _input_batch,
    _run_blocking_compile,
)
from calc_flow.options import (
    DataFusionConfig,
    RunOptions,
    _legacy_option,
    _run_options,
    _stream_controls,
    _StreamKeywords,
)
from calc_flow.pipeline import Runtime, StreamExecutionPlan, _canonical
from calc_flow.runtime import (
    EdgeBudget,
    JobOutcome,
    ManagedCheckpointRuntime,
    SinkBinding,
    SourceBinding,
    StreamingError,
    StreamingJob,
    StreamingRunner,
    StreamRuntimeConfig,
    WatermarkPolicy,
    _finish_cleanup,
    _resolved_config,
)
from calc_flow.symbolic import errors
from calc_flow.symbolic.expr import Parameter, TableExpr
from calc_flow.symbolic.lower.bindings import _BatchBindings
from calc_flow.symbolic.program import Program, _node_name, _selected_runtime
from calc_flow.symbolic.query_analysis import PortabilityRequest, _gate


@dataclass(frozen=True, slots=True)
class StreamOutput:
    """One logically named output; independent outputs need not arrive together."""

    name: str
    table: pa.Table


@dataclass(frozen=True, slots=True)
class _StreamRequest:
    program: Program
    inputs: Mapping[str, StreamInput | TableData | NativeArray]
    runtime: Runtime | None
    config: StreamRuntimeConfig | None
    watermarks: WatermarkPolicy | Mapping[str, WatermarkPolicy] | None
    portability: PortabilityRequest | None = None
    datafusion: DataFusionConfig | None = None


class _QueueSink:
    def __init__(
        self,
        name: str,
        queue: asyncio.Queue[StreamOutput],
        ready: asyncio.Event,
    ) -> None:
        self._name = name
        self._queue = queue
        self._ready = ready

    async def open(self) -> None:
        pass

    async def write(self, batch: Batch) -> None:
        await self._queue.put(StreamOutput(self._name, batch.to_pyarrow()))
        self._ready.set()

    async def close(self) -> None:
        pass


def _stream_input_kind(value: TableExpr | Parameter) -> str:
    return "input"


def _validate_request(request: _StreamRequest) -> dict[str, TableExpr | Parameter]:
    expected = {_node_name(value._node): value for value in request.program.inputs}
    _check_input_names(request.inputs, expected, "stream.inputs", _stream_input_kind)
    for name, output in request.program.outputs:
        if not isinstance(output, TableExpr):
            raise TypeError(f"stream.outputs.{name}: expected TableExpr")
    return expected


def _connector_inputs(request: _StreamRequest) -> bool:
    return any(
        isinstance(value, NativeStreamSource) for value in request.inputs.values()
    )


def _validate_connector_request(request: _StreamRequest) -> None:
    expected = _validate_request(request)
    for name, table in expected.items():
        if isinstance(table, TableExpr) and not isinstance(
            request.inputs[name], NativeStreamSource
        ):
            raise ValueError(
                "stream connectors require native sources for all dynamic inputs"
            )
    if request.watermarks is not None:
        raise ValueError("stream connector watermarks belong in the source declaration")


def _compile_stream(
    request: _StreamRequest,
) -> tuple[
    StreamExecutionPlan,
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, str]],
    frozenset[str],
    dict[str, Any],
]:
    from calc_flow.symbolic.lower.program import lower_program_document

    selected = _selected_runtime(request.runtime)
    with selected._registration_lock:
        _gate(request.program, selected, request.portability)
        connector_inputs = _connector_inputs(request)
        if connector_inputs:
            bindings = _BatchBindings()
            document = lower_program_document(
                request.program,
                selected,
                "stream",
                _bindings=bindings,
                datafusion=request.datafusion,
            )
            names, outputs = bindings.names()
            snapshots = _snapshot_inputs(document, bindings)
            canonical = None
        else:
            from calc_flow.symbolic.distinct import (
                cache_policy as distinct_cache_policy,
            )
            from calc_flow.symbolic.event_window_sql import (
                cache_policy as window_cache_policy,
            )
            from calc_flow.symbolic.inner_join_sql import (
                cache_policy as join_cache_policy,
            )
            from calc_flow.symbolic.order import cache_policy as order_cache_policy
            from calc_flow.symbolic.over import cache_policy as over_cache_policy
            from calc_flow.symbolic.union import cache_policy

            key = (
                "stream_lowering",
                request.program.fingerprint,
                tuple(value._node.node_bytes for value in request.program.inputs),
                request.datafusion,
                *cache_policy(request.program, selected),
                *window_cache_policy(request.program),
                *distinct_cache_policy(request.program),
                *order_cache_policy(request.program),
                *over_cache_policy(request.program),
                *join_cache_policy(request.program),
            )

            def lower():
                bindings = _BatchBindings()
                document = lower_program_document(
                    request.program,
                    selected,
                    "stream",
                    _bindings=bindings,
                    datafusion=request.datafusion,
                )
                names, outputs = bindings.names()
                return (
                    document,
                    _canonical(document),
                    names,
                    outputs,
                    _snapshot_inputs(document, bindings),
                )

            document, canonical, names, outputs, snapshots = (
                selected._cached_symbolic_compile(key, lower)
            )
        reserved = {node["id"] for node in document["graph"]["nodes"]}
        sinks = {}
        for index, (logical, physical) in enumerate(outputs.items()):
            sink_id = f"stream_sink_{index}"
            while sink_id in reserved:
                sink_id += "_"
            reserved.add(sink_id)
            sinks[logical] = (physical, sink_id)
        if connector_inputs:
            expected = _validate_request(request)
            document["sources"] = _source_entries(request.inputs, expected, names)
            budget = (request.config or StreamRuntimeConfig()).edge_budget
            document["runtime"]["options"].update(
                max_batch_rows=budget.max_rows,
                max_batch_bytes=budget.max_bytes,
            )
            canonical = _canonical(document)
            plan = StreamExecutionPlan(
                selected._inner._compile_stream_connector_results(canonical)
            )
        else:
            plan = selected._compile_stream_graph_project(canonical)
        return (
            plan,
            names,
            sinks,
            snapshots,
            document,
        )


def _snapshot_inputs(
    document: dict[str, Any], bindings: _BatchBindings
) -> frozenset[str]:
    """Trace snapshot ingress through row expressions to logical sources.

    Native SQL/state boundaries own their output batches. In particular, an
    append aggregate before snapshot SQL must retain its existing source slicing.
    """
    upstreams = _snapshot_upstreams(document["graph"])
    return frozenset(
        name
        for name, endpoints in bindings.inputs.items()
        if any(node in upstreams for node, _ in endpoints)
    )


def _snapshot_upstreams(graph: dict[str, Any]) -> frozenset[str]:
    nodes = {node["id"]: node for node in graph["nodes"]}
    parents: dict[str, list[str]] = {}
    for edge in graph["edges"]:
        parents.setdefault(edge["target_node"], []).append(edge["source_node"])
    pending = [
        node["id"]
        for node in graph["nodes"]
        if node["operator"]["kind"] in {"snapshot_sql", "aligned_snapshot_sql"}
    ]
    visited: set[str] = set()
    while pending:
        node_id = pending.pop()
        if node_id in visited:
            continue
        node = nodes[node_id]
        if node["operator"]["kind"] not in {
            "expression",
            "snapshot_sql",
            "aligned_snapshot_sql",
        }:
            continue
        visited.add(node_id)
        pending.extend(parents.get(node_id, ()))
    return frozenset(visited)


def _outcome_error(
    outcome: JobOutcome,
    failure: str | None,
) -> StreamingRuntimeError:
    if not outcome.errors:
        return StreamingRuntimeError(f"stream: native job ended in {outcome.state}")
    detail = outcome.errors[0]
    if failure is not None:
        detail = replace(detail, message=failure)
    error = StreamingRuntimeError(detail.message)
    error._calc_flow_native_safe_fields = tuple(
        getattr(detail, field.name) for field in fields(detail)
    )
    return error


def _logical_distinct_error(error, names):
    """Project native DISTINCT binding obligations to convenience input names."""
    if error.component_kind != "source":
        return error
    physical = error.component_id
    logical = next((name for name, ports in names.items() if physical in ports), None)
    prefix = f"stream.inputs.{physical}."
    if logical is None or not error.message.startswith(prefix):
        return error
    suffix = error.message[len(prefix) :]
    if not suffix.startswith(
        ("boundedness: source_", "watermark_policy: finality_unproven")
    ):
        return error
    return _rename_distinct_error(error, logical, suffix)


def _rename_distinct_error(error, logical, suffix):
    details = {
        field.name: getattr(error, field.name) for field in fields(StreamingError)
    }
    details.update(message=f"stream.inputs.{logical}.{suffix}", component_id=logical)
    projected = StreamingRuntimeError(details["message"])
    projected._calc_flow_native_safe_fields = tuple(
        details[field.name] for field in fields(StreamingError)
    )
    return projected


T = TypeVar("T")


class StreamResults(Generic[T]):
    """One-shot stream owned by ``async with``; iterate only inside its context.

    Ordinary iterables have best-effort delivery with no restart guarantee.
    Checkpointing stays off unless ``config.checkpointing=True``, which adds
    temporary checkpoints removed at close; a config that leaves
    ``checkpointing`` unset also runs without them. Use an explicit runner for
    durable recovery or sinks.
    """

    def __init__(self, request: _StreamRequest, *, table_output: bool) -> None:
        self._request = request
        self._connector_sources = _connector_inputs(request)
        if self._connector_sources:
            _validate_connector_request(request)
        self._table_output = table_output
        self._entered = False
        self._closed = False
        self._next_busy = False
        self._job: StreamingJob | None = None
        self._starting: asyncio.Task[None] | None = None
        self._waiter: asyncio.Task[JobOutcome] | None = None
        self._closing: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[StreamOutput]
        self._ready: asyncio.Event
        self._native_queue: _ArrowResultQueue | None = None
        self._adapters: list[_IterableSource] = []
        self._root: str | None = None

    @property
    def job(self) -> StreamingJob:
        """The owned native job, available after successful context entry."""
        if self._job is None:
            raise RuntimeError("stream.job: enter with async with before accessing job")
        return self._job

    async def __aenter__(self) -> StreamResults[T]:
        if self._entered or self._closed:
            raise RuntimeError("stream: a result context may be entered only once")
        self._entered = True
        self._queue = asyncio.Queue(maxsize=1)
        self._ready = asyncio.Event()
        self._starting = asyncio.create_task(self._start())
        try:
            await asyncio.shield(self._starting)
            if self._closed:
                raise asyncio.CancelledError("stream: closed during context entry")
        except BaseException:
            await _finish_cleanup(self.aclose())
            raise
        return self

    async def _start(self) -> None:
        expected = _validate_request(self._request)
        policies = _selected_policies(
            self._request.inputs, expected, self._request.watermarks
        )
        config = _resolved_config(self._request.config, False)
        config._native()
        plan, names, outputs, snapshots, _ = await _run_blocking_compile(
            _compile_stream, self._request
        )
        plan._inner.validate_runtime_config(config._native())
        sources, static = self._bindings(
            expected, names, config.edge_budget, policies, snapshots
        )
        sinks = self._result_sinks(sources, outputs)
        checkpoints = None
        if config.checkpointing:
            await self._create_root()
            checkpoints = ManagedCheckpointRuntime(self._root)
        runner = StreamingRunner(
            plan, sources, sinks, checkpoints, config=config, static_inputs=static
        )
        try:
            self._job = await runner.start_async()
        except StreamingRuntimeError as error:
            projected = _logical_distinct_error(error, names)
            if projected is error:
                raise
            raise projected from None
        self._waiter = asyncio.create_task(self._job.wait_async())
        self._waiter.add_done_callback(lambda _: self._ready.set())

    def _result_sinks(
        self,
        sources: Mapping[str, SourceBinding],
        outputs: Mapping[str, tuple[str, str]],
    ) -> dict[str, list[SinkBinding]]:
        if self._connector_sources or (
            sources
            and all(
                isinstance(binding.source, _ArrowSource) for binding in sources.values()
            )
        ):
            self._native_queue = _ArrowResultQueue(1)
        sinks: dict[str, list[SinkBinding]] = {}
        for name, _ in self._request.program.outputs:
            sink = (
                _QueueSink(name, self._queue, self._ready)
                if self._native_queue is None
                else _ArrowResultSink(self._native_queue, name)
            )
            sinks.setdefault(outputs[name][0], []).append(
                SinkBinding.ordinary(outputs[name][1], sink)
            )
        if self._native_queue is not None:
            self._native_queue.seal()
        return sinks

    def _bindings(
        self,
        expected: dict[str, TableExpr | Parameter],
        names: dict[str, tuple[str, ...]],
        budget: EdgeBudget,
        policies: Mapping[str, WatermarkPolicy],
        snapshots: frozenset[str],
    ) -> tuple[dict[str, SourceBinding], dict[str, Batch]]:
        sources: dict[str, SourceBinding] = {}
        static: dict[str, Batch] = {}
        for name, value in expected.items():
            data = self._request.inputs[name]
            ports = names.get(name, ())
            if not ports:
                errors.raise_compile(
                    f"stream.inputs.{name}",
                    errors.INVALID_LITERAL,
                    "unconsumed explicit input; remove it from Program.inputs",
                )
            if isinstance(value, Parameter):
                batch = _input_batch(data, value, f"stream.inputs.{name}")
                static.update((physical, batch) for physical in ports)
            elif not self._connector_sources:
                binding, adapter = _source_binding(
                    data,
                    (name, value),
                    budget,
                    policies.get(name),
                    complete_snapshot=name in snapshots,
                )
                if len(ports) != 1:
                    raise ValueError(
                        f"stream.inputs.{name}: expected one native ingress"
                    )
                sources[ports[0]] = binding
                if adapter is not None:
                    self._adapters.append(adapter)
        return sources, static

    async def _create_root(self) -> None:
        from calc_flow.symbolic.distinct import cache_policy
        from calc_flow.symbolic.order import cache_policy as order_cache_policy
        from calc_flow.symbolic.over import cache_policy as over_cache_policy

        if (
            over_cache_policy(self._request.program)
            or cache_policy(self._request.program)
            or order_cache_policy(self._request.program)
        ):
            # Native preflight must validate the binding before creating state.
            self._root = os.path.join(
                tempfile.gettempdir(), f"calc-flow-{uuid.uuid4().hex}"
            )
            return
        task = asyncio.create_task(
            asyncio.to_thread(tempfile.mkdtemp, prefix="calc-flow-")
        )
        try:
            self._root = await asyncio.shield(task)
        except asyncio.CancelledError:

            async def capture() -> None:
                self._root = await task

            await _finish_cleanup(capture())
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            await self.aclose()
        except BaseException:
            if exc is None:
                raise

    def __aiter__(self) -> AsyncIterator[T]:
        self._require_entered()
        return self

    def _require_entered(self) -> None:
        if self._job is None:
            raise RuntimeError("stream: enter with async with before iteration")

    async def __anext__(self) -> T:
        self._require_entered()
        if self._next_busy:
            raise RuntimeError("stream: concurrent iteration is not supported")
        if self._closed:
            raise StopAsyncIteration
        self._next_busy = True
        try:
            if self._native_queue is not None:
                name, table = await self._next_native_pair()
                return cast(
                    T, table if self._table_output else StreamOutput(name, table)
                )
            output = await self._next_output()
            return cast(T, output.table if self._table_output else output)
        except asyncio.CancelledError:
            await _finish_cleanup(self.aclose())
            raise
        finally:
            self._next_busy = False

    async def _next_output(self) -> StreamOutput:
        if self._waiter is None:
            raise RuntimeError("stream: enter with async with before iteration")
        if self._native_queue is not None:
            return await self._next_native_output()
        while self._queue.empty():
            if self._waiter.done():
                await self.aclose()
                raise StopAsyncIteration
            await self._ready.wait()
            self._ready.clear()
        return self._queue.get_nowait()

    async def _next_native_pair(self) -> tuple[str, pa.Table]:
        queue = cast(_ArrowResultQueue, self._native_queue)
        waiter = cast(asyncio.Task[JobOutcome], self._waiter)
        if isinstance(queue, _ArrowResultQueue):
            item = queue.try_next_table()
            if item is not None:
                return item
            if waiter.done():
                await self.aclose()
                raise StopAsyncIteration
            item = await queue.next_table_async()
            if item is None:
                await self.aclose()
                raise StopAsyncIteration
            return item
        output = queue.try_next()
        if output is not None:
            name, batch = output
            return name, batch.to_pyarrow()
        if waiter.done():
            await self.aclose()
            raise StopAsyncIteration
        output = await queue.next_async()
        if output is None:
            await self.aclose()
            raise StopAsyncIteration
        name, batch = output
        return name, batch.to_pyarrow()

    async def _next_native_output(self) -> StreamOutput:
        name, table = await self._next_native_pair()
        return StreamOutput(name, table)

    def _raise_failure(self, outcome: JobOutcome | None) -> None:
        if outcome is not None and outcome.state in ("failed", "recovery_required"):
            failure = next(
                (adapter.failure for adapter in self._adapters if adapter.failure), None
            )
            raise _outcome_error(outcome, failure)

    async def aclose(self) -> None:
        """Cancel live work and await source, task and temporary-state cleanup."""
        if self._closing is None:
            self._closed = True
            self._closing = asyncio.create_task(self._close())
        try:
            await asyncio.shield(self._closing)
        except asyncio.CancelledError:
            await _finish_cleanup(self._closing)
            raise

    async def _close(self) -> None:
        try:
            await self._stop_start()
        finally:
            try:
                outcome = await self._stop_job()
            finally:
                await self._close_sources()
        self._raise_failure(outcome)

    async def _stop_start(self) -> None:
        if self._starting is None:
            return
        if not self._starting.done():
            self._starting.cancel()
        # Context entry reports startup errors; close waits for its owned work.
        await asyncio.gather(self._starting, return_exceptions=True)
        # Failed task tracebacks can retain input bindings after close.
        self._starting = None

    async def _stop_job(self) -> JobOutcome | None:
        if self._job is None:
            return None
        if self._waiter is None:
            return await self._job.cancel_async()
        if not self._waiter.done():
            await self._job.cancel_async()
        return await self._waiter

    async def _close_sources(self) -> None:
        try:
            for adapter in self._adapters:
                await adapter.close()
        finally:
            try:
                if self._native_queue is not None:
                    await self._native_queue.close_async()
            finally:
                try:
                    if self._root is not None:
                        with suppress(FileNotFoundError):
                            await asyncio.to_thread(shutil.rmtree, self._root)
                finally:
                    self._request = replace(self._request, inputs={})
                    queue = getattr(self, "_queue", None)
                    if queue is not None:
                        while not queue.empty():
                            queue.get_nowait()


def _stream_program(request: _StreamRequest) -> StreamResults[StreamOutput]:
    if not isinstance(request.inputs, Mapping):
        raise TypeError("stream.inputs: expected a mapping by declared input name")
    return StreamResults(
        replace(
            request,
            inputs=_capture_stream_inputs(
                request.inputs,
                strict=request.portability is not None
                or request.program.update_semantics != "legacy_append",
            ),
            watermarks=_capture_watermarks(request.watermarks),
        ),
        table_output=False,
    )


def _stream_table(
    table: TableExpr,
    inputs: StreamInput | Mapping[str, StreamInput | TableData | NativeArray],
    runtime: Runtime | None,
    options: RunOptions | None,
    **streaming: Unpack[_StreamKeywords],
) -> StreamResults[pa.Table]:
    config, watermarks = _stream_controls(**streaming)
    selected = _run_options(options, "stream", "datafusion", "stream", "watermarks")
    program = Program("stream", engine="streaming", outputs={"result": table})
    mapped = _as_input_mapping(
        program, inputs, "stream: multiple or static inputs require a name mapping"
    )
    return StreamResults(
        _StreamRequest(
            program,
            _capture_stream_inputs(mapped),
            runtime,
            _legacy_option("stream", selected.stream, config),
            _capture_watermarks(
                _legacy_option("watermarks", selected.watermarks, watermarks)
            ),
            datafusion=selected.datafusion,
        ),
        table_output=True,
    )
