"""Immutable feature sets and reusable programs over expression declarations.

Programs own declarations and canonical fingerprints. Analysis, compilation,
project export and collection share the native runtime and existing lowering.
"""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from typing_extensions import Unpack

from calc_flow._compat import dataclass
from calc_flow.options import (
    RunOptions,
    _legacy_option,
    _run_options,
    _SessionKeywords,
    _stream_controls,
    _StreamKeywords,
)
from calc_flow.symbolic.domains import type_name
from calc_flow.symbolic.expr import ArrayExpr, ColumnExpr, Parameter, TableExpr
from calc_flow.symbolic.nodes import (
    _MAGIC,
    CSeq,
    CStr,
    Node,
    _text,
    _u64,
)
from calc_flow.symbolic.query_analysis import (
    AnalysisOptions,
    PortabilityRequest,
    UpdateSemantics,
    _segment,
)
from calc_flow.symbolic.types import CompileMode

if TYPE_CHECKING:
    import os

    import pyarrow as pa

    from calc_flow._native import ExecutionOptions, NativeArray, PreparedArrayGraph
    from calc_flow._native_array import ArrayExecutionOptions
    from calc_flow.compute import TableData
    from calc_flow.config import ProjectDocument
    from calc_flow.io import (
        NativeStreamSink,
        NativeStreamSource,
        ParquetSink,
        _BatchFileSource,
        _FiniteSource,
    )
    from calc_flow.options import DataFusionConfig
    from calc_flow.pipeline import BatchExecutionPlan, Runtime, StreamExecutionPlan
    from calc_flow.runtime import StreamingJob
    from calc_flow.session import StreamSession
    from calc_flow.stream import StreamInput, StreamOutput, StreamResults
    from calc_flow.symbolic.analyzer import AnalysisResult
    from calc_flow.symbolic.types import Field, LatePolicy

_PROGRAM_TAG = 0x21
_OMITTED = object()
_DEFAULT_RUNTIME: Runtime | None = None


def _engine_selection(engine: object, mode: object) -> Literal["sql", "streaming"]:
    if engine is _OMITTED and mode is _OMITTED:
        raise TypeError(
            "Program.mode: invalid_literal: provide exactly one of mode or engine"
        )
    if engine is not _OMITTED and mode is not _OMITTED:
        raise ValueError(
            "Program.mode: invalid_literal: mode and legacy engine "
            "cannot both be supplied"
        )
    field, value, allowed = (
        ("engine", engine, ("sql", "streaming"))
        if mode is _OMITTED
        else ("mode", mode, ("batch", "stream"))
    )
    return _checked_engine_value(field, value, allowed)


def _checked_engine_value(
    field: str, value: object, allowed: tuple[str, str]
) -> Literal["sql", "streaming"]:
    message = f"Program.{field}: invalid_literal: expected {allowed!r}"
    if type(value) is not str:
        raise TypeError(message)
    if value not in allowed:
        raise ValueError(message)
    return "sql" if value in ("sql", "batch") else "streaming"


def _check_schema_output_types(
    program: Program, runtime: Runtime, mode: CompileMode
) -> None:
    from calc_flow.symbolic.analyzer import _require_mode
    from calc_flow.symbolic.lower.program import _check_expression_capability
    from calc_flow.symbolic.query_analysis import _declaration_paths

    analyzer, _ = _check_expression_capability(program, runtime, _require_mode(mode))
    for name, value in program.outputs:
        path = _segment("outputs", name)
        fields = analyzer.table(value._node, path).schema
        _check_schema_fields(fields, path)
    paths, nodes, _ = _declaration_paths(program)
    for digest, node in nodes.items():
        if node.op.name in {"aggregate", "sql", "snapshot_sql", "aligned_snapshot_sql"}:
            _check_schema_fields(
                analyzer.table(node, paths[digest]).schema, paths[digest]
            )


def _check_schema_fields(fields: Sequence[Field], path: str) -> None:
    from calc_flow.errors import CompileError
    from calc_flow.symbolic.types import check_table_field_type

    for index, field in enumerate(fields):
        try:
            check_table_field_type(field.data_type, f"{path}.schema[{index}].data_type")
        except ValueError as error:
            raise CompileError(str(error)) from error


_STREAM_ONLY_OPS = frozenset(
    {
        "snapshot_sql",
        "aligned_snapshot_sql",
        "late_output",
        "late_rows",
    }
)


def _validate_engine_node(
    engine: Literal["sql", "streaming"], node: Node, path: str
) -> None:
    if any(
        child.op.name in {"snapshot_sql", "aligned_snapshot_sql"} for child in node.args
    ):
        raise ValueError(
            f"{path}: unsupported_mode: snapshot_sql outputs must connect "
            "directly to sinks"
        )
    if engine == "streaming":
        if node.op.name == "sql":
            _validate_stream_sql(node, path)
        if node.op.name == "array_ta_output":
            raise ValueError(
                f"{path}: unsupported_mode: TA array declarations require "
                "a batch program"
            )
    if engine == "sql" and node.op.name in _STREAM_ONLY_OPS:
        raise ValueError(
            f"{path}: unsupported_mode: {node.op.name} requires the streaming engine"
        )


def _validate_stream_sql(node: Node, path: str) -> None:
    from calc_flow.symbolic.asof_sql import native_plan as asof_plan
    from calc_flow.symbolic.inner_join_sql import native_plan

    if native_plan(node) is not None or asof_plan(node) is not None:
        return
    aliases = node.attr("aliases")
    if isinstance(aliases, CSeq) and len(aliases.items) != 1:
        from calc_flow.symbolic.union import has_late_input, sql_queries

        if has_late_input(node):
            raise ValueError(
                f"{path}: unsupported_mode: late output requires single-input SQL"
            )
        if sql_queries(node) is None:
            raise ValueError(
                f"{path}: unsupported_mode: streaming SQL accepts one table alias "
                "or the exact-schema UNION ALL subset"
            )


def _validate_engine_outputs(
    engine: Literal["sql", "streaming"],
    outputs: tuple[tuple[str, TableExpr | ArrayExpr], ...],
) -> None:
    """Reject graph shapes whose engine incompatibility is known at declaration."""

    visited: set[str] = set()

    def visit(node: Node, path: str) -> None:
        if node.digest in visited:
            return
        visited.add(node.digest)
        _validate_engine_node(engine, node, path)
        for child in node.args:
            visit(child, path)

    for name, value in outputs:
        visit(value._node, f"outputs.{name}")


@dataclass(frozen=True, slots=True, eq=False, init=False)
class FeatureSet:
    """An ordered immutable set of uniquely named column expressions."""

    _features: tuple[tuple[str, ColumnExpr], ...]

    def __init__(
        self,
        features: Sequence[tuple[str, ColumnExpr]] = (),
        /,
    ) -> None:
        copied: list[tuple[str, ColumnExpr]] = []
        seen: set[str] = set()
        for index, item in enumerate(features):
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    f"features[{index}]: must be a (name, ColumnExpr) pair; got"
                    f" {type_name(item)}"
                )
            name, value = item
            if type(name) is not str:
                raise TypeError(
                    f"features[{index}].name: must be a string; got {type_name(name)}"
                )
            if not isinstance(value, ColumnExpr):
                raise TypeError(
                    f"features[{index}].value: must be a ColumnExpr; got"
                    f" {type_name(value)}"
                )
            if name in seen:
                raise ValueError(
                    f"features[{index}].name: duplicate_name: duplicate feature"
                    f" name {name!r}"
                )
            seen.add(name)
            copied.append((name, value))
        object.__setattr__(self, "_features", tuple(copied))

    @property
    def features(self) -> tuple[tuple[str, ColumnExpr], ...]:
        """The declared features in declaration order."""

        return self._features

    def with_feature(self, name: str, value: ColumnExpr, /) -> FeatureSet:
        """Return a new feature set with one feature appended."""

        return FeatureSet((*self._features, (name, value)))


def _node_name(node: Node, /) -> str:
    value = node.attr("name")
    if isinstance(value, CStr):
        return value.value
    raise TypeError("declaration node is missing its name attribute")


def _collect_program_nodes(
    inputs: tuple[TableExpr | ArrayExpr | Parameter[object], ...],
    outputs: tuple[tuple[str, TableExpr | ArrayExpr], ...],
    /,
) -> dict[str, tuple[bytes, Node]]:
    """Return every unique node reachable from a declared input or output."""

    nodes: dict[str, tuple[bytes, Node]] = {}

    def visit(node: Node) -> None:
        existing = nodes.get(node.digest)
        if existing is not None:
            if existing[0] != node.node_bytes:
                raise ValueError(
                    "Program.fingerprint: unresolved_type: digest collision for"
                    f" node {node.op.name}@{node.op.version}"
                )
            return
        nodes[node.digest] = (node.node_bytes, node)
        for child in node.args:
            visit(child)

    for value in inputs:
        visit(value._node)
    for _, value in outputs:
        visit(value._node)
    return nodes


def _program_fingerprint(
    name: str,
    inputs: tuple[TableExpr | ArrayExpr | Parameter[object], ...],
    outputs: tuple[tuple[str, TableExpr | ArrayExpr], ...],
    /,
) -> str:
    """Compute the frozen v1 program fingerprint over the declaration graph."""

    nodes = _collect_program_nodes(inputs, outputs)
    edges = _program_edges(nodes)
    node_records = sorted(
        ((bytes.fromhex(digest), record) for digest, record in nodes.items()),
        key=lambda item: item[0],
    )
    body = (
        bytes((_PROGRAM_TAG,))
        + _text(name)
        + _u64(len(inputs))
        + b"".join(_input_records(inputs))
        + _u64(len(outputs))
        + b"".join(
            _text(output_name) + bytes.fromhex(value._node.digest)
            for output_name, value in outputs
        )
        + _u64(len(node_records))
        + b"".join(
            digest + _u64(len(record[0])) + record[0] for digest, record in node_records
        )
        + _u64(len(edges))
        + b"".join(parent + _u64(index) + child for parent, index, child in edges)
    )
    return hashlib.sha256(_MAGIC + b"\x02" + _u64(len(body)) + body).hexdigest()


def _program_edges(
    nodes: dict[str, tuple[bytes, Node]],
    /,
) -> list[tuple[bytes, int, bytes]]:
    edges: list[tuple[bytes, int, bytes]] = []
    for _, node in nodes.values():
        for index, child in enumerate(node.args):
            edges.append(
                (
                    bytes.fromhex(node.digest),
                    index,
                    bytes.fromhex(child.digest),
                )
            )
    edges.sort()
    return edges


def _input_records(
    inputs: tuple[TableExpr | ArrayExpr | Parameter[object], ...],
    /,
) -> list[bytes]:
    return [
        _text(_node_name(value._node)) + bytes.fromhex(value._node.digest)
        for value in inputs
    ]


def _input_declaration(
    value: object, index: int
) -> TableExpr | ArrayExpr | Parameter[object]:
    if not isinstance(value, (TableExpr, ArrayExpr, Parameter)):
        raise TypeError(
            f"Program.inputs[{index}]: expected TableExpr | ArrayExpr | "
            f"Parameter[object]; got {type_name(value)}"
        )
    if isinstance(value, ArrayExpr) and value._node.op.name != "array_input":
        from calc_flow.symbolic.native_arrays import is_native_array

        error = ValueError if is_native_array(value._node) else TypeError
        raise error(
            f"Program.inputs[{index}]: ArrayExpr inputs must be "
            "declared array_input values"
        )
    if value._node.op.name not in ("table_input", "array_input", "parameter"):
        raise ValueError(
            f"Program.inputs[{index}]: invalid_literal: program inputs"
            " must be declared table_input, array_input or parameter values; got"
            f" {value._node.op.name}"
        )
    return value


def _validated_inputs(
    inputs: Sequence[TableExpr | ArrayExpr | Parameter[object]], /
) -> tuple[TableExpr | ArrayExpr | Parameter[object], ...]:
    declared: dict[str, str] = {}
    copied: list[TableExpr | ArrayExpr | Parameter[object]] = []
    for index, candidate in enumerate(inputs):
        value = _input_declaration(candidate, index)
        input_name = _node_name(value._node)
        root = "static_inputs" if isinstance(value, Parameter) else "inputs"
        if input_name in declared:
            raise ValueError(
                f"{root}.{input_name}: duplicate_name: duplicate input name"
                f" {input_name!r}"
            )
        declared[input_name] = root
        copied.append(value)
    return tuple(copied)


def _discovered_inputs(
    outputs: tuple[tuple[str, TableExpr | ArrayExpr], ...], /
) -> tuple[TableExpr | ArrayExpr | Parameter[object], ...]:
    visited: set[bytes] = set()
    roots: list[TableExpr | ArrayExpr | Parameter[object]] = []

    def visit(node: Node) -> None:
        if node.node_bytes in visited:
            return
        visited.add(node.node_bytes)
        if node.op.name == "table_input":
            roots.append(TableExpr(node))
        elif node.op.name == "array_input":
            roots.append(ArrayExpr(node))
        elif node.op.name == "parameter":
            roots.append(Parameter(node))
        for child in node.args:
            visit(child)

    for _, value in outputs:
        visit(value._node)
    return _validated_inputs(roots)


def _validated_output(index: int, item: object, /) -> tuple[str, TableExpr | ArrayExpr]:
    if not isinstance(item, tuple) or len(item) != 2:
        raise TypeError(
            f"Program.outputs[{index}]: must be a (name, TableExpr |"
            f" ArrayExpr) pair; got {type_name(item)}"
        )
    output_name, value = item
    if type(output_name) is not str:
        raise TypeError(
            f"Program.outputs[{index}].name: must be a string; got"
            f" {type_name(output_name)}"
        )
    if not output_name:
        raise ValueError(
            f"Program.outputs[{index}].name: invalid_literal: must be a"
            " non-empty string"
        )
    if not isinstance(value, (TableExpr, ArrayExpr)):
        raise TypeError(
            f"Program.outputs[{index}].value: expected TableExpr |"
            f" ArrayExpr; got {type_name(value)}"
        )
    return output_name, value


def _validated_outputs(
    outputs: Mapping[str, TableExpr | ArrayExpr]
    | Sequence[tuple[str, TableExpr | ArrayExpr]],
    /,
) -> tuple[tuple[str, TableExpr | ArrayExpr], ...]:
    copied: list[tuple[str, TableExpr | ArrayExpr]] = []
    names: set[str] = set()
    entries = outputs.items() if isinstance(outputs, Mapping) else outputs
    for index, item in enumerate(entries):
        output_name, value = _validated_output(index, item)
        if output_name in names:
            raise ValueError(
                f"outputs.{output_name}: duplicate_name: duplicate output"
                f" name {output_name!r}"
            )
        names.add(output_name)
        copied.append((output_name, value))
    return tuple(copied)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Program:
    """An immutable program with its engine chosen before compilation."""

    _name: str
    _inputs: tuple[TableExpr | ArrayExpr | Parameter[object], ...]
    _outputs: tuple[tuple[str, TableExpr | ArrayExpr], ...]
    _fingerprint: str
    _engine: Literal["sql", "streaming"]
    _inputs_inferred: bool
    _update_semantics: UpdateSemantics

    @overload
    def __init__(
        self,
        name: str,
        /,
        *,
        mode: CompileMode,
        inputs: Sequence[TableExpr | ArrayExpr | Parameter[object]] | None = None,
        outputs: Mapping[str, TableExpr | ArrayExpr]
        | Sequence[tuple[str, TableExpr | ArrayExpr]] = (),
    ) -> None: ...

    @overload
    def __init__(
        self,
        name: str,
        /,
        *,
        engine: Literal["sql", "streaming"],
        inputs: Sequence[TableExpr | ArrayExpr | Parameter[object]] | None = None,
        outputs: Mapping[str, TableExpr | ArrayExpr]
        | Sequence[tuple[str, TableExpr | ArrayExpr]] = (),
    ) -> None: ...

    def __init__(
        self,
        name: str,
        /,
        *,
        engine: object = _OMITTED,
        mode: object = _OMITTED,
        inputs: Sequence[TableExpr | ArrayExpr | Parameter[object]] | None = None,
        outputs: Mapping[str, TableExpr | ArrayExpr]
        | Sequence[tuple[str, TableExpr | ArrayExpr]] = (),
    ) -> None:
        if type(name) is not str:
            raise TypeError(f"Program.name must be a string; got {type_name(name)}")
        if not name:
            raise ValueError(
                "Program.name: invalid_literal: must be a non-empty string"
            )
        engine = _engine_selection(engine, mode)
        copied_outputs = _validated_outputs(outputs)
        _validate_engine_outputs(engine, copied_outputs)
        copied_inputs = (
            _discovered_inputs(copied_outputs)
            if inputs is None
            else _validated_inputs(inputs)
        )
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_inputs", copied_inputs)
        object.__setattr__(self, "_outputs", copied_outputs)
        object.__setattr__(self, "_engine", engine)
        object.__setattr__(self, "_inputs_inferred", inputs is None)
        object.__setattr__(self, "_update_semantics", "legacy_append")
        object.__setattr__(
            self,
            "_fingerprint",
            _program_fingerprint(name, copied_inputs, copied_outputs),
        )

    @property
    def name(self) -> str:
        """The declared program name."""

        return self._name

    @property
    def inputs(self) -> tuple[TableExpr | ArrayExpr | Parameter[object], ...]:
        """The declared inputs in declaration order."""

        return self._inputs

    @property
    def outputs(self) -> tuple[tuple[str, TableExpr | ArrayExpr], ...]:
        """The declared outputs in declaration order."""

        return self._outputs

    @property
    def fingerprint(self) -> str:
        """The runtime-independent v1 program fingerprint."""

        return self._fingerprint

    @property
    def engine(self) -> Literal["sql", "streaming"]:
        """The immutable engine selected when this program was constructed."""

        return self._engine

    @property
    def mode(self) -> CompileMode:
        """The immutable execution lifecycle, independent of frontend syntax."""
        return "batch" if self._engine == "sql" else "stream"

    @property
    def update_semantics(self) -> UpdateSemantics:
        """How complete relation events are interpreted by this declaration."""
        return self._update_semantics

    def with_update_semantics(self, semantics: UpdateSemantics, /) -> Program:
        """Copy the update interpretation without planning or reading data."""
        if type(semantics) is not str:
            raise TypeError("Program.update_semantics: expected a string")
        if semantics not in ("legacy_append", "latest_relation"):
            raise ValueError("Program.update_semantics: invalid_literal: unknown value")
        candidate = Program(
            self._name,
            engine=self._engine,
            inputs=None if self._inputs_inferred else self._inputs,
            outputs=self._outputs,
        )
        object.__setattr__(candidate, "_update_semantics", semantics)
        if semantics == "latest_relation":
            identity = b"program-update-semantics-v1\0" + bytes.fromhex(
                candidate.fingerprint
            )
            object.__setattr__(
                candidate, "_fingerprint", hashlib.sha256(identity).hexdigest()
            )
        return candidate

    def for_mode(self, mode: CompileMode, /) -> Program:
        """Copy declarations into a fresh wrapper and validate the target mode."""
        return Program(
            self._name,
            mode=mode,
            inputs=None if self._inputs_inferred else self._inputs,
            outputs=self._outputs,
        ).with_update_semantics(self._update_semantics)

    def with_input(
        self, value: TableExpr | ArrayExpr | Parameter[object], /
    ) -> Program:
        """Return a new program with one declared input appended."""

        return Program(
            self._name,
            engine=self._engine,
            inputs=(*self._inputs, value),
            outputs=self._outputs,
        ).with_update_semantics(self._update_semantics)

    def _require_engine(self, engine: Literal["sql", "streaming"], /) -> None:
        if self._engine != engine:
            raise RuntimeError(
                f"Program engine is {self._engine!r}; cannot use {engine!r}"
            )

    def execute(
        self,
        inputs: Mapping[str, StreamInput | TableData | NativeArray | _FiniteSource],
        /,
        *,
        runtime: Runtime | None = None,
        options: ExecutionOptions | RunOptions | None = None,
        portability: PortabilityRequest | None = None,
        **streaming: Unpack[_StreamKeywords],
    ) -> dict[str, pa.Table] | StreamResults[StreamOutput]:
        """Execute through the selected engine.

        SQL returns named Arrow tables immediately. Streaming returns owned
        named events; consume it with ``async with`` and ``async for``.
        Streaming accepts ``config`` and ``watermarks`` keyword controls.
        """

        config, watermarks = _stream_controls(**streaming)
        if self._engine == "sql":
            if config is not None:
                raise ValueError("execute.config is available for the streaming engine")
            if watermarks is not None:
                raise ValueError(
                    "execute.watermarks is available for the streaming engine"
                )
            return self.collect(
                cast("Mapping[str, TableData | NativeArray | _FiniteSource]", inputs),
                runtime=runtime,
                options=options,
                portability=portability,
            )
        if self._engine == "streaming":
            if options is not None and not isinstance(options, RunOptions):
                raise ValueError("execute.options is available for the sql engine")
            return self.stream(
                inputs,
                runtime=runtime,
                config=config,
                watermarks=watermarks,
                portability=portability,
                **({"options": options} if options is not None else {}),
            )
        raise RuntimeError(f"Program has unsupported engine {self._engine!r}")

    def stream(
        self,
        inputs: Mapping[str, StreamInput | TableData | NativeArray],
        /,
        *,
        runtime: Runtime | None = None,
        options: RunOptions | None = None,
        portability: PortabilityRequest | None = None,
        **streaming: Unpack[_StreamKeywords],
    ) -> StreamResults[StreamOutput]:
        """Yield named output events from one owned native streaming job.

        Watermark policies use logical input names. Ordered event-time iterables
        advance safe watermarks by default; explicit policies support disorder or
        iterable-provided watermarks without changing SourceBinding policies.
        """
        self._require_engine("streaming")
        from calc_flow.stream import _stream_program, _StreamRequest

        config, watermarks = _stream_controls(**streaming)
        selected = _run_options(
            options, "stream", "datafusion", "stream", "watermarks", "portability"
        )
        return _stream_program(
            _StreamRequest(
                self,
                inputs,
                runtime,
                _legacy_option("stream", selected.stream, config),
                _legacy_option("watermarks", selected.watermarks, watermarks),
                _legacy_option("portability", selected.portability, portability),
                selected.datafusion,
            )
        )

    def start_stream_async(
        self,
        sources: Mapping[str, NativeStreamSource],
        sinks: Mapping[str, NativeStreamSink],
        /,
        *,
        checkpoint_directory: str | os.PathLike[str],
        runtime: Runtime | None = None,
    ) -> Awaitable[StreamingJob]:
        """Start one managed job with native sources and external sinks.

        Bind both maps by declaration name. The returned job owns the
        connectors. Await its completion, shutdown, or cancellation.
        """
        self._require_engine("streaming")
        from calc_flow._stream_io import _start_stream_async

        return _start_stream_async(
            self, _selected_runtime(runtime), sources, sinks, checkpoint_directory
        )

    def session(
        self,
        *,
        runtime: Runtime | None = None,
        options: RunOptions | None = None,
        **streaming: Unpack[_SessionKeywords],
    ) -> StreamSession[dict[str, pa.Table]]:
        """Compile a streaming program into a synchronous push session.

        Pushes take a mapping with the one dynamic input; results map every
        declared output name to a ``pa.Table``, empty tables included.
        Watermark policies follow ``TableExpr.session``. Native admission
        errors name physical node IDs.
        """
        self._require_engine("streaming")
        from calc_flow.session import _open_session

        return cast(
            "StreamSession[dict[str, pa.Table]]",
            _open_session(
                self,
                runtime,
                options,
                table_output=False,
                **streaming,
            ),
        )

    def output(self, name: str, value: TableExpr | ArrayExpr, /) -> Program:
        """Return a new program with one declared output appended."""

        return Program(
            self._name,
            engine=self._engine,
            inputs=None if self._inputs_inferred else self._inputs,
            outputs=(*self._outputs, (name, value)),
        ).with_update_semantics(self._update_semantics)

    def analyze(
        self,
        runtime: Runtime | None = None,
        /,
        *,
        mode: CompileMode | None = None,
        options: AnalysisOptions | None = None,
    ) -> AnalysisResult:
        """Analyze using the selected mode or an explicit diagnostic mode."""

        from calc_flow.symbolic.analyzer import analyze_program

        selected = _selected_runtime(runtime)
        with selected._registration_lock:
            return analyze_program(self, selected, self._analysis_mode(mode), options)

    def collect_schema(
        self,
        runtime: Runtime | None = None,
        /,
        *,
        mode: CompileMode | None = None,
    ) -> dict[str, pa.Schema]:
        """Plan exact named table schemas without reading data or starting jobs."""
        from calc_flow.compute import _require_blocking
        from calc_flow.symbolic import errors
        from calc_flow.symbolic.lower import lower_program_document
        from calc_flow.symbolic.lower.schema import infer_document_schemas

        _require_blocking("collect_schema")
        for name, value in self._outputs:
            if not isinstance(value, TableExpr):
                errors.raise_compile(
                    f"{_segment('outputs', name)}.schema",
                    "unsupported_type",
                    "collect_schema requires table outputs",
                )
        if not self._outputs:
            errors.raise_compile(
                "outputs", "unresolved_type", "at least one output is required"
            )
        selected = _selected_runtime(runtime)
        with selected._registration_lock:
            selected_mode = self._analysis_mode(mode)
            _check_schema_output_types(self, selected, selected_mode)
            document = lower_program_document(self, selected, selected_mode)
            schemas = infer_document_schemas(document, selected)
            return {name: schemas[name] for name, _ in self._outputs}

    def explain(
        self,
        runtime: Runtime | None = None,
        /,
        *,
        mode: CompileMode | None = None,
        options: AnalysisOptions | None = None,
    ) -> str:
        """Render deterministic query facts and comparison premises."""
        from calc_flow.symbolic.analyzer import explain_program

        selected = _selected_runtime(runtime)
        with selected._registration_lock:
            return explain_program(self, selected, self._analysis_mode(mode), options)

    def _analysis_mode(self, mode: CompileMode | None, /) -> CompileMode:
        return (
            ("batch" if self._engine == "sql" else "stream") if mode is None else mode
        )

    def _selected_mode(self, mode: CompileMode | None, /) -> CompileMode:
        selected = "batch" if self._engine == "sql" else "stream"
        if mode is not None and mode != selected:
            raise ValueError(
                f"Program engine {self._engine!r} requires mode {selected!r}"
            )
        return selected

    def compile_batch(
        self,
        runtime: Runtime | None = None,
        /,
        *,
        options: RunOptions | None = None,
        portability: PortabilityRequest | None = None,
    ) -> BatchExecutionPlan:
        """Lower this program to a strict project-v3 batch execution plan.

        Compilation is declaration processing only: it captures one immutable
        capability snapshot, lowers one strict project-v3 document, and invokes
        the Rust graph compiler for final validation. No data, source, sink,
        or runner is accepted.
        """
        self._require_engine("sql")

        from calc_flow.symbolic.lower import compile_program_batch
        from calc_flow.symbolic.lower.program import _require_runtime
        from calc_flow.symbolic.query_analysis import _gate

        selected = (
            _require_runtime(runtime, "compile_batch")
            if runtime is not None
            else _selected_runtime(None)
        )
        controls = _run_options(options, "compile_batch", "datafusion", "portability")
        with selected._registration_lock:
            _gate(
                self,
                selected,
                _legacy_option("portability", controls.portability, portability),
            )
            return compile_program_batch(self, selected, datafusion=controls.datafusion)

    def compile_stream(
        self,
        runtime: Runtime | None = None,
        /,
        *,
        options: RunOptions | None = None,
        allowed_lateness_micros: int = 0,
        late_policy: LatePolicy = "error",
        portability: PortabilityRequest | None = None,
    ) -> StreamExecutionPlan:
        """Lower this program to a strict project-v3 continuous plan.

        The lateness arguments configure unmarked rolling/cross-section stages;
        with_late_output declarations retain their local policy and lateness.
        DISTINCT windows retain the policy in their local DistinctSpec. Global
        lateness options require an independent unmarked temporal consumer.
        Row-local-only programs accept the same compile signature but have no
        stateful late-row surface.
        """
        self._require_engine("streaming")

        from calc_flow.symbolic.lower import compile_program_stream
        from calc_flow.symbolic.lower.program import _require_runtime
        from calc_flow.symbolic.query_analysis import _gate

        selected = (
            _require_runtime(runtime, "compile_stream")
            if runtime is not None
            else _selected_runtime(None)
        )
        controls = _run_options(options, "compile_stream", "datafusion", "portability")
        with selected._registration_lock:
            _gate(
                self,
                selected,
                _legacy_option("portability", controls.portability, portability),
            )
            return compile_program_stream(
                self,
                selected,
                allowed_lateness_micros,
                late_policy,
                datafusion=controls.datafusion,
            )

    def prepare_arrays(
        self,
        *,
        runtime: Runtime,
        array_options: ArrayExecutionOptions | None = None,
    ) -> PreparedArrayGraph:
        """Compile a reusable graph over named native array inputs and outputs."""
        self._require_engine("sql")
        from calc_flow.symbolic.prepared_arrays import prepare_array_graph

        return prepare_array_graph(self, runtime, array_options)

    def collect_arrays(
        self,
        inputs: Mapping[str, NativeArray],
        /,
        *,
        runtime: Runtime,
        array_options: ArrayExecutionOptions | None = None,
    ) -> dict[str, NativeArray]:
        """Compute finite native array results using the declared output names."""
        from calc_flow.compute import _require_blocking

        _require_blocking("collect_arrays")
        return self.prepare_arrays(runtime=runtime, array_options=array_options).run(
            inputs
        )

    def collect(
        self,
        inputs: Mapping[str, TableData | NativeArray | _FiniteSource],
        /,
        *,
        runtime: Runtime | None = None,
        options: ExecutionOptions | RunOptions | None = None,
        portability: PortabilityRequest | None = None,
    ) -> dict[str, pa.Table]:
        """Execute a fresh plan and return Arrow tables by declaration name."""
        self._require_engine("sql")
        from calc_flow.compute import _collect, _require_blocking
        from calc_flow.io import _has_finite_source

        if _has_finite_source(inputs):
            import asyncio

            _require_blocking("collect")

            async def collect() -> dict[str, pa.Table]:
                return await self.collect_async(
                    inputs, runtime=runtime, options=options, portability=portability
                )

            return asyncio.run(collect())
        return _collect(
            self,
            cast("Mapping[str, TableData | NativeArray]", inputs),
            runtime,
            options,
            portability=portability,
        )

    def collect_async(
        self,
        inputs: Mapping[str, TableData | NativeArray | _FiniteSource],
        /,
        *,
        runtime: Runtime | None = None,
        options: ExecutionOptions | RunOptions | None = None,
        portability: PortabilityRequest | None = None,
    ) -> Awaitable[dict[str, pa.Table]]:
        """Copy input mappings, capture Batch references and await execution.

        Arrow buffers are shared; keep their underlying storage read-only until
        execution completes.
        """
        self._require_engine("sql")
        from calc_flow.compute import _collect_async
        from calc_flow.io import _collect_finite_async, _has_finite_source

        if _has_finite_source(inputs):
            return _collect_finite_async(
                self,
                cast("Mapping[str, _FiniteSource]", inputs),
                runtime,
                options,
                portability,
            )
        return _collect_async(
            self,
            cast("Mapping[str, TableData | NativeArray]", inputs),
            runtime,
            options,
            portability,
        )

    def write_async(  # noqa: PLR0913 — preserve independent execution keywords
        self,
        sources: Mapping[str, _BatchFileSource],
        sinks: Mapping[str, ParquetSink],
        /,
        *,
        operation_id: str,
        runtime: Runtime | None = None,
        options: ExecutionOptions | RunOptions | None = None,
        portability: PortabilityRequest | None = None,
    ) -> Awaitable[dict[str, object]]:
        """Publish one finite connector output and return its receipt.

        Save the operation ID before calling so the compiled project can verify
        the publication after a retry or restart.
        """
        self._require_engine("sql")
        from calc_flow.io import _write_parquet_async

        return _write_parquet_async(
            self, (sources, sinks), operation_id, runtime, (options, portability)
        )

    def to_project(  # noqa: PLR0913 — preserve the stream export keywords
        self,
        runtime: Runtime | None = None,
        /,
        *,
        mode: CompileMode | None = None,
        options: ExecutionOptions | RunOptions | None = None,
        allowed_lateness_micros: int = 0,
        late_policy: LatePolicy = "error",
        sources: Mapping[str, _FiniteSource | NativeStreamSource] | None = None,
        sinks: Mapping[str, ParquetSink | NativeStreamSink] | None = None,
        checkpoint_directory: str | os.PathLike[str] | None = None,
    ) -> ProjectDocument:
        """Export a strict native project; logical aliases stay in Python.

        Global lateness options configure unmarked rolling/cross-section stages;
        each DISTINCT window preserves its local persistent late policy.
        Supply connector bindings by declaration name and a checkpoint directory
        for a managed stream project. For finite verification, reuse the
        same options as write_async. Only the DataFusion plan settings are
        persisted. Execution limits apply to individual calls.
        """
        from calc_flow.config import ProjectDocument
        from calc_flow.symbolic.lower import lower_program_document

        selected_mode = self._selected_mode(mode)
        selected_runtime = _selected_runtime(runtime)
        from calc_flow.compute import _collect_options
        from calc_flow.symbolic.query_analysis import _gate

        if options is not None and selected_mode != "batch":
            raise ValueError("to_project options require a batch declaration")
        _, datafusion, portability = _collect_options(options, None, "to_project")
        with selected_runtime._registration_lock:
            if portability is not None:
                _gate(self, selected_runtime, portability)
            if sources is not None or sinks is not None:
                return ProjectDocument.model_validate(
                    _connector_project_document(
                        self,
                        selected_runtime,
                        selected_mode,
                        (sources, sinks),
                        (checkpoint_directory, allowed_lateness_micros, late_policy),
                        datafusion,
                    )
                )
            if checkpoint_directory is not None:
                raise ValueError(
                    "checkpoint_directory requires stream connector bindings"
                )
            return ProjectDocument.model_validate(
                lower_program_document(
                    self,
                    selected_runtime,
                    selected_mode,
                    allowed_lateness_micros=allowed_lateness_micros,
                    late_policy=late_policy,
                    datafusion=datafusion,
                )
            )


def _connector_project_document(  # noqa: PLR0913
    program: Program,
    runtime: Runtime,
    mode: CompileMode,
    connectors: tuple[
        Mapping[str, _FiniteSource | NativeStreamSource] | None,
        Mapping[str, ParquetSink | NativeStreamSink] | None,
    ],
    stream_options: tuple[str | os.PathLike[str] | None, int, LatePolicy],
    datafusion: DataFusionConfig | None,
) -> dict[str, Any]:
    sources, sinks = connectors
    checkpoint_directory, allowed_lateness_micros, late_policy = stream_options
    if mode == "stream":
        if sources is None or sinks is None or checkpoint_directory is None:
            raise ValueError(
                "stream connector export requires sources, sinks, "
                "and checkpoint_directory"
            )
        from calc_flow._stream_io import _stream_connector_document

        return _stream_connector_document(
            program,
            runtime,
            (
                cast("Mapping[str, NativeStreamSource]", sources),
                cast("Mapping[str, NativeStreamSink]", sinks),
            ),
            checkpoint_directory,
            (allowed_lateness_micros, late_policy),
        )
    if checkpoint_directory is not None:
        raise ValueError("checkpoint_directory requires stream connector bindings")
    if (allowed_lateness_micros, late_policy) != (0, "error"):
        raise ValueError("to_project lateness options require a streaming declaration")
    return _batch_connector_project_document(
        program,
        runtime,
        cast("Mapping[str, _FiniteSource] | None", sources),
        cast("Mapping[str, ParquetSink] | None", sinks),
        datafusion,
    )


def _batch_connector_project_document(
    program: Program,
    runtime: Runtime,
    sources: Mapping[str, _FiniteSource] | None,
    sinks: Mapping[str, ParquetSink] | None,
    datafusion: DataFusionConfig | None,
) -> dict[str, object]:
    from calc_flow.io import _bound_document

    project, _ = _bound_document(
        program,
        runtime,
        {} if sources is None else dict(sources),
        None if sinks is None else dict(sinks),
        datafusion=datafusion,
    )
    return project


def _selected_runtime(runtime: Runtime | None, /) -> Runtime:
    from calc_flow.pipeline import Runtime

    if runtime is not None and not isinstance(runtime, Runtime):
        raise TypeError("expected a calc_flow Runtime or None")
    if runtime is not None:
        return runtime
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None:
        _DEFAULT_RUNTIME = Runtime()
    return _DEFAULT_RUNTIME
