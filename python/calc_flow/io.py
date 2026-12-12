"""Data-only declarations for native connector bindings."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Mapping
from dataclasses import asdict
from typing import TYPE_CHECKING, Union

from calc_flow._compat import dataclass
from calc_flow._stream_io import (
    NativeStreamSink,
    NativeStreamSource,
    stream_sink,
    stream_source,
)
from calc_flow.symbolic.types import require_positive_int

if TYPE_CHECKING:
    import pyarrow as pa

    from calc_flow._native import ExecutionOptions
    from calc_flow.options import DataFusionConfig, RunOptions
    from calc_flow.pipeline import BatchConnectorPlan, Runtime
    from calc_flow.symbolic.program import Program
    from calc_flow.symbolic.query_analysis import PortabilityRequest

__all__ = [
    "CsvSource",
    "IpcSource",
    "NativeStreamSink",
    "NativeStreamSource",
    "NdjsonSource",
    "ParquetSink",
    "ParquetSource",
    "csv_source",
    "ipc_source",
    "ndjson_source",
    "parquet_sink",
    "parquet_source",
    "stream_sink",
    "stream_source",
]


@dataclass(frozen=True, slots=True)
class ParquetSource:
    """An ordered local Parquet file or directory snapshot.

    The bound table declaration provides the exact Arrow schema.
    """

    path: str
    max_batch_rows: int | None = None
    max_batch_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _path(self.path))
        _check_limits(
            "ParquetSource",
            max_batch_rows=self.max_batch_rows,
            max_batch_bytes=self.max_batch_bytes,
        )


@dataclass(frozen=True, slots=True)
class CsvSource:
    """An ordered local CSV file or directory with a declared table schema."""

    path: str
    header: bool = True
    max_batch_rows: int | None = None
    max_batch_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _path(self.path))
        if type(self.header) is not bool:
            raise TypeError("CsvSource.header must be a bool")
        _check_limits(
            "CsvSource",
            max_batch_rows=self.max_batch_rows,
            max_batch_bytes=self.max_batch_bytes,
        )


@dataclass(frozen=True, slots=True)
class IpcSource:
    """An ordered local Arrow IPC file or directory with an exact Arrow schema."""

    path: str
    max_batch_rows: int | None = None
    max_batch_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _path(self.path))
        _check_limits(
            "IpcSource",
            max_batch_rows=self.max_batch_rows,
            max_batch_bytes=self.max_batch_bytes,
        )


@dataclass(frozen=True, slots=True)
class NdjsonSource:
    """An ordered local newline-delimited JSON file or directory snapshot."""

    path: str
    max_batch_rows: int | None = None
    max_batch_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _path(self.path))
        _check_limits(
            "NdjsonSource",
            max_batch_rows=self.max_batch_rows,
            max_batch_bytes=self.max_batch_bytes,
        )


_BatchFileSource = Union[CsvSource, IpcSource, NdjsonSource, ParquetSource]
_FILE_SOURCE_TYPES = (CsvSource, IpcSource, NdjsonSource, ParquetSource)


@dataclass(frozen=True, slots=True)
class ParquetSink:
    """A local Parquet target published after its writer closes."""

    path: str
    max_row_group_rows: int | None = None
    max_row_group_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _path(self.path))
        _check_limits(
            "ParquetSink",
            max_row_group_rows=self.max_row_group_rows,
            max_row_group_bytes=self.max_row_group_bytes,
        )


def csv_source(
    path: str | os.PathLike[str],
    /,
    *,
    header: bool = True,
    max_batch_rows: int | None = None,
    max_batch_bytes: int | None = None,
) -> CsvSource:
    """Declare a local CSV file or directory for finite batch execution."""
    return CsvSource(_path(path), header, max_batch_rows, max_batch_bytes)


def ipc_source(
    path: str | os.PathLike[str],
    /,
    *,
    max_batch_rows: int | None = None,
    max_batch_bytes: int | None = None,
) -> IpcSource:
    """Declare local uncompressed Arrow IPC V5 files for finite batch execution."""
    return IpcSource(_path(path), max_batch_rows, max_batch_bytes)


def ndjson_source(
    path: str | os.PathLike[str],
    /,
    *,
    max_batch_rows: int | None = None,
    max_batch_bytes: int | None = None,
) -> NdjsonSource:
    """Declare a local NDJSON file or directory for finite batch execution."""
    return NdjsonSource(_path(path), max_batch_rows, max_batch_bytes)


def parquet_source(
    path: str | os.PathLike[str],
    /,
    *,
    max_batch_rows: int | None = None,
    max_batch_bytes: int | None = None,
) -> ParquetSource:
    """Declare a finite local Parquet input without accessing the filesystem."""
    return ParquetSource(_path(path), max_batch_rows, max_batch_bytes)


def parquet_sink(
    path: str | os.PathLike[str],
    /,
    *,
    max_row_group_rows: int | None = None,
    max_row_group_bytes: int | None = None,
) -> ParquetSink:
    """Declare a local Parquet output using create-only publication."""
    return ParquetSink(_path(path), max_row_group_rows, max_row_group_bytes)


def _path(value: str | os.PathLike[str]) -> str:
    path = os.fspath(value)
    if not isinstance(path, str):
        raise TypeError("File path must be a text path")
    if not path:
        raise ValueError("File path must not be empty")
    return path


def _check_limits(owner: str, **limits: int | None) -> None:
    for name, value in limits.items():
        if value is not None:
            require_positive_int(value, f"{owner}.{name}")


def _has_file_source(inputs: object) -> bool:
    return isinstance(inputs, Mapping) and any(
        isinstance(value, _FILE_SOURCE_TYPES) for value in inputs.values()
    )


def _file_format(descriptor: _BatchFileSource | ParquetSink) -> str:
    if isinstance(descriptor, CsvSource):
        return "csv"
    if isinstance(descriptor, IpcSource):
        return "arrow_ipc"
    if isinstance(descriptor, NdjsonSource):
        return "json"
    return "parquet"


def _connector_binding(
    descriptor: _BatchFileSource | ParquetSink, binding: str
) -> dict[str, object]:
    return {
        "binding": binding,
        "connector": {
            "provider": "calc-flow-connectors",
            "name": "file",
            "version": "2.0.0",
        },
        "format": {"name": _file_format(descriptor), "version": "1"},
        "options": {
            key: value for key, value in asdict(descriptor).items() if value is not None
        },
    }


def _validate_bindings(
    program: Program,
    sources: Mapping[str, _BatchFileSource],
    sinks: Mapping[str, ParquetSink] | None,
):
    from calc_flow.compute import _check_input_names, _input_kind
    from calc_flow.symbolic.expr import TableExpr
    from calc_flow.symbolic.program import _node_name

    expected = {_node_name(value._node): value for value in program.inputs}
    _check_input_names(sources, expected, "sources", _input_kind)
    for name, source in sources.items():
        if not isinstance(source, _FILE_SOURCE_TYPES) or not isinstance(
            expected[name], TableExpr
        ):
            raise TypeError(
                f"sources.{name}: expected a finite file source for a table input"
            )
    if sinks is not None:
        _check_input_names(sinks, dict(program.outputs), "sinks", lambda _: "sink")
        for name, sink in sinks.items():
            if not isinstance(sink, ParquetSink):
                raise TypeError(f"sinks.{name}: expected a Parquet sink")
    return expected


def _sink_bindings(
    sinks: Mapping[str, ParquetSink] | None, output_names: Mapping[str, str]
) -> list[dict[str, object]]:
    if sinks is None:
        return []
    sink_bindings = []
    for name, sink in sorted(sinks.items()):
        if name not in output_names:
            raise ValueError(f"sinks.{name}: expected a physical table output")
        binding = _connector_binding(sink, output_names[name])
        binding["delivery"] = "best_effort"
        sink_bindings.append(binding)

    return sink_bindings


def _bound_document(
    program: Program,
    runtime: Runtime,
    sources: Mapping[str, _BatchFileSource],
    sinks: Mapping[str, ParquetSink] | None,
    *,
    datafusion: DataFusionConfig | None = None,
) -> tuple[dict[str, object], dict[str, str]]:
    from calc_flow.symbolic.analyzer import _schema_fields
    from calc_flow.symbolic.lower import lower_program_document
    from calc_flow.symbolic.lower.bindings import _BatchBindings

    expected = _validate_bindings(program, sources, sinks)

    bindings = _BatchBindings()
    document = lower_program_document(
        program, runtime, "batch", _bindings=bindings, datafusion=datafusion
    )
    input_names, output_names = bindings.names()
    source_bindings = []
    for name, source in sorted(sources.items()):
        physical = input_names.get(name, ())
        if len(physical) != 1:
            raise ValueError(f"sources.{name}: expected exactly one physical input")
        node = expected[name]._node
        binding = _connector_binding(source, physical[0])
        binding["schema"] = [
            asdict(field) for field in _schema_fields(node.attr("schema"))
        ]
        source_bindings.append(binding)

    claimed = {entry["binding"] for entry in source_bindings}
    document["data_sources"] = [
        entry
        for entry in document.get("data_sources", [])
        if entry["input"] not in claimed
    ]
    document["sources"] = source_bindings
    document["sinks"] = _sink_bindings(sinks, output_names)
    return document, output_names


def _compile_program(
    program: Program,
    runtime: Runtime,
    sources: Mapping[str, _BatchFileSource],
    sinks: Mapping[str, ParquetSink] | None,
    planning: tuple[DataFusionConfig | None, PortabilityRequest | None],
) -> tuple[BatchConnectorPlan, dict[str, str]]:
    from calc_flow.pipeline import _canonical
    from calc_flow.symbolic.query_analysis import _gate

    datafusion, portability = planning
    with runtime._registration_lock:
        _gate(program, runtime, portability)
        project, outputs = _bound_document(
            program, runtime, sources, sinks, datafusion=datafusion
        )
        return runtime.compile_batch_connector_project(_canonical(project)), outputs


def _collect_file_async(
    program: Program,
    sources: Mapping[str, _BatchFileSource],
    runtime: Runtime | None,
    options: ExecutionOptions | RunOptions | None,
    portability: PortabilityRequest | None,
) -> Awaitable[dict[str, pa.Table]]:
    from calc_flow.compute import _collect_options, _run_blocking_compile
    from calc_flow.symbolic.program import _selected_runtime

    captured = dict(sources)
    selected = _selected_runtime(runtime)
    execution, datafusion, portability = _collect_options(
        options, portability, "collect_async"
    )

    async def collect() -> dict[str, pa.Table]:
        plan, outputs = await _run_blocking_compile(
            _compile_program,
            program,
            selected,
            captured,
            None,
            (datafusion, portability),
        )
        result = await plan.collect_async(options=execution)
        return {logical: result[physical] for logical, physical in outputs.items()}

    return collect()


def _write_parquet_async(
    program: Program,
    bindings: tuple[Mapping[str, _BatchFileSource], Mapping[str, ParquetSink]],
    operation_id: str,
    runtime: Runtime | None,
    run_options: tuple[ExecutionOptions | RunOptions | None, PortabilityRequest | None],
) -> Awaitable[dict[str, object]]:
    from calc_flow.compute import _collect_options, _run_blocking_compile
    from calc_flow.symbolic.program import _selected_runtime

    captured_sources, captured_sinks = (dict(mapping) for mapping in bindings)
    options, portability = run_options
    selected = _selected_runtime(runtime)
    execution, datafusion, portability = _collect_options(
        options, portability, "write_async"
    )

    async def write() -> dict[str, object]:
        plan, outputs = await _run_blocking_compile(
            _compile_program,
            program,
            selected,
            captured_sources,
            captured_sinks,
            (datafusion, portability),
        )
        receipt = await plan.write_async(operation_id, options=execution)
        logical = next(
            name for name, physical in outputs.items() if physical == receipt["binding"]
        )
        return {**receipt, "binding": logical}

    return write()
