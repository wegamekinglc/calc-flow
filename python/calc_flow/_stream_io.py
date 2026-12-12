"""Data-only project bindings and native runner startup for connector streams."""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Mapping
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Literal

from calc_flow._compat import dataclass
from calc_flow.store import _copy_json_value

if TYPE_CHECKING:
    from calc_flow.pipeline import Runtime, StreamExecutionPlan
    from calc_flow.runtime import StreamingJob
    from calc_flow.symbolic.expr import TableExpr
    from calc_flow.symbolic.program import Program
    from calc_flow.symbolic.types import LatePolicy


@dataclass(frozen=True, slots=True)
class NativeStreamSource:
    """A frozen native source declaration. Construct with `io.stream_source`."""

    _definition: str

    def _binding(self, physical: str, table: TableExpr) -> dict[str, Any]:
        from calc_flow.symbolic.analyzer import _schema_fields

        result = json.loads(self._definition)
        result["binding"] = physical
        result["schema"] = [
            asdict(field) for field in _schema_fields(table._node.attr("schema"))
        ]
        return result


@dataclass(frozen=True, slots=True)
class NativeStreamSink:
    """A frozen native sink declaration. Construct with `io.stream_sink`."""

    _definition: str

    def _binding(self, physical: str) -> dict[str, Any]:
        result = json.loads(self._definition)
        result["binding"] = physical
        return result


def _nonempty(value: str, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label}: expected a nonempty string")
    return value


def _json_mapping(value: Mapping[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label}: expected a JSON mapping")
    return _copy_json_value(dict(value), label=label, root_mapping=True)


def _definition(
    connector: tuple[str, str, str],
    format: tuple[str, str] | None,
    options: Mapping[str, Any] | None,
    secrets: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, Any]:
    name, version, provider = connector
    result = {
        "connector": {
            "name": _nonempty(name, "name"),
            "version": _nonempty(version, "version"),
            "provider": _nonempty(provider, "provider"),
        }
    }
    if format is not None:
        if not isinstance(format, tuple) or len(format) != 2:
            raise TypeError("format: expected a (name, version) tuple")
        result["format"] = {
            "name": _nonempty(format[0], "format.name"),
            "version": _nonempty(format[1], "format.version"),
        }
    if options is not None:
        result["options"] = _json_mapping(options, "options")
    if secrets is not None:
        result["secrets"] = _json_mapping(secrets, "secrets")
    return result


def stream_source(  # noqa: PLR0913 — preserve independent source declaration fields
    name: str,
    version: str,
    /,
    *,
    provider: str = "calc-flow-connectors",
    format: tuple[str, str] | None = None,
    options: Mapping[str, Any] | None = None,
    secrets: Mapping[str, Mapping[str, str]] | None = None,
    watermark: Mapping[str, Any] | None = None,
) -> NativeStreamSource:
    """Declare a registered stream source by its exact native identity.

    Options, secret references, and watermark policy use the project-v3 schema.
    The bound table declaration supplies the Arrow schema. Watermarks are
    disabled unless a policy is supplied.
    """
    from calc_flow.pipeline import _canonical

    result = _definition((name, version, provider), format, options, secrets)
    result["watermark"] = (
        {"policy": "disabled"}
        if watermark is None
        else _json_mapping(watermark, "watermark")
    )
    return NativeStreamSource(_canonical(result))


def stream_sink(  # noqa: PLR0913 — preserve independent sink declaration fields
    name: str,
    version: str,
    /,
    *,
    provider: str = "calc-flow-connectors",
    format: tuple[str, str] | None = None,
    options: Mapping[str, Any] | None = None,
    secrets: Mapping[str, Mapping[str, str]] | None = None,
    delivery: Literal["best_effort", "at_least_once", "exactly_once"] = "at_least_once",
) -> NativeStreamSink:
    """Declare a registered stream sink and its requested delivery."""
    from calc_flow.pipeline import DeliveryGuarantee, _canonical

    result = _definition((name, version, provider), format, options, secrets)
    result["delivery"] = DeliveryGuarantee(delivery).value
    return NativeStreamSink(_canonical(result))


def _source_entries(
    inputs: Mapping[str, object],
    expected: Mapping[str, object],
    names: Mapping[str, tuple[str, ...]],
) -> list[dict[str, Any]]:
    from calc_flow.symbolic.expr import TableExpr

    sources = []
    for name, value in sorted(expected.items()):
        if not isinstance(value, TableExpr):
            continue
        source = inputs[name]
        if not isinstance(source, NativeStreamSource):
            raise ValueError(
                "stream connectors require native sources for all dynamic inputs"
            )
        ports = names.get(name, ())
        if len(ports) != 1:
            raise ValueError(f"sources.{name}: expected exactly one physical input")
        sources.append(source._binding(ports[0], value))
    return sources


def _stream_connector_document(
    program: Program,
    runtime: Runtime,
    connectors: tuple[Mapping[str, NativeStreamSource], Mapping[str, NativeStreamSink]],
    checkpoint_directory: str | os.PathLike[str],
    lateness: tuple[int, LatePolicy] = (0, "error"),
) -> dict[str, Any]:
    from calc_flow.compute import _check_input_names
    from calc_flow.symbolic.expr import TableExpr
    from calc_flow.symbolic.lower import lower_program_document
    from calc_flow.symbolic.lower.bindings import _BatchBindings
    from calc_flow.symbolic.program import _node_name

    sources, sinks = connectors
    allowed_lateness_micros, late_policy = lateness
    path = os.fspath(checkpoint_directory)
    if not isinstance(path, str) or not path:
        raise ValueError("checkpoint_directory must be a nonempty text path")
    expected = {
        _node_name(value._node): value
        for value in program.inputs
        if isinstance(value, TableExpr)
    }
    _check_input_names(sources, expected, "sources", lambda _: "source")
    _check_input_names(sinks, dict(program.outputs), "sinks", lambda _: "sink")
    bindings = _BatchBindings()
    document = lower_program_document(
        program,
        runtime,
        "stream",
        _bindings=bindings,
        allowed_lateness_micros=allowed_lateness_micros,
        late_policy=late_policy,
    )
    inputs, outputs = bindings.names()
    document["sources"] = _source_entries(sources, expected, inputs)
    entries = []
    for name, sink in sorted(sinks.items()):
        if not isinstance(sink, NativeStreamSink):
            raise TypeError(f"sinks.{name}: expected a native stream sink")
        if name not in outputs:
            raise ValueError(f"sinks.{name}: expected a physical table output")
        entries.append(sink._binding(outputs[name]))
    document["sinks"] = entries
    document["state"] = {**document.get("state", {}), "root": path}
    return document


def _compile_connector_job(
    program: Program,
    runtime: Runtime,
    sources: Mapping[str, NativeStreamSource],
    sinks: Mapping[str, NativeStreamSink],
    directory: str,
) -> StreamExecutionPlan:
    from calc_flow.pipeline import _canonical

    return runtime.compile_stream_project(
        _canonical(
            _stream_connector_document(program, runtime, (sources, sinks), directory)
        )
    )


def _start_stream_async(
    program: Program,
    runtime: Runtime,
    sources: Mapping[str, NativeStreamSource],
    sinks: Mapping[str, NativeStreamSink],
    checkpoint_directory: str | os.PathLike[str],
) -> Awaitable[StreamingJob]:
    from calc_flow.compute import _run_blocking_compile
    from calc_flow.runtime import StreamingRunner
    from calc_flow.symbolic.expr import TableExpr

    if any(not isinstance(value, TableExpr) for value in program.inputs):
        raise ValueError("start_stream_async expects connector table inputs")
    captured_sources, captured_sinks = dict(sources), dict(sinks)
    directory = os.fspath(checkpoint_directory)

    async def launch() -> StreamingJob:
        plan = await _run_blocking_compile(
            _compile_connector_job,
            program,
            runtime,
            captured_sources,
            captured_sinks,
            directory,
        )
        return await StreamingRunner(plan).start_async()

    return launch()
