"""The row-local program orchestrator and compile entry points.

Deterministic lowering of symbolic programs of symbolic programs to strict project-v3.

The lowerer resolves each declared table output into one fused row-local
segment, renders the segment as DataFusion SQL inside strict project-v3
``expression`` nodes, and hands the document to the existing Rust graph
compiler for final port, schema, topology, and fingerprint validation. No data
object, source, sink, or runner is accepted here, and no symbolic Python runs
while a compiled plan executes.
"""

from __future__ import annotations

import sys

from calc_flow._compat import dataclass
from calc_flow._native_array import ArrayExecutionOptions
from calc_flow.capabilities import RuntimeCapabilities
from calc_flow.options import DataFusionConfig
from calc_flow.pipeline import (
    BatchExecutionPlan,
    Runtime,
    StreamExecutionPlan,
    _canonical,
)
from calc_flow.symbolic import errors
from calc_flow.symbolic.analyzer import (
    _Analyzer,
    _require_mode,
    _run,
    _schema_fields,
)
from calc_flow.symbolic.domains import type_name
from calc_flow.symbolic.lower.bindings import _BatchBindings
from calc_flow.symbolic.lower.event_windows import (
    _check_window_lateness_options,
    _lower_event_window_program,
)
from calc_flow.symbolic.lower.macd import _plan_rolling_program
from calc_flow.symbolic.lower.planners import (
    _check_declared_inputs,
    _CrossSectionPlan,
    _LoweringProgram,
    _plan_cross_section,
    _share_cross_section_plans,
    _unique_shared_node_id,
)
from calc_flow.symbolic.lower.segments import (
    _TABLE_OUTPUT_PRIMITIVES,
    _U64_MAX,
    _cstr,
    _expression_node,
    _find_cross_section,
    _find_rolling,
    _quote_identifier,
    _reject_primitive,
    _resolve_table,
    _Segment,
    _select_item,
    _sql,
)
from calc_flow.symbolic.lower.strategies import (
    _deduplicate_node_ids,
    _deduplicate_pure_expression_nodes,
    _lower_matrix_program,
    _lower_stream_join_program,
    _project_document,
    _relational_source_name,
    _required_segment_state_plan,
    _stream_join_nodes,
)
from calc_flow.symbolic.nodes import (
    build,
)
from calc_flow.symbolic.optimizer import expression_refs, extract_common
from calc_flow.symbolic.program import Program

if sys.version_info < (3, 10):
    from calc_flow._compat import zip as zip


def _edge(source_node: str, target_node: str, /) -> dict[str, object]:
    return {
        "source_node": source_node,
        "source_port": "output",
        "target_node": target_node,
        "target_port": "input",
    }


def _wire_upstream(
    edges: list[dict[str, object]],
    upstream_id: str | None,
    target_node: str,
    /,
) -> None:
    if upstream_id is not None:
        edges.append(_edge(upstream_id, target_node))


class _CseStageIds:
    """Reserve CSE tiers across all fragments of one graph, before naming sources."""

    def __init__(self, output_ids: frozenset[str]) -> None:
        self._reserved = set(output_ids)

    def allocate(self, output_name: str, tiers: int, /) -> list[str]:
        ids = [f"{output_name}__cf_cse_{index}" for index in range(1, tiers + 1)]
        if not self._reserved.isdisjoint(ids):
            # A bounded suffix can replace a tier number. Protect later tiers.
            occupied = self._reserved.union(ids)
            ids = [
                _unique_shared_node_id(name, occupied)
                if name in self._reserved
                else name
                for name in ids
            ]
        self._reserved.update(ids)
        return [*ids, output_name]


# The lowerer keeps per-output segment staging in one deterministic pass:
# stage order, edge wiring, and id assignment are semantic, so the rolling,
# prefilter, and CSE stages stay in one place.
def _lower_program(
    program: Program | _LoweringProgram,
    mode: str,
    options: _LoweringOptions,
    /,
) -> dict[str, object]:
    # #lizard forgives
    allowed_lateness_micros = options.allowed_lateness_micros
    late_policy = options.late_policy
    bindings = options.bindings
    matrix_project = _lower_matrix_program(
        program,
        mode,
        allowed_lateness_micros,
        late_policy,
        bindings=bindings,
    )
    if matrix_project is not None:
        return matrix_project
    _check_declared_inputs(program)
    segments = []
    for output_name, value in program.outputs:
        node = value._node
        path = f"outputs.{output_name}"
        if node.op.name not in _TABLE_OUTPUT_PRIMITIVES:
            _reject_primitive(path, node)
        segments.append((output_name, _resolve_table(node, path)))
    consumed = {segment.input_node.digest for _, segment in segments}
    multi_output_lineages = {
        digest
        for digest in consumed
        if sum(1 for _, segment in segments if segment.input_node.digest == digest) > 1
    }
    fanout = len(program.inputs) > 1 or bool(multi_output_lineages)
    plans = _plan_rolling_program(segments, (allowed_lateness_micros, late_policy))
    rolling_digests = {
        segment.input_node.digest
        for (output_name, segment), plan in zip(segments, plans.values(), strict=True)
        if plan is not None
    }
    cross_plans: dict[str, _CrossSectionPlan | None] = {}
    cross_segments: list[tuple[str, _Segment]] = []
    for (output_name, segment), rolling in zip(segments, plans.values(), strict=True):
        if rolling is not None:
            # Cross-section planning runs over the rolling-rewritten
            # environment so a measured value may be a materialized rolling
            # output column.
            after_rolling = _Segment(
                segment.input_node,
                segment.fields,
                rolling.env,
                None,
                rolling.post_predicate,
            )
            cross_segments.append((output_name, after_rolling))
            cross_plans[output_name] = _plan_cross_section(
                output_name,
                after_rolling,
                f"outputs.{output_name}",
                allowed_lateness_micros,
                late_policy,
                rolling.output_fields,
            )
        else:
            cross_segments.append((output_name, segment))
            cross_plans[output_name] = _plan_cross_section(
                output_name,
                segment,
                f"outputs.{output_name}",
                allowed_lateness_micros,
                late_policy,
                None,
            )
    cross_plans = _share_cross_section_plans(
        cross_segments,
        {
            output_name: None
            if plans[output_name] is None
            else plans[output_name].node_id
            for output_name, _ in segments
        },
        cross_plans,
    )
    direct_cross_section_digests = {
        segment.input_node.digest
        for (output_name, segment), rolling, cross in zip(
            segments, plans.values(), cross_plans.values(), strict=True
        )
        if rolling is None and cross is not None
    }
    shared_plan_counts: dict[str, int] = {}
    for plan in (*plans.values(), *cross_plans.values()):
        if plan is not None:
            shared_plan_counts[plan.node_id] = (
                shared_plan_counts.get(plan.node_id, 0) + 1
            )
    output_ids = frozenset(name for name, _ in segments)
    cse_ids = options.cse_ids or _CseStageIds(output_ids)

    nodes: list[dict[str, object]] = []
    output_edges: list[tuple[str, str, list[dict[str, object]]]] = []
    for output_name, segment in segments:
        first_node_index = len(nodes)
        edges: list[dict[str, object]] = []
        rolling = plans[output_name]
        cross = cross_plans[output_name]
        env = dict(segment.env)
        input_field_names = [
            field.name for field in _schema_fields(segment.input_node.attr("schema"))
        ]
        upstream_id: str | None = None
        final_predicate = segment.predicate
        if (rolling is not None or cross is not None) and segment.predicate is not None:
            state_plan = _required_segment_state_plan(rolling, cross)
            macd_prefix = None if rolling is None else rolling.macd_prefix_id
            prefilter_id = (
                f"{macd_prefix or state_plan.node_id}__prefilter"
                if macd_prefix is not None or shared_plan_counts[state_plan.node_id] > 1
                else f"{output_name}__cf_prefilter"
            )
            input_fields = _schema_fields(segment.input_node.attr("schema"))
            nodes.append(
                _expression_node(
                    prefilter_id,
                    [_quote_identifier(name) for name in input_field_names],
                    _sql(segment.predicate),
                    input_fields,
                    input_fields,
                )
            )
            _wire_upstream(edges, upstream_id, prefilter_id)
            upstream_id = prefilter_id
        if rolling is not None:
            for stage in rolling.stages:
                if stage.materialization_node is not None:
                    nodes.append(stage.materialization_node)
                    materialization_id = stage.materialization_node_id
                    if materialization_id is None:
                        raise RuntimeError("rolling materialization node has no id")
                    _wire_upstream(edges, upstream_id, materialization_id)
                    upstream_id = materialization_id
                nodes.append(stage.node)
                _wire_upstream(edges, upstream_id, stage.node_id)
                upstream_id = stage.node_id
            env = dict(rolling.env)
            input_field_names = list(rolling.input_field_names)
            final_predicate = rolling.post_predicate
        if cross is not None:
            if cross.materialization_node is not None:
                nodes.append(cross.materialization_node)
                materialization_id = cross.materialization_node_id
                if materialization_id is None:
                    raise RuntimeError("cross-section materialization node has no id")
                _wire_upstream(edges, upstream_id, materialization_id)
                upstream_id = materialization_id
            nodes.append(cross.node)
            _wire_upstream(edges, upstream_id, cross.node_id)
            upstream_id = cross.node_id
            env = dict(cross.env)
            input_field_names = list(cross.input_field_names)
            final_predicate = cross.post_predicate
        elif rolling is None and segment.post_predicate is not None:
            final_predicate = (
                segment.post_predicate
                if segment.predicate is None
                else build("and", (segment.predicate, segment.post_predicate), {})
            )
        reserved = frozenset(env)
        fused = extract_common(
            tuple((field, env[field]) for field in segment.fields),
            final_predicate,
            reserved,
        )
        cse_order = dict.fromkeys(name for tier in fused.tiers for name, _ in tier)
        needed: set[str] = set()
        for _, tree in fused.selects:
            needed |= expression_refs(tree)
        if fused.predicate is not None:
            needed |= expression_refs(fused.predicate)
        tier_items: list[list[str]] = []
        for index in range(len(fused.tiers) - 1, -1, -1):
            tier = fused.tiers[index]
            defined = {name for name, _ in tier}
            passthrough = needed - defined
            # A temporary can reuse an unused input name. Emit it in CSE order only.
            items = [
                _quote_identifier(field)
                for field in input_field_names
                if field in passthrough and field not in cse_order
            ]
            items += [
                _quote_identifier(name) for name in cse_order if name in passthrough
            ]
            items += [
                f"{_sql(tree)} AS {_quote_identifier(name)}" for name, tree in tier
            ]
            tier_items.append(items)
            needed = set(passthrough)
            for _, tree in tier:
                needed |= expression_refs(tree)
        tier_items.reverse()
        stage_ids = cse_ids.allocate(output_name, len(fused.tiers))
        stage_selects = [
            *tier_items,
            [_select_item(field, tree) for field, tree in fused.selects],
        ]
        for position, (node_id, select) in enumerate(
            zip(stage_ids, stage_selects, strict=True)
        ):
            filter_sql = None
            if position == len(stage_ids) - 1 and fused.predicate is not None:
                filter_sql = _sql(fused.predicate)
            if position == 0:
                if upstream_id is not None:
                    edges.append(_edge(upstream_id, node_id))
                    input_schema = (
                        cross.output_fields
                        if cross is not None
                        else rolling.output_fields
                        if rolling is not None
                        else None
                    )
                elif fanout:
                    input_schema = (
                        _schema_fields(segment.input_node.attr("schema"))
                        if segment.input_node.digest
                        in rolling_digests | direct_cross_section_digests
                        else None
                    )
                else:
                    input_schema = _schema_fields(segment.input_node.attr("schema"))
            else:
                edges.append(_edge(stage_ids[position - 1], node_id))
                input_schema = None
            nodes.append(_expression_node(node_id, select, filter_sql, input_schema))
        output_edges.append(
            (segment.input_node.digest, str(nodes[first_node_index]["id"]), edges)
        )
    reserved_ids = frozenset(str(node["id"]) for node in nodes)
    source_nodes: list[dict[str, object]] = []
    fanout_ids: dict[str, str] = {}
    if fanout:
        declared_ids = frozenset(
            _cstr(value._node.attr("name"))
            for value in program.inputs
            if value._node.digest in consumed
        )
        for value in program.inputs:
            input_node = value._node
            if input_node.digest not in consumed:
                continue
            input_name = _relational_source_name(
                input_node,
                reserved_ids,
                fallback_reserved_ids=declared_ids | frozenset(fanout_ids.values()),
            )
            schema = _schema_fields(input_node.attr("schema"))
            pinned = (
                input_node.digest in rolling_digests
                or input_node.digest in direct_cross_section_digests
            )
            source_nodes.append(
                _expression_node(
                    input_name,
                    [_quote_identifier(field.name) for field in schema],
                    None,
                    schema,
                    schema if pinned else None,
                )
            )
            fanout_ids[input_node.digest] = input_name
    nodes = [*source_nodes, *nodes]
    edges = [
        edge
        for digest, target, stage_edges in output_edges
        for edge in (
            [_edge(fanout_ids[digest], target), *stage_edges] if fanout else stage_edges
        )
    ]
    nodes, edges = _deduplicate_node_ids(nodes, edges)
    nodes, edges = _deduplicate_pure_expression_nodes(nodes, edges, output_ids)
    document = _project_document(program.name, mode, nodes, edges)
    if bindings is not None:
        for output_name, segment in segments:
            bindings.add_table(
                _cstr(segment.input_node.attr("name")), output_name, document
            )
    return document


def _require_runtime(runtime: object, entry: str, /) -> Runtime:
    if not isinstance(runtime, Runtime):
        raise TypeError(
            f"{entry} requires an explicit calc_flow Runtime; got {type_name(runtime)}"
        )
    return runtime


def _check_expression_capability(
    program: Program,
    runtime: Runtime,
    mode: str,
    /,
) -> tuple[_Analyzer, RuntimeCapabilities]:
    analyzer, capabilities = _run(program, runtime, mode)
    issues = analyzer.issues
    if issues:
        first = issues[0]
        errors.raise_compile(first.path, first.code, first.message)
    for operator in capabilities.operators:
        if operator.kind != "expression":
            continue
        _require_mode_support(program, operator, mode)
        _require_stream_facts(program, operator, mode)
        return analyzer, capabilities
    errors.raise_compile(
        program.name,
        errors.CAPABILITY_MISMATCH,
        "the capability snapshot does not offer the expression operator",
    )


def _require_mode_support(program: Program, operator: object, mode: str, /) -> None:
    if mode not in operator.modes:  # type: ignore[attr-defined]
        errors.raise_compile(
            program.name,
            errors.CAPABILITY_MISMATCH,
            f"the expression operator does not support {mode} mode in the"
            " selected capability snapshot",
        )


def _require_stream_facts(program: Program, operator: object, mode: str, /) -> None:
    if mode == "stream" and (
        operator.finality == "unproven"  # type: ignore[attr-defined]
        or not operator.microbatch_invariant  # type: ignore[attr-defined]
        or not operator.deterministic  # type: ignore[attr-defined]
        or not operator.replay_safe  # type: ignore[attr-defined]
    ):
        errors.raise_compile(
            program.name,
            errors.CAPABILITY_MISMATCH,
            "the expression operator does not prove stream lifecycle facts"
            " in the selected capability snapshot",
        )


def _program_needs_rolling(program: Program, /) -> bool:
    return any(True for _, value in program.outputs for _ in _find_rolling(value._node))


def _program_needs_cross_section(program: Program, /) -> bool:
    return any(
        True for _, value in program.outputs for _ in _find_cross_section(value._node)
    )


def _program_needs_stream_join(program: Program, /) -> bool:
    return bool(_stream_join_nodes(program))


def _stream_join_ports(operator: object, /) -> bool:
    inputs = tuple(
        (port.name, port.kind, port.required) for port in operator.input_ports
    )
    outputs = tuple(
        (port.name, port.kind, port.required) for port in operator.output_ports
    )
    return inputs == (("left", "table", True), ("right", "table", True)) and (
        outputs == (("output", "table", True),)
    )


def _positive_state_version(value: object, /) -> bool:
    return isinstance(value, int) and value > 0


def _stream_join_capability_facts(operator: object, mode: str, /) -> tuple[bool, ...]:
    return (
        operator.version == "1",
        mode in operator.modes,
        _stream_join_ports(operator),
        operator.requires_watermark,
        operator.stateful,
        operator.checkpoint_support == "checkpointed_stateful",
        _positive_state_version(operator.state_version),
        operator.deterministic,
        operator.replay_safe,
    )


def _check_stream_join_capability(
    program: Program,
    capabilities: RuntimeCapabilities,
    mode: str,
    /,
) -> None:
    for operator in capabilities.operators:
        if operator.kind != "stream_join":
            continue
        if not all(_stream_join_capability_facts(operator, mode)):
            errors.raise_compile(
                program.name,
                errors.CAPABILITY_MISMATCH,
                "the stream_join operator does not prove the required stream"
                " ports, watermark, checkpoint, determinism, and replay facts",
            )
        return
    errors.raise_compile(
        program.name,
        errors.CAPABILITY_MISMATCH,
        "the capability snapshot does not offer stream_join@1",
    )


# The cross-section gate mirrors the rolling gate over the frozen
# group-final stream lifecycle facts.
def _cross_section_checkpoint_capability(operator: object, /) -> bool:
    return (
        operator.stateful
        and operator.checkpoint_support == "checkpointed_stateful"
        and isinstance(operator.state_version, int)
        and operator.state_version > 0
    )


def _cross_section_stream_capability(operator: object, /) -> bool:
    return (
        operator.finality != "unproven"
        and operator.microbatch_invariant
        and _cross_section_checkpoint_capability(operator)
        and operator.deterministic
        and operator.replay_safe
    )


def _check_cross_section_capability(
    program: Program,
    capabilities: object,
    mode: str,
    /,
) -> None:
    for operator in capabilities.operators:
        if operator.kind != "cross_section":
            continue
        if mode not in operator.modes:
            errors.raise_compile(
                program.name,
                errors.CAPABILITY_MISMATCH,
                f"the cross-section operator does not support {mode} mode in"
                " the selected capability snapshot",
            )
        if mode == "stream" and not _cross_section_stream_capability(operator):
            errors.raise_compile(
                program.name,
                errors.CAPABILITY_MISMATCH,
                "the cross-section operator does not prove stream lifecycle"
                " facts in the selected capability snapshot",
            )
        return
    errors.raise_compile(
        program.name,
        errors.CAPABILITY_MISMATCH,
        "the capability snapshot does not offer the cross-section operator",
    )


# The capability gate conjoins the frozen stream lifecycle facts; every
# fact fails with the same stable capability_mismatch code.
def _check_rolling_capability(
    program: Program,
    capabilities: object,
    mode: str,
    /,
) -> None:
    # #lizard forgives
    for operator in capabilities.operators:
        if operator.kind != "rolling":
            continue
        if mode not in operator.modes:
            errors.raise_compile(
                program.name,
                errors.CAPABILITY_MISMATCH,
                f"the rolling operator does not support {mode} mode in the"
                " selected capability snapshot",
            )
        if mode == "stream" and (
            operator.finality == "unproven"
            or not operator.stateful
            or not operator.microbatch_invariant
            or operator.checkpoint_support != "checkpointed_stateful"
            or not isinstance(operator.state_version, int)
            or operator.state_version <= 0
            or not operator.deterministic
            or not operator.replay_safe
        ):
            errors.raise_compile(
                program.name,
                errors.CAPABILITY_MISMATCH,
                "the rolling operator does not prove stream lifecycle facts"
                " in the selected capability snapshot",
            )
        return
    errors.raise_compile(
        program.name,
        errors.CAPABILITY_MISMATCH,
        "the capability snapshot does not offer the rolling operator",
    )


def _check_stateful_lowering(
    program: Program,
    capabilities: RuntimeCapabilities,
    mode_value: str,
    allowed_lateness_micros: int,
    late_policy: str,
) -> None:
    from calc_flow.symbolic.distinct import check_lateness
    from calc_flow.symbolic.order import check_lateness as check_order_lateness

    needs_rolling = _program_needs_rolling(program)
    needs_cross_section = _program_needs_cross_section(program)
    check_lateness(program, mode_value, late_policy, allowed_lateness_micros)
    check_order_lateness(program, mode_value, late_policy, allowed_lateness_micros)
    from calc_flow.symbolic.over import check_lateness as check_over_lateness

    check_over_lateness(program, mode_value, late_policy, allowed_lateness_micros)
    if _program_needs_stream_join(program):
        _check_stream_join_capability(program, capabilities, mode_value)
    if needs_rolling or needs_cross_section:
        _validate_lateness(allowed_lateness_micros, late_policy)
        if needs_rolling:
            _check_rolling_capability(program, capabilities, mode_value)
        if needs_cross_section:
            _check_cross_section_capability(program, capabilities, mode_value)
    _check_window_lateness_options(
        program,
        needs_rolling or needs_cross_section,
        allowed_lateness_micros,
        late_policy,
    )


@dataclass(frozen=True, slots=True)
class _LoweringOptions:
    allowed_lateness_micros: int = 0
    late_policy: str = "error"
    bindings: _BatchBindings | None = None
    array_options: ArrayExecutionOptions | None = None
    datafusion: DataFusionConfig | None = None
    cse_ids: _CseStageIds | None = None


def lower_program_document(
    program: Program,
    runtime: Runtime,
    mode: str,
    /,
    *,
    allowed_lateness_micros: int = 0,
    late_policy: str = "error",
    _bindings: _BatchBindings | None = None,
    _array_options: ArrayExecutionOptions | None = None,
    datafusion: DataFusionConfig | None = None,
) -> dict[str, object]:
    """Analyze and lower one program to its strict project-v3 document.

    The lateness arguments are validated whenever the program contains
    rolling or cross-section primitives; row-local programs do not consume
    them.
    """

    selected = _require_runtime(runtime, "lower_program_document")
    mode_value = _require_mode(mode)
    with selected._registration_lock:
        return _lower_program_document(
            program,
            selected,
            mode_value,
            _LoweringOptions(
                allowed_lateness_micros,
                late_policy,
                _bindings,
                _array_options,
                datafusion,
            ),
        )


def _document_semantics(program, runtime, document, datafusion):
    if datafusion is not None:
        document["graph"]["datafusion"] = datafusion._document()
    if program.update_semantics == "latest_relation":
        _pin_update_semantics(document, runtime)
    return document


def _pin_update_semantics(document, runtime):
    from calc_flow.symbolic.lower.schema import _fields, infer_document_schemas
    from calc_flow.symbolic.lower.segments import _table_port

    graph = document["graph"]
    graph["update_semantics"] = "latest_relation"
    if not _can_pin_update_graph(graph):
        return
    schemas = infer_document_schemas(document, runtime)
    nodes = {node["id"]: node for node in graph["nodes"]}
    for name, schema in schemas.items():
        nodes[name]["output_ports"] = [_table_port(_fields(schema), "output")]
    for edge in graph["edges"]:
        target = nodes[edge["target_node"]]
        ports = {port["name"]: port for port in target.get("input_ports", [])}
        ports[edge["target_port"]] = _table_port(
            _fields(schemas[edge["source_node"]]), edge["target_port"]
        )
        target["input_ports"] = list(ports.values())


def _can_pin_update_graph(graph):
    return all(
        node["operator"]["kind"]
        in {
            "expression",
            "sql",
            "snapshot_sql",
            "aligned_snapshot_sql",
            "union",
            "window",
            "bounded_over",
            "bounded_order",
            "distinct",
        }
        and not node["operator"].get("udfs")
        for node in graph["nodes"]
    )


def _lower_program_document(
    program: Program,
    selected: Runtime,
    mode_value: str,
    options: _LoweringOptions,
    /,
) -> dict[str, object]:
    """Lower validated declarations while their registration revision is locked."""
    allowed_lateness_micros = options.allowed_lateness_micros
    late_policy = options.late_policy
    bindings = options.bindings
    datafusion = options.datafusion
    analyzer, capabilities = _check_expression_capability(program, selected, mode_value)
    from calc_flow.symbolic.lower.macd_forward import _forward_native_macd

    forwarded = _forward_native_macd(program, analyzer)
    if forwarded is not program:
        program = forwarded.with_update_semantics(program.update_semantics)
        analyzer, capabilities = _check_expression_capability(
            program, selected, mode_value
        )
    analyzer._bindings = bindings
    _check_stateful_lowering(
        program, capabilities, mode_value, allowed_lateness_micros, late_policy
    )
    from calc_flow.symbolic.lower.native_arrays import lower_native_program

    native = lower_native_program(
        program,
        analyzer,
        mode_value,
        (allowed_lateness_micros, late_policy),
        options.array_options,
    )
    if native is not None:
        return _document_semantics(program, selected, native, datafusion)
    from calc_flow.symbolic.lower.sql import lower_sql_program

    for kind in _snapshot_sql_kinds(program):
        _check_snapshot_sql_capability(program, capabilities, mode_value, kind)

    sql_project = lower_sql_program(
        program, analyzer, allowed_lateness_micros, late_policy
    )
    if sql_project is not None:
        return _document_semantics(program, selected, sql_project, datafusion)
    window_project = _lower_event_window_program(
        program, analyzer, selected, allowed_lateness_micros, late_policy
    )
    if window_project is not None:
        return _document_semantics(program, selected, window_project, datafusion)
    join_project = _lower_stream_join_program(
        program,
        analyzer,
        mode_value,
        allowed_lateness_micros,
        late_policy,
    )
    if join_project is not None:
        return _document_semantics(program, selected, join_project, datafusion)
    document = _lower_program(program, mode_value, options)
    return _document_semantics(program, selected, document, datafusion)


def _snapshot_sql_kinds(program: Program) -> tuple[str, ...]:
    from calc_flow.symbolic.lower.sql import _walk_nodes

    return tuple(
        sorted(
            {
                node.op.name
                for _, value in program.outputs
                for node in _walk_nodes(value._node)
                if node.op.name in {"snapshot_sql", "aligned_snapshot_sql"}
            }
        )
    )


def _check_snapshot_sql_capability(
    program: Program, capabilities: RuntimeCapabilities, mode: str, kind: str
) -> None:
    operator = next(
        (item for item in capabilities.operators if item.kind == kind), None
    )
    if operator is not None and all(
        (
            operator.version == "1",
            mode in operator.modes,
            operator.stateful,
            operator.checkpoint_support == "checkpointed_stateful",
            operator.state_version == 1,
            1 in operator.state_layouts,
            operator.deterministic,
            operator.replay_safe,
        )
    ):
        return
    errors.raise_compile(
        program.name,
        errors.CAPABILITY_MISMATCH,
        f"the capability snapshot does not prove {kind}@1 state and stream facts",
    )


def _preparation_key(
    program: Program, mode: str, allowed_lateness_micros: int, late_policy: str, /
) -> tuple[object, ...]:
    # Runtime ownership and registration invalidation supply session/revision scope.
    return (
        "program",
        mode,
        program.fingerprint,
        tuple(value._node.node_bytes for value in program.inputs),
        allowed_lateness_micros,
        late_policy,
    )


def compile_program_batch(
    program: Program, runtime: object, /, *, datafusion: DataFusionConfig | None = None
) -> BatchExecutionPlan:
    """Lower one program to a strict project-v3 batch plan."""
    selected = _require_runtime(runtime, "compile_batch")
    from calc_flow.symbolic.distinct import cache_policy as distinct_cache_policy
    from calc_flow.symbolic.event_window_sql import cache_policy as window_cache_policy
    from calc_flow.symbolic.inner_join_sql import cache_policy as join_cache_policy
    from calc_flow.symbolic.order import cache_policy as order_cache_policy
    from calc_flow.symbolic.over import cache_policy as over_cache_policy
    from calc_flow.symbolic.union import cache_policy

    lowering = _LoweringOptions(datafusion=datafusion)
    document = (
        _lower_program_document(program, selected, "batch", lowering)
        if order_cache_policy(program) or over_cache_policy(program)
        else None
    )
    key = (
        *_preparation_key(program, "batch", 0, "error"),
        datafusion,
        *cache_policy(program, selected),
        *window_cache_policy(program),
        *distinct_cache_policy(program),
        *order_cache_policy(program),
        *over_cache_policy(program),
        *join_cache_policy(program),
    )
    return selected._cached_symbolic_compile(
        key,
        lambda: selected.compile_batch_project(
            _canonical(
                document
                if document is not None
                else _lower_program_document(program, selected, "batch", lowering)
            )
        ),
    )  # type: ignore[return-value]


def compile_program_stream(
    program: Program,
    runtime: object,
    allowed_lateness_micros: object,
    late_policy: object,
    /,
    *,
    datafusion: DataFusionConfig | None = None,
) -> StreamExecutionPlan:
    """Cache stream declarations while giving every call an owning native plan."""
    selected = _require_runtime(runtime, "compile_stream")
    _validate_lateness(allowed_lateness_micros, late_policy)
    from calc_flow.symbolic.distinct import cache_policy as distinct_cache_policy
    from calc_flow.symbolic.event_window_sql import cache_policy as window_cache_policy
    from calc_flow.symbolic.inner_join_sql import cache_policy as join_cache_policy
    from calc_flow.symbolic.order import cache_policy as order_cache_policy
    from calc_flow.symbolic.over import cache_policy as over_cache_policy
    from calc_flow.symbolic.union import cache_policy

    lowering = _LoweringOptions(
        allowed_lateness_micros, late_policy, datafusion=datafusion
    )
    document = (
        _lower_program_document(program, selected, "stream", lowering)
        if order_cache_policy(program) or over_cache_policy(program)
        else None
    )
    key = (
        *_preparation_key(program, "stream", allowed_lateness_micros, late_policy),
        datafusion,
        *cache_policy(program, selected),
        *window_cache_policy(program),
        *distinct_cache_policy(program),
        *order_cache_policy(program),
        *over_cache_policy(program),
        *join_cache_policy(program),
    )
    return selected._compile_symbolic_stream(
        key,
        lambda: _canonical(
            document
            if document is not None
            else _lower_program_document(program, selected, "stream", lowering)
        ),
    )


def _validate_lateness(allowed_lateness_micros: object, late_policy: object, /) -> None:
    if type(allowed_lateness_micros) is not int:
        raise TypeError(
            "allowed_lateness_micros must be an exact int; got"
            f" {type_name(allowed_lateness_micros)}"
        )
    if allowed_lateness_micros < 0:
        raise ValueError(
            "allowed_lateness_micros: invalid_literal: must be non-negative"
        )
    if allowed_lateness_micros > _U64_MAX:
        raise ValueError(
            "allowed_lateness_micros: invalid_literal: must fit the unsigned"
            " 64-bit microsecond range"
        )
    if type(late_policy) is not str:
        raise TypeError(f"late_policy must be a string; got {type_name(late_policy)}")
    if late_policy not in ("error", "drop"):
        raise ValueError(
            "late_policy: invalid_literal: must be 'error' or"
            f" 'drop'; got {late_policy!r}"
        )
