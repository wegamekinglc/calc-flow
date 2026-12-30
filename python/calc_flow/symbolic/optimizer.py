"""Common subexpression extraction over resolved row-local forests.

Structurally identical, non-trivial subtrees referenced at least twice are
materialized once as ``__cf_cse_N`` columns in tiered expression nodes so the
final fused node computes every shared subexpression exactly once. Tiers are
emitted deepest first; discovery order, naming, and passthrough order are all
deterministic functions of the declaration.
"""

from __future__ import annotations

from collections.abc import Callable

from calc_flow._compat import dataclass
from calc_flow.capabilities import _STREAM_ASOF_STATE_LAYOUT
from calc_flow.symbolic._generated_rolling_kernels import (
    ROLLING_KERNEL_CAPABILITIES,
)
from calc_flow.symbolic.nodes import CDType, CFloat, CNull, CStr, Node, build

_TRIVIAL = frozenset({"column_ref", "literal"})
_PREDICATE_KEY = ("predicate",)
_FIXED_TYPE_BYTES = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
    "timestamp[us]": 8,
    "timestamp[us, UTC]": 8,
}
_PRIMITIVE_NUMERIC_TYPES = frozenset(
    {
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float32",
        "float64",
    }
)


@dataclass(frozen=True, slots=True)
class FusedSegment:
    """The extraction outcome: emission-ordered tiers, final selects, predicate."""

    tiers: tuple[tuple[tuple[str, Node], ...], ...]
    selects: tuple[tuple[str, Node], ...]
    predicate: Node | None


def expression_refs(tree: Node, /) -> frozenset[str]:
    """Collect every column reference name inside one resolved tree."""

    names: set[str] = set()
    visited: set[str] = set()

    def walk(node: Node) -> None:
        if node.digest in visited:
            return
        visited.add(node.digest)
        if node.op.name == "column_ref":
            value = node.attr("name")
            if isinstance(value, CStr):
                names.add(value.value)
            return
        for argument in node.args:
            walk(argument)

    walk(tree)
    return frozenset(names)


def _is_float_lit(node: Node, expected: float) -> bool:
    if node.op.name != "literal":
        return False
    val = node.attr("value")
    return isinstance(val, CFloat) and val.value == expected


def _acklam_open_unit_prob(cond: Node) -> str | None:
    if cond.op.name != "and" or len(cond.args) != 2:
        return None
    gt_node, lt_node = cond.args
    if gt_node.op.name != "gt" or lt_node.op.name != "lt":
        return None
    if not _is_float_lit(gt_node.args[1], 0.0) or not _is_float_lit(
        lt_node.args[1], 1.0
    ):
        return None
    prob_digest = gt_node.args[0].digest
    return prob_digest if prob_digest == lt_node.args[0].digest else None


def _is_null_f64_cast(node: Node) -> bool:
    if node.op.name != "cast" or len(node.args) != 1:
        return False
    if node.attr("data_type") != CDType("float64"):
        return False
    inner = node.args[0]
    return inner.op.name == "literal" and isinstance(inner.attr("value"), CNull)


def _is_acklam_branch(node: Node, op_name: str, prob_digest: str, bound: float) -> bool:
    if node.op.name != "where" or len(node.args) != 3:
        return False
    cond = node.args[0]
    return (
        cond.op.name == op_name
        and cond.args[0].digest == prob_digest
        and _is_float_lit(cond.args[1], bound)
    )


def _is_acklam_norminv(node: Node) -> bool:
    """True for the closed Acklam rational quantile tree emitted by ``row.norminv``.

    Keeping this conditional tree intact avoids hoisting tail-only ``ln``/``sqrt``
    computations out of ``CASE`` branches across multiple pipeline tiers and lets
    the native expression engine evaluate it in one fused Horner pass.
    """

    if node.op.name != "where" or len(node.args) != 3:
        return False
    cond, body, fallback = node.args
    prob_digest = _acklam_open_unit_prob(cond)
    if prob_digest is None or not _is_null_f64_cast(fallback):
        return False
    return _is_acklam_branch(body, "lt", prob_digest, 0.02425) and _is_acklam_branch(
        body.args[2], "gt", prob_digest, 0.97575
    )


def _subtree_counts(forest: list[tuple[tuple[str, ...], Node]], /) -> dict[str, int]:
    """Count expanded-forest occurrences per digest, saturating at two.

    Counts propagate over distinct nodes in topological order, so shared
    subtrees cost linear work instead of one visit per path.
    """

    postorder: list[Node] = []
    visited: set[str] = set()
    atomic: set[str] = set()

    def visit(node: Node) -> None:
        if node.digest in visited:
            return
        visited.add(node.digest)
        if _is_acklam_norminv(node):
            atomic.add(node.digest)
        else:
            for argument in node.args:
                visit(argument)
        postorder.append(node)

    counts: dict[str, int] = {}
    for _, tree in forest:
        visit(tree)
        counts[tree.digest] = min(counts.get(tree.digest, 0) + 1, 2)
    for node in reversed(postorder):
        if node.digest in atomic:
            continue
        count = counts[node.digest]
        for argument in node.args:
            counts[argument.digest] = min(counts.get(argument.digest, 0) + count, 2)
    return counts


def _mark_descendants(node: Node, contained: set[str]) -> None:
    for argument in node.args:
        if argument.digest not in contained:
            contained.add(argument.digest)
            _mark_descendants(argument, contained)


def _maximal_candidates(
    forest: list[tuple[tuple[str, ...], Node]],
    counts: dict[str, int],
    /,
) -> list[tuple[str, Node]]:
    """Shared non-trivial subtrees not contained in any shared subtree.

    A subtree that only occurs inside other shared subtrees is deferred: once
    the enclosing candidates are rewritten to references, the deferred subtree
    is rediscovered in a deeper (earlier-emitted) tier, so no materialized
    column ever aliases another.
    """

    contained: set[str] = set()
    chosen: list[tuple[str, Node]] = []
    seen: set[str] = set()
    walked: set[str] = set()

    def walk(node: Node) -> None:
        if node.digest in walked:
            return
        walked.add(node.digest)
        if counts.get(node.digest, 0) >= 2 and node.op.name not in _TRIVIAL:
            if node.digest not in seen:
                seen.add(node.digest)
                chosen.append((node.digest, node))
                _mark_descendants(node, contained)
            return
        if not _is_acklam_norminv(node):
            for argument in node.args:
                walk(argument)

    for _, tree in forest:
        walk(tree)
    return [(digest, tree) for digest, tree in chosen if digest not in contained]


def _rewrite(tree: Node, replacements: dict[str, str], /) -> Node:
    rewritten: dict[str, Node] = {}

    def rewrite(node: Node) -> Node:
        cached = rewritten.get(node.digest)
        if cached is not None:
            return cached
        replacement = replacements.get(node.digest)
        if replacement is not None:
            result = build("column_ref", (), {"name": CStr(replacement)})
        elif not node.args:
            result = node
        else:
            result = build(
                node.op.name,
                tuple(rewrite(argument) for argument in node.args),
                dict(node.attrs.entries),
                version=node.op.version,
            )
        rewritten[node.digest] = result
        return result

    return rewrite(tree)


def extract_common(
    selects: tuple[tuple[str, Node], ...],
    predicate: Node | None,
    reserved: frozenset[str],
    /,
) -> FusedSegment:
    """Extract shared subexpressions into emission-ordered materialization tiers.

    ``reserved`` names (declared fields) are never used for materialized
    columns. Discovery-order tiers are reversed for emission so deeper shared
    subexpressions are computed before the tiers that reference them.
    """

    forest: list[tuple[tuple[str, ...], Node]] = [
        (("select", name), tree) for name, tree in selects
    ]
    if predicate is not None:
        forest.append((_PREDICATE_KEY, predicate))
    iterations: list[tuple[str, ...]] = []
    counter = 0

    def next_name() -> str:
        nonlocal counter
        while f"__cf_cse_{counter}" in reserved:
            counter += 1
        name = f"__cf_cse_{counter}"
        counter += 1
        return name

    while True:
        counts = _subtree_counts(forest)
        candidates = _maximal_candidates(forest, counts)
        if not candidates:
            break
        if not iterations:
            # Aliases and filters can still read columns absent from the output.
            reserved = reserved.union(*(expression_refs(tree) for _, tree in forest))
        replacements: dict[str, str] = {}
        names: list[str] = []
        defs: list[tuple[tuple[str, ...], Node]] = []
        for digest, tree in candidates:
            name = next_name()
            replacements[digest] = name
            names.append(name)
            defs.append((("cse", name), tree))
        iterations.append(tuple(names))
        forest = [(key, _rewrite(tree, replacements)) for key, tree in forest]
        forest.extend(defs)

    by_key = {key: tree for key, tree in forest}
    tiers = tuple(
        tuple((name, by_key[("cse", name)]) for name in names)
        for names in reversed(iterations)
    )
    final_selects = tuple((name, by_key[("select", name)]) for name, _ in selects)
    final_predicate = by_key.get(_PREDICATE_KEY)
    return FusedSegment(tiers, final_selects, final_predicate)


def _document_nodes(document: dict[str, object], /) -> list[dict[str, object]]:
    graph = document.get("graph")
    if not isinstance(graph, dict):
        return []
    nodes = graph.get("nodes")
    return nodes if isinstance(nodes, list) else []  # type: ignore[return-value]


def _input_schema_fields(
    node: dict[str, object], index: int = 0, /
) -> list[dict[str, object]]:
    input_ports = node.get("input_ports")
    if not isinstance(input_ports, list):
        return []
    if not input_ports:
        return []
    if index >= len(input_ports):
        return []
    port = input_ports[index]
    if not isinstance(port, dict):
        return []
    schema = port.get("schema")
    if not isinstance(schema, list):
        return []
    return [field for field in schema if isinstance(field, dict)]


def _state_layout(node: dict[str, object], index: int = 0, /) -> str:
    fields = _input_schema_fields(node, index)
    fixed_bytes = sum(
        _FIXED_TYPE_BYTES.get(field.get("data_type"), 0) for field in fields
    )
    variable_columns = sum(
        field.get("data_type") not in _FIXED_TYPE_BYTES for field in fields
    )
    layout = (
        f"retained_columns={len(fields)} fixed_bytes_per_row={fixed_bytes}"
        f" variable_columns={variable_columns}"
    )
    return layout


def _frame_bounds(frame: object, /) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(frame, dict):
        return (), ()
    kind = frame.get("kind")
    if kind == "rows":
        size = frame.get("size")
        return ((size,) if isinstance(size, int) else ()), ()
    if kind == "duration":
        micros = frame.get("micros")
        return (), ((micros,) if isinstance(micros, int) else ())
    return (), ()


def _rolling_output_bounds(
    output: object, /
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(output, dict):
        return (), ()
    if output.get("kind") == "difference":
        left_rows, left_durations = _rolling_output_bounds(output.get("left"))
        right_rows, right_durations = _rolling_output_bounds(output.get("right"))
        return (*left_rows, *right_rows), (*left_durations, *right_durations)
    periods = output.get("periods")
    row_bounds = (periods + 1,) if isinstance(periods, int) else ()
    frame_rows, duration_bounds = _frame_bounds(output.get("frame"))
    return (*row_bounds, *frame_rows), duration_bounds


def _rolling_boundary(outputs: list[object], /) -> str:
    row_bounds: list[int] = []
    duration_bounds: list[int] = []
    for output in outputs:
        output_rows, output_durations = _rolling_output_bounds(output)
        row_bounds.extend(output_rows)
        duration_bounds.extend(output_durations)
    bounds = []
    if row_bounds:
        bounds.append(f"rows={max(row_bounds)}")
    if duration_bounds:
        bounds.append(f"duration_micros={max(duration_bounds)}")
    return " ".join(bounds) or "constant"


def _cross_section_boundary(spec: dict[str, object], /) -> str:
    grouping = spec.get("grouping")
    if isinstance(grouping, dict) and grouping.get("kind") == "fixed_bucket":
        return f"bucket_width_micros={grouping.get('width_micros')}"
    return "exact_time_groups"


def _state_cost(node: dict[str, object], /) -> str | None:
    operator = node.get("operator")
    spec = operator.get("spec") if isinstance(operator, dict) else None
    kind = operator.get("kind") if isinstance(operator, dict) else None
    if kind == "window" and isinstance(spec, dict):
        return (
            f"    state {node['id']} active_windows=runtime active_groups=runtime"
            " rows=unknown bytes=unknown state_layout=1"
        )
    if kind == "stream_join" and isinstance(spec, dict):
        limits = spec.get("limits")
        if not isinstance(limits, dict):
            return None
        return (
            f"    state {node['id']}"
            f" max_state_rows_per_side={limits.get('max_state_rows_per_side')}"
            f" max_state_bytes_per_side={limits.get('max_state_bytes_per_side')}"
            " max_matches_per_input_batch="
            f"{limits.get('max_matches_per_input_batch')}"
            f" left_{_state_layout(node, 0)} right_{_state_layout(node, 1)}"
        )
    outputs = spec.get("outputs") if isinstance(spec, dict) else None
    if not isinstance(outputs, list):
        return None
    layout = _state_layout(node)
    if kind == "rolling":
        return f"    state {node['id']} {_rolling_boundary(outputs)} {layout}"
    if kind == "cross_section":
        boundary = _cross_section_boundary(spec)
        return f"    state {node['id']} {boundary} active_groups=runtime {layout}"
    return None


def _static_array_weight(declaration: object, /) -> tuple[bool, int | None]:
    if not isinstance(declaration, dict):
        return False, None
    if declaration.get("kind") != "array":
        return False, None
    shape = declaration.get("shape")
    width = _FIXED_TYPE_BYTES.get(declaration.get("dtype"))
    if not isinstance(shape, list):
        return False, None
    if width is None:
        return False, None
    elements = 1
    for dimension in shape:
        if not isinstance(dimension, int):
            return True, None
        elements *= dimension
    return True, elements * width


def _static_weight_bytes(document: dict[str, object], /) -> int | None:
    static_inputs = document.get("static_inputs")
    if not isinstance(static_inputs, list):
        return None
    for declaration in static_inputs:
        found, weight = _static_array_weight(declaration)
        if found:
            return weight
    return None


def _copy_cost(
    node: dict[str, object], static_weight_bytes: int | None, /
) -> str | None:
    operator = node.get("operator")
    if not isinstance(operator, dict) or operator.get("kind") != "external":
        return None
    options = operator.get("options")
    columns = options.get("columns") if isinstance(options, dict) else None
    column_count = len(columns) if isinstance(columns, list) else 0
    backend = operator.get("provider")
    device_copy = "yes" if backend == "jax" else "no"
    weights = "runtime" if static_weight_bytes is None else str(static_weight_bytes)
    return (
        f"    copies {node['id']} table_to_dense columns={column_count}"
        f" rows=runtime host_to_device={device_copy} static_weights_bytes={weights}"
    )


def _provider_cost(node: dict[str, object], /) -> str | None:
    operator = node.get("operator")
    if not isinstance(operator, dict) or operator.get("kind") != "external":
        return None
    return (
        f"    providers {node['id']} {operator.get('provider')}:"
        f"{operator.get('name')}@{operator.get('version')} calls_per_microbatch=1"
    )


def _nodes_of_kind(
    nodes: list[dict[str, object]], kind: str, /
) -> list[dict[str, object]]:
    return [
        node
        for node in nodes
        if isinstance(node.get("operator"), dict)
        and node["operator"].get("kind") == kind  # type: ignore[union-attr]
    ]


def _state_output_count(items: list[dict[str, object]], /) -> int:
    count = 0
    for item in items:
        operator = item["operator"]
        spec = operator.get("spec") if isinstance(operator, dict) else None
        outputs = spec.get("outputs") if isinstance(spec, dict) else None
        count += len(outputs) if isinstance(outputs, list) else 0
    return count


def _rolling_fusion_count(items: list[dict[str, object]], /) -> int:
    count = 0
    for item in items:
        operator = item["operator"]
        spec = operator.get("spec") if isinstance(operator, dict) else None
        outputs = spec.get("outputs") if isinstance(spec, dict) else None
        if isinstance(outputs, list):
            count += sum(
                isinstance(output, dict) and output.get("kind") == "difference"
                for output in outputs
            )
    return count


def _rolling_leaf_outputs(output: object, /) -> tuple[dict[str, object], ...]:
    if not isinstance(output, dict):
        return ()
    if output.get("kind") != "difference":
        return (output,)
    return (
        *_rolling_leaf_outputs(output.get("left")),
        *_rolling_leaf_outputs(output.get("right")),
    )


def _rolling_frame_key(output: dict[str, object], /) -> tuple[object, object]:
    frame = output.get("frame")
    if not isinstance(frame, dict):
        return (None, None)
    kind = frame.get("kind")
    coordinate = frame.get("size") if kind == "rows" else frame.get("micros")
    return kind, coordinate


def _rolling_group_key(output: dict[str, object], /) -> tuple[object, ...] | None:
    kind = output.get("kind")
    frame = _rolling_frame_key(output)
    if kind in {"count", "sum", "mean", "variance", "stddev"}:
        return "numeric", output.get("input"), *frame
    if kind in {"min", "max"}:
        return "extrema", kind, output.get("input"), *frame
    if kind in {"covariance", "correlation"}:
        return "pair", output.get("left"), output.get("right"), *frame
    if kind in {"lag", "delta"}:
        return "lag", output.get("input")
    if kind in {
        "cumulative_sum",
        "cumulative_min",
        "cumulative_max",
        "cumulative_variance",
    }:
        return "cumulative", kind, output.get("input")
    if kind in {"ewma", "cumulative_mean"}:
        return "ewma", output.get("input"), output.get("span", 0)
    if kind in {"argmax", "argmin", "rank", "quantile", "unique_count", "decay"}:
        return "scan", kind, output.get("input"), *frame
    return _indicator_group_key(output)


def _indicator_group_key(output: dict[str, object]) -> tuple[object, ...] | None:
    kind = output.get("kind")
    if kind == "macd_component":
        return (
            "indicator",
            kind,
            output.get("primitive_version"),
            output.get("input"),
            output.get("fast_span"),
            output.get("slow_span"),
            output.get("signal_span"),
            output.get("min_periods"),
            output.get("signal_min_periods"),
        )
    if kind not in {"rsi", "atr"}:
        return None
    return (
        "indicator",
        kind,
        output.get("primitive_version"),
        *_rolling_input_columns(output, "indicator"),
        output.get("period"),
    )


def _first_rolling_fallback(
    outputs: tuple[dict[str, object], ...], field_types: dict[str, object], /
) -> str | None:
    for output in outputs:
        fallback = _rolling_kernel_fallback(output, field_types)
        if fallback is not None:
            return fallback
    return None


def _rolling_input_columns(
    output: dict[str, object], transition: object, /
) -> tuple[object, ...]:
    if output.get("kind") == "atr":
        return output.get("high"), output.get("low"), output.get("close")
    if transition == "pair":
        return output.get("left"), output.get("right")
    return (output.get("input"),)


def _rolling_numeric_fallback(
    kind: object,
    columns: tuple[object, ...],
    field_types: dict[str, object],
    /,
) -> str | None:
    for column in columns:
        data_type = field_types.get(column) if isinstance(column, str) else None
        if data_type not in _PRIMITIVE_NUMERIC_TYPES:
            return f"primitive_{kind}_requires_numeric_column_{column}"
    return None


def _rolling_kernel_fallback(
    output: dict[str, object], field_types: dict[str, object], /
) -> str | None:
    kind = output.get("kind")
    capability = ROLLING_KERNEL_CAPABILITIES.get(kind)
    if capability is None:
        return f"primitive_{kind}_missing_from_census"
    transition = capability[0]
    if transition is None:
        return f"primitive_{kind}_has_no_typed_transition"
    if kind == "difference":
        return _first_rolling_fallback(_rolling_leaf_outputs(output), field_types)
    if transition == "scan":
        column = output.get("input")
        frame = output.get("frame")
        if (
            not isinstance(column, str)
            or field_types.get(column) != "float64"
            or not isinstance(frame, dict)
            or frame.get("kind") != "rows"
        ):
            return f"primitive_{kind}_requires_float64_row_frame"
        return None
    return _rolling_numeric_fallback(
        kind, _rolling_input_columns(output, transition), field_types
    )


def _rolling_spec_outputs(
    node: dict[str, object], /
) -> tuple[dict[str, object], tuple[dict[str, object], ...]] | None:
    operator = node.get("operator")
    spec = operator.get("spec") if isinstance(operator, dict) else None
    raw_outputs = spec.get("outputs") if isinstance(spec, dict) else None
    if not isinstance(spec, dict) or not isinstance(raw_outputs, list):
        return None
    return spec, tuple(output for output in raw_outputs if isinstance(output, dict))


def _rolling_field_types(node: dict[str, object], /) -> dict[str, object]:
    return {
        str(field.get("name")): field.get("data_type")
        for field in _input_schema_fields(node)
    }


def _rolling_state_groups(
    outputs: tuple[dict[str, object], ...], /
) -> set[tuple[object, ...]]:
    groups: set[tuple[object, ...]] = set()
    for output in outputs:
        for leaf in _rolling_leaf_outputs(output):
            key = _rolling_group_key(leaf)
            if key is not None:
                groups.add(key)
    return groups


def _rolling_order(spec: dict[str, object], /) -> str:
    values = (
        spec.get("event_time"),
        *(spec.get("partition_by") or []),
        *(spec.get("sequence_by") or []),
    )
    return ",".join(str(value) for value in values)


def _rolling_kernel_line(node: dict[str, object], /) -> str | None:
    plan = _rolling_spec_outputs(node)
    if plan is None:
        return None
    spec, outputs = plan
    groups = _rolling_state_groups(outputs)
    fallback = _first_rolling_fallback(outputs, _rolling_field_types(node))
    selected = "ordered_primitive" if fallback is None and groups else "general"
    complexity = "amortized_constant" if selected == "ordered_primitive" else "general"
    decay_cost = (
        "\n    decay cost: certified arithmetic O(1)/row;"
        " guard/reference O(W)/row; cache copy O(W)/entity/batch"
        if selected == "ordered_primitive"
        and any(group[:2] == ("scan", "decay") for group in groups)
        else ""
    )
    return (
        f"    rolling kernel {node['id']} selected={selected}"
        f" complexity={complexity} order={_rolling_order(spec)}"
        f" shared_state_groups={len(groups)} fallback={fallback or 'none'}"
        f"{decay_cost}"
    )


def _cost_lines(
    nodes: list[dict[str, object]],
    renderer: Callable[[dict[str, object]], str | None],
    /,
) -> tuple[str, ...]:
    lines: list[str] = []
    for node in nodes:
        line = renderer(node)
        if line is not None:
            lines.append(line)
    return tuple(lines)


def _window_explain_lines(
    document: dict[str, object], nodes: list[dict[str, object]], /
) -> tuple[str, ...]:
    windows = _nodes_of_kind(nodes, "window")
    if not windows:
        return ()
    graph = document["graph"]
    outgoing: dict[str, set[str]] = {}
    for edge in graph["edges"]:
        outgoing.setdefault(edge["source_node"], set()).add(edge["target_node"])

    def output_count(start: str) -> int:
        pending = [start]
        visited: set[str] = set()
        leaves: set[str] = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            children = outgoing.get(current, set())
            if children:
                pending.extend(children)
            else:
                leaves.add(current)
        return len(leaves)

    shared = sum(output_count(node["id"]) for node in windows)
    lines = [
        f"    window state_stages {len(windows)} shared_outputs {shared}",
        "    window group_final_append_only late_assignments=drop null_event_time=drop",
        "    window closes_at=watermark>=end_or_end_of_input"
        " ordering=start,end,stable_group_key",
        "    Program.explain uses default compile options;"
        " lateness options belong to rolling/cross_section",
    ]
    for node in windows:
        spec = node["operator"]["spec"]
        geometry = spec["geometry"]
        size = geometry["size_micros"]
        slide = geometry.get("slide_micros", size)
        aggregates = ",".join(
            f"{item['function']}({item['column']})->{item['output']}"
            for item in spec["aggregates"]
        )
        lines.append(
            f"    window {node['id']} declaration_version=2 native_version=1"
            f" geometry={geometry['kind']} size_micros={size} slide_micros={slide}"
            f" overlap={size // slide} group_by={','.join(spec['group_by']) or 'none'}"
            f" aggregates={aggregates} state_layout=1"
        )
    return tuple(lines)


def _late_policy_lines(nodes: list[dict[str, object]]) -> tuple[str, ...]:
    states = tuple(
        node
        for node in nodes
        if node["operator"]["kind"] in {"rolling", "cross_section"}
    )
    if not any(
        node["operator"]["spec"]["late_policy"]["kind"] == "side_output"
        for node in states
    ):
        return ()
    return tuple(_late_policy_line(node) for node in states)


def _late_policy_line(node: dict[str, object]) -> str:
    spec = node["operator"]["spec"]
    policy = spec["late_policy"]
    suffix = (
        " schema_version=1 outputs=output,late"
        if policy["kind"] == "side_output"
        else " outputs=output"
    )
    return (
        f"    late policy {node['id']} kind={policy['kind']}"
        f" allowed_lateness_micros={spec['allowed_lateness_micros']}{suffix}"
    )


def explain_optimization(
    document: dict[str, object],
    /,
    *,
    asof_state_layout: int = _STREAM_ASOF_STATE_LAYOUT,
) -> tuple[str, ...]:
    """Render deterministic physical sharing and bounded cost facts."""

    from calc_flow.symbolic.lower.asof import explain_asof

    nodes = _document_nodes(document)
    cse_count = sum("__cf_cse_" in str(node.get("id")) for node in nodes)
    rolling = _nodes_of_kind(nodes, "rolling")
    cross_section = _nodes_of_kind(nodes, "cross_section")
    stream_join = _nodes_of_kind(nodes, "stream_join")
    external = _nodes_of_kind(nodes, "external")

    lines = (
        "  optimization",
        f"    cse materializations {cse_count}",
        "    rolling state_stages"
        f" {len(rolling)} shared_outputs {_state_output_count(rolling)}",
        "    rolling fused_outputs"
        f" {_rolling_fusion_count(rolling)} hidden_materializations 0",
        "    cross_section grouping_stages"
        f" {len(cross_section)} shared_outputs {_state_output_count(cross_section)}",
        f"    stream_join state_stages {len(stream_join)}",
        f"    array fused_stages {len(external)} provider_calls_per_microbatch"
        f" {len(external)}",
    )
    kernels = _cost_lines(rolling, _rolling_kernel_line)
    state = _cost_lines(nodes, _state_cost)
    static_weight_bytes = _static_weight_bytes(document)
    copies = _cost_lines(nodes, lambda node: _copy_cost(node, static_weight_bytes))
    providers = _cost_lines(nodes, _provider_cost)
    return (
        *lines,
        *_window_explain_lines(document, nodes),
        *explain_asof(nodes, asof_state_layout),
        *_late_policy_lines(nodes),
        *(kernels or ("    rolling kernels none",)),
        "  costs",
        *(state or ("    state none",)),
        *(copies or ("    copies none",)),
        *(providers or ("    providers none",)),
    )
