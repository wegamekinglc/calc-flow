"""Compose lazy SQL boundaries and expression fragments into one native graph."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from calc_flow.symbolic.analyzer import _Analyzer
from calc_flow.symbolic.expr import TableExpr, table_input
from calc_flow.symbolic.lower.bindings import _BatchBindings
from calc_flow.symbolic.lower.event_windows import _rewrite_nodes, _WindowGraph
from calc_flow.symbolic.lower.macd_boundaries import (
    _ROW_FRONTIERS,
    _macd_frontiers,
    _macd_input_boundaries,
    _program_has_macd,
    _ready_macd_frontiers,
)
from calc_flow.symbolic.lower.schema import (
    _arrow_schema,
    _fields,
    infer_document_schemas,
)
from calc_flow.symbolic.lower.segments import (
    _cstr,
    _cstr_seq,
    _expression_node,
    _port,
    _quote_identifier,
    _table_port,
)
from calc_flow.symbolic.lower.strategies import _project_document
from calc_flow.symbolic.nodes import _EVENT_WINDOW_OPS, Node
from calc_flow.symbolic.program import Program
from calc_flow.symbolic.types import Field

if TYPE_CHECKING:
    import pyarrow as pa

if sys.version_info < (3, 10):
    from calc_flow._compat import zip as zip


def _walk_nodes(node: Node) -> tuple[Node, ...]:
    found: dict[str, Node] = {}

    def visit(current: Node) -> None:
        if current.digest in found:
            return
        found[current.digest] = current
        if current.op.name in {"late_output", "late_rows"}:
            return
        for child in current.args:
            visit(child)

    visit(node)
    return tuple(found.values())


def _shared_tables(program: Program, analyzer: _Analyzer) -> frozenset[str]:
    uses: dict[str, set[str]] = {}
    for name, output in program.outputs:
        uses.setdefault(output.digest, set()).add(f"output:{name}")
        for node in _walk_nodes(output._node):
            if node.digest in analyzer._table_cache:
                for child in node.args:
                    uses.setdefault(child.digest, set()).add(node.digest)
    return frozenset(
        digest
        for digest, parents in uses.items()
        if len(parents) > 1 and digest in analyzer._table_cache
    )


_TABLE_BOUNDARIES = frozenset(
    {
        *_EVENT_WINDOW_OPS,
        "aggregate",
        "bounded_over",
        "bounded_order",
        "distinct",
        "union_all",
        "sql",
        "snapshot_sql",
        "aligned_snapshot_sql",
        "late_output",
        "late_rows",
        "attach_columns",
        "stream_join",
        "stream_asof_join",
    }
)


def _expression_frontiers(program: Program) -> tuple[Node, ...]:
    candidates: dict[str, Node] = {}
    for _, value in program.outputs:
        candidates[value.digest] = value._node
        for node in _walk_nodes(value._node):
            if node.op.name in _TABLE_BOUNDARIES - {"late_output", "late_rows"}:
                for child in node.args:
                    candidates[child.digest] = child
    return tuple(node for node in candidates.values() if _is_row_fragment(node))


def _is_row_fragment(node: Node) -> bool:
    if node.op.name not in {"project", "filter", "with_columns"}:
        return False
    return not any(child.op.name in _TABLE_BOUNDARIES for child in _walk_nodes(node))


def _pin_fragment_schemas(
    document: dict[str, Any], schemas: Mapping[str, pa.Schema]
) -> None:
    raw = document["graph"]
    external = {
        node["id"] for node in raw["nodes"] if node["operator"]["kind"] == "external"
    }
    untyped = {
        edge["source_node"] for edge in raw["edges"] if edge["target_node"] in external
    }
    for node in raw["nodes"]:
        if node["operator"]["kind"] == "expression" and node["id"] not in untyped:
            node["output_ports"] = [_table_port(_fields(schemas[node["id"]]), "output")]
    _pin_fragment_inputs(raw)


def _pin_fragment_inputs(graph: Mapping[str, Any]) -> None:
    by_id = {node["id"]: node for node in graph["nodes"]}
    for edge in graph["edges"]:
        _pin_connected_input(by_id, edge)


def _pin_connected_input(nodes: Mapping[str, Any], edge: Mapping[str, str]) -> None:
    target = nodes[edge["target_node"]]
    if target["operator"]["kind"] != "expression":
        return
    source = nodes[edge["source_node"]]
    schema = next(
        (
            port.get("schema")
            for port in source.get("output_ports", [])
            if port["name"] == edge["source_port"]
        ),
        None,
    )
    if schema is not None:
        _pin_input_port(target, edge["target_port"], schema)


def _pin_input_port(
    node: dict[str, Any], name: str, schema: list[dict[str, Any]]
) -> None:
    ports = {port["name"]: dict(port) for port in node.get("input_ports", [])}
    port = ports.setdefault(name, _port("table", name))
    if port.get("schema") is None:
        port["schema"] = [dict(field) for field in schema]
    node["input_ports"] = list(ports.values())


class _SQLGraph:
    def __init__(
        self,
        program: Program,
        analyzer: _Analyzer,
        allowed_lateness_micros: int,
        late_policy: str,
    ) -> None:
        self.graph = _WindowGraph(program)
        self.analyzer = analyzer
        self.allowed_lateness_micros = allowed_lateness_micros
        self.late_policy = late_policy
        self.shared = _shared_tables(program, analyzer)
        self.schemas: dict[str, tuple[Field, ...]] = {}
        self.replacements: dict[str, Node] = {}
        self.materialized: dict[str, str] = {}
        self.virtual_sources: dict[str, str] = {}
        self.macd_boundaries = _macd_input_boundaries(program)
        self._macd_boundary_ids = frozenset(
            node.digest for node in self.macd_boundaries
        )
        self.macd_active = _program_has_macd(program)

    def table(self, node: Node) -> str:
        existing = self.materialized.get(node.digest)
        if existing is not None:
            return existing
        if node.op.name in {"late_output", "late_rows"}:
            from calc_flow.symbolic.lower.late_output import append_late_outputs

            return append_late_outputs(self, node)
        if node.op.name == "table_input":
            self.schemas[node.digest] = self.analyzer.table(node, "sql.input").schema
            return self.graph.source(node)
        bounded = self._bounded_relation(node)
        if bounded is not None:
            return bounded
        if self._is_join(node):
            return self._append_join(node)
        if self._is_event_window(node):
            return self._append_window(node)
        if node.op.name == "union_all":
            output_id = self.graph.allocate(f"cf_union_{node.digest[:24]}")
            parents = [self.table(child) for child in node.args]
            schema = self.analyzer.table(node, "union.output").schema
            self.schemas[node.digest] = schema
            self._append_union_node(output_id, parents, schema)
            self._remember(node, output_id)
            return output_id
        if node.op.name not in {
            "aggregate",
            "sql",
            "snapshot_sql",
            "aligned_snapshot_sql",
        }:
            return self._append_expression(node)
        output_id = self.graph.allocate(f"cf_sql_{node.digest[:24]}")
        self._append_sql(node, output_id)
        self._remember(node, output_id)
        return output_id

    def _bounded_relation(self, node):
        for kind, sql_nodes, append in (
            ("bounded_over", self.analyzer._sql_over_nodes, self._append_over),
            ("bounded_order", self.analyzer._sql_order_nodes, self._append_order),
            ("distinct", self.analyzer._sql_distinct_nodes, self._append_distinct),
        ):
            if node.op.name == kind or node.digest in sql_nodes:
                return append(node)
        return None

    def _append_over(self, node):
        import json

        over = self.analyzer._sql_over_nodes.get(node.digest, node)
        parent = self.table(over.args[0])
        output_id = self.graph.allocate(f"cf_over_{node.digest[:24]}")
        schema = self.analyzer.table(node, "over.output").schema
        self.schemas[node.digest] = schema
        self.graph.nodes.append(
            dict(
                id=output_id,
                input_ports=[
                    _table_port(self.analyzer._over_input_schemas[node.digest], "input")
                ],
                output_ports=[_table_port(schema, "output")],
                operator=dict(
                    kind="bounded_over",
                    expressions=json.loads(over.attr("expressions").value),
                    spec=json.loads(over.attr("spec").value),
                ),
            )
        )
        self.graph.edges.append(
            dict(
                source_node=parent,
                source_port="output",
                target_node=output_id,
                target_port="input",
            )
        )
        self._remember(node, output_id)
        return output_id

    def _append_order(self, node):
        import json

        order = self.analyzer._sql_order_nodes.get(node.digest, node)
        parent = self.table(order.args[0])
        output_id = self.graph.allocate(f"cf_order_{node.digest[:24]}")
        schema = self.analyzer.table(node, "order.output").schema
        self.schemas[node.digest] = schema
        self.graph.nodes.append(
            dict(
                id=output_id,
                input_ports=[
                    _table_port(
                        self.analyzer._order_input_schemas[node.digest], "input"
                    )
                ],
                output_ports=[_table_port(schema, "output")],
                operator=dict(
                    kind="bounded_order",
                    by=json.loads(order.attr("by").value),
                    fetch=json.loads(order.attr("fetch").value),
                    spec=json.loads(order.attr("spec").value),
                ),
            )
        )
        self.graph.edges.append(
            dict(
                source_node=parent,
                source_port="output",
                target_node=output_id,
                target_port="input",
            )
        )
        self._remember(node, output_id)
        return output_id

    def _append_distinct(self, node):
        import json

        from calc_flow.symbolic.analyzer import _cstr_seq

        distinct = self.analyzer._sql_distinct_nodes.get(node.digest, node)
        parent = self.table(distinct.args[0])
        output_id = self.graph.allocate(f"cf_distinct_{node.digest[:24]}")
        schema = self.analyzer.table(node, "distinct.output").schema
        self.schemas[node.digest] = schema
        self.graph.nodes.append(
            dict(
                id=output_id,
                input_ports=[
                    _table_port(
                        self.analyzer._distinct_input_schemas[node.digest], "input"
                    )
                ],
                output_ports=[_table_port(schema, "output")],
                operator=dict(
                    kind="distinct",
                    columns=list(_cstr_seq(distinct.attr("columns"))),
                    spec=json.loads(distinct.attr("spec").value),
                ),
            )
        )
        self.graph.edges.append(
            dict(
                source_node=parent,
                source_port="output",
                target_node=output_id,
                target_port="input",
            )
        )
        self._remember(node, output_id)
        return output_id

    def _is_join(self, node):
        return (
            node.op.name in {"stream_join", "stream_asof_join"}
            or node.digest in self.analyzer._sql_join_nodes
            or node.digest in self.analyzer._sql_asof_nodes
        )

    def _append_join(self, node):
        from calc_flow.symbolic.lower.strategies import _stream_join_node

        joined = self.analyzer._sql_asof_nodes.get(
            node.digest, self.analyzer._sql_join_nodes.get(node.digest, node)
        )
        parents = [self.table(child) for child in joined.args]
        schemas = [self.schemas[child.digest] for child in joined.args]
        output_id = self.graph.allocate(f"cf_stream_join_{node.digest[:16]}")
        schema = self.analyzer.table(node, "join.output").schema
        self.schemas[node.digest] = schema
        native = _stream_join_node(joined, output_id, *schemas)
        native["output_ports"] = [_table_port(schema, "output")]
        self.graph.nodes.append(native)
        self.graph.edges.extend(
            dict(
                source_node=parent,
                source_port="output",
                target_node=output_id,
                target_port=port,
            )
            for parent, port in zip(parents, ("left", "right"))
        )
        self._remember(node, output_id)
        return output_id

    def _is_event_window(self, node: Node) -> bool:
        return node.digest in self.analyzer._sql_window_nodes or (
            node.op.name in _EVENT_WINDOW_OPS and node.op.version == 2
        )

    def _append_window(self, node):
        from calc_flow.symbolic.lower.event_windows import _window_node, _WindowPlan

        window = self.analyzer._sql_window_nodes.get(node.digest, node)
        parent = self.table(window.args[0])
        output_id = self.graph.allocate(f"cf_window_{node.digest[:24]}")
        schema = self.analyzer.table(node, "window.output").schema
        self.schemas[node.digest] = schema
        plan = _WindowPlan(
            window, output_id, self.analyzer._window_input_schemas[node.digest], schema
        )
        self.graph.nodes.append(_window_node(plan))
        self.graph.edges.append(
            dict(
                source_node=parent,
                source_port="output",
                target_node=output_id,
                target_port="input",
            )
        )
        self._remember(node, output_id)
        return output_id

    def _append_union_node(self, output_id, parents, schema):
        self.graph.nodes.append(
            {
                "id": output_id,
                "input_ports": [
                    _table_port(schema, f"input_{index}")
                    for index in range(len(parents))
                ],
                "operator": {"kind": "union"},
                "output_ports": [_table_port(schema, "output")],
            }
        )
        self.graph.edges.extend(
            {
                "source_node": parent,
                "source_port": "output",
                "target_node": output_id,
                "target_port": f"input_{index}",
            }
            for index, parent in enumerate(parents)
        )

    def _remember(self, node: Node, output_id: str) -> None:
        facts = self.analyzer.table(node, f"{self.graph.program.name}.sql")
        virtual = table_input(
            self.graph.allocate(f"cf_sql_input_{node.digest[:24]}"),
            schema=self.schemas[node.digest],
            entity_by=facts.entity_by,
            event_time=facts.event_time,
            sequence_by=facts.sequence_by,
        )
        self.replacements[node.digest] = virtual._node
        self.virtual_sources[virtual.digest] = output_id
        self.materialized[node.digest] = output_id

    def _append_sql(self, node: Node, output_id: str) -> None:
        plan = self.analyzer._union_plans.get(node.digest)
        if plan is not None:
            self._append_sql_union(node, output_id, plan)
            return
        aliases = _cstr_seq(node.attr("aliases"))
        aligned = node.op.name == "aligned_snapshot_sql"
        if aligned:
            parents = []
            schemas = [
                self.analyzer.table(child, "sql.input").schema for child in node.args
            ]
            for alias, child in zip(aliases, node.args, strict=True):
                logical = _cstr(child.attr("name"))
                self.graph.bindings.inputs.setdefault(logical, set()).add(
                    (output_id, alias)
                )
        else:
            parents = [self.table(child) for child in node.args]
            schemas = [self.schemas[child.digest] for child in node.args]
        schema = self.analyzer.table(node, "sql.output").schema
        self.schemas[node.digest] = schema
        operator = {
            "kind": "sql" if node.op.name == "aggregate" else node.op.name,
            "query": _cstr(node.attr("query")),
            "aliases": list(aliases),
            "udfs": [],
        }
        if node.attr("aggregate_output") is not None:
            operator["aggregate_output"] = _cstr(node.attr("aggregate_output"))
        self.graph.nodes.append(
            {
                "id": output_id,
                "input_ports": [
                    _table_port(fields, alias)
                    for alias, fields in zip(aliases, schemas, strict=True)
                ],
                "operator": operator,
                "output_ports": [_table_port(schema, "output")],
            }
        )
        if aligned:
            return
        self.graph.edges.extend(
            {
                "source_node": parent,
                "source_port": "output",
                "target_node": output_id,
                "target_port": alias,
            }
            for alias, parent in zip(aliases, parents, strict=True)
        )

    def _append_sql_union(self, node, output_id, plan):
        aliases = _cstr_seq(node.attr("aliases"))
        children = dict(zip(aliases, node.args))
        parents = []
        for index, arm in enumerate(plan["arms"]):
            child = children[arm["alias"]]
            parent = self.table(child)
            arm_id = self.graph.allocate(f"{output_id}_arm_{index}")
            fields = tuple(Field(**field) for field in arm["schema"])
            self.graph.nodes.append(
                {
                    "id": arm_id,
                    "input_ports": [
                        _table_port(self.schemas[child.digest], arm["alias"])
                    ],
                    "operator": {
                        "kind": "sql",
                        "query": arm["query"],
                        "aliases": [arm["alias"]],
                        "udfs": [],
                    },
                    "output_ports": [_table_port(fields, "output")],
                }
            )
            self.graph.edges.append(
                {
                    "source_node": parent,
                    "source_port": "output",
                    "target_node": arm_id,
                    "target_port": arm["alias"],
                }
            )
            parents.append(arm_id)
        schema = self.analyzer.table(node, "sql.output").schema
        self.schemas[node.digest] = schema
        self._append_union_node(output_id, parents, schema)

    def _append_expression(self, node: Node) -> str:
        self._prepare_expression_inputs(node)
        self._append_expressions((node,))
        return self.materialized[node.digest]

    def _prepare_expression_inputs(
        self, node: Node, deferred: frozenset[str] = frozenset()
    ) -> None:
        for boundary in reversed(_walk_nodes(node)):
            if boundary.digest == node.digest or boundary.digest in deferred:
                continue
            if (
                boundary.op.name
                in {
                    *_EVENT_WINDOW_OPS,
                    "aggregate",
                    "bounded_over",
                    "bounded_order",
                    "distinct",
                    "union_all",
                    "sql",
                    "snapshot_sql",
                    "aligned_snapshot_sql",
                    "attach_columns",
                    "stream_join",
                    "stream_asof_join",
                    "late_output",
                    "late_rows",
                }
                or boundary.digest in self.shared
                or boundary.digest in self._macd_boundary_ids
            ):
                self.table(boundary)

    def _append_expressions(self, nodes: tuple[Node, ...]) -> None:
        from calc_flow.symbolic.lower.program import lower_program_document

        outputs = {
            self.graph.allocate(f"cf_sql_{node.digest[:24]}"): node for node in nodes
        }
        if self.macd_active:
            from calc_flow.symbolic.lower.macd_rewrite import _MacdMaterializedRewriter

            rewriter = _MacdMaterializedRewriter(self.analyzer, self.replacements)
            rewritten = {name: rewriter.rewrite(node) for name, node in outputs.items()}
        else:
            rewritten = {
                name: _rewrite_nodes(node, self.replacements)
                for name, node in outputs.items()
            }
        fragment = Program(
            self.graph.program.name,
            engine=self.graph.program.engine,
            outputs={name: TableExpr(node) for name, node in rewritten.items()},
        )
        bindings = _BatchBindings()
        document = lower_program_document(
            fragment,
            self.analyzer._runtime,
            self.analyzer._mode,
            allowed_lateness_micros=self.allowed_lateness_micros,
            late_policy=self.late_policy,
            _bindings=bindings,
        )
        declared = {
            name: _arrow_schema(self.analyzer.table(node, "sql.input").schema)
            for name, node in outputs.items()
        }
        schemas = infer_document_schemas(document, self.analyzer._runtime, declared)
        _pin_fragment_schemas(document, schemas)
        upstreams = {
            _cstr(value._node.attr("name")): self._source(value._node)
            for value in fragment.inputs
            if isinstance(value, TableExpr)
        }
        self._append_fragment(
            document, bindings, upstreams, {name: name for name in outputs}
        )
        self._remember_outputs(outputs, schemas)

    def _remember_outputs(
        self,
        outputs: Mapping[str, Node],
        schemas: Mapping[str, pa.Schema],
    ) -> None:
        for name, node in outputs.items():
            fields = _fields(schemas[name])
            self.schemas[node.digest] = fields
            parent = (
                self._provider_schema_boundary(name, fields)
                if node.op.name == "attach_columns"
                else name
            )
            self._remember(node, parent)

    def _provider_schema_boundary(self, parent: str, fields: tuple[Field, ...]) -> str:
        output = self.graph.allocate(f"{parent}__typed")
        self.graph.nodes.append(
            _expression_node(
                output,
                [_quote_identifier(field.name) for field in fields],
                None,
                None,
                fields,
            )
        )
        self.graph.edges.append(
            {
                "source_node": parent,
                "source_port": "output",
                "target_node": output,
                "target_port": "input",
            }
        )
        return output

    def _source(self, node: Node) -> str:
        existing = self.virtual_sources.get(node.digest)
        return self.graph.source(node) if existing is None else existing

    def _append_fragment(
        self,
        document: dict[str, Any],
        bindings: _BatchBindings,
        upstreams: Mapping[str, str],
        output_ids: Mapping[str, str],
    ) -> None:
        raw = document["graph"]
        scope = next(iter(output_ids))
        aliases = {
            node["id"]: output_ids[node["id"]]
            if node["id"] in output_ids
            else self.graph.allocate(f"{scope}__{node['id']}")
            for node in raw["nodes"]
        }
        self.graph.nodes.extend(
            {**node, "id": aliases[node["id"]]} for node in raw["nodes"]
        )
        self.graph.edges.extend(
            {
                **edge,
                "source_node": aliases[edge["source_node"]],
                "target_node": aliases[edge["target_node"]],
            }
            for edge in raw["edges"]
        )
        self._wire_inputs(bindings, upstreams, aliases)
        for declaration in document.get("static_inputs", []):
            if declaration not in self.graph.static_inputs:
                self.graph.static_inputs.append(declaration)

    def _wire_inputs(
        self,
        bindings: _BatchBindings,
        upstreams: Mapping[str, str],
        aliases: Mapping[str, str],
    ) -> None:
        for logical, endpoints in bindings.inputs.items():
            if logical not in upstreams:
                self.graph.bindings.inputs.setdefault(logical, set()).update(
                    (aliases[node], port) for node, port in endpoints
                )
                continue
            self.graph.edges.extend(
                {
                    "source_node": upstreams[logical],
                    "source_port": "output",
                    "target_node": aliases[node],
                    "target_port": port,
                }
                for node, port in endpoints
            )

    def _append_macd_frontiers(self) -> None:
        candidates = _macd_frontiers(self.graph.program, self.macd_boundaries)
        while any(node.digest not in self.materialized for node in candidates):
            ready = _ready_macd_frontiers(
                candidates, self.macd_boundaries, self.materialized
            )
            if not ready:
                raise RuntimeError("MACD evaluation boundaries are not acyclic")
            self._append_ready_macd_frontiers(ready)

    def _append_ready_macd_frontiers(self, ready: tuple[Node, ...]) -> None:
        rows = tuple(node for node in ready if node.op.name in _ROW_FRONTIERS)
        if rows:
            deferred = frozenset(node.digest for node in rows)
            for node in rows:
                self._prepare_expression_inputs(node, deferred)
            self._append_expressions(rows)
        else:
            for node in ready:
                self.table(node)

    def outputs(self) -> None:
        if self.macd_boundaries:
            self._append_macd_frontiers()
        else:
            frontiers = _expression_frontiers(self.graph.program)
            if len(frontiers) > 1:
                # Keep the existing CSE and filter admission across SQL cuts.
                self._append_expressions(frontiers)
        for name, value in self.graph.program.outputs:
            upstream = self.table(value._node)
            if value._node.op.name in {"snapshot_sql", "aligned_snapshot_sql"}:
                self.graph.bindings.outputs[name] = (upstream, "output")
                continue
            fields = self.schemas[value.digest]
            self.graph.nodes.append(
                _expression_node(
                    name,
                    [_quote_identifier(field.name) for field in fields],
                    None,
                    fields,
                )
            )
            self.graph.edges.append(
                {
                    "source_node": upstream,
                    "source_port": "output",
                    "target_node": name,
                    "target_port": "input",
                }
            )
            self.graph.bindings.outputs[name] = (name, "output")


def lower_sql_program(
    program: Program,
    analyzer: _Analyzer,
    allowed_lateness_micros: int,
    late_policy: str,
) -> dict[str, object] | None:
    if not _macd_input_boundaries(program) and not any(
        node.op.name
        in {
            "bounded_over",
            "bounded_order",
            "distinct",
            "aggregate",
            "union_all",
            "sql",
            "snapshot_sql",
            "aligned_snapshot_sql",
            "late_output",
            "late_rows",
        }
        or (
            analyzer._mode == "batch"
            and node.op.name in {"stream_join", "stream_asof_join"}
        )
        for _, value in program.outputs
        for node in _walk_nodes(value._node)
    ):
        return None
    graph = _SQLGraph(program, analyzer, allowed_lateness_micros, late_policy)
    graph.outputs()
    bindings = analyzer._bindings
    if bindings is not None:
        bindings.inputs.update(graph.graph.bindings.inputs)
        bindings.outputs.update(graph.graph.bindings.outputs)
    document = _project_document(
        program.name, analyzer._mode, graph.graph.nodes, graph.graph.edges
    )
    if graph.graph.static_inputs:
        document["static_inputs"] = graph.graph.static_inputs
    return document
