"""Lower one finite native array graph to an ordered native execution plan."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from calc_flow import _native
from calc_flow._native_array import _execution
from calc_flow.pipeline import Runtime, _canonical
from calc_flow.symbolic import errors
from calc_flow.symbolic.expr import ArrayExpr
from calc_flow.symbolic.native_arrays import _BINARY, _UNARY, value
from calc_flow.symbolic.nodes import CMap
from calc_flow.symbolic.program import _node_name

if TYPE_CHECKING:
    from calc_flow._native_array import ArrayExecutionOptions
    from calc_flow.symbolic.nodes import Node
    from calc_flow.symbolic.program import Program


_POINTWISE = {**_UNARY, **_BINARY}


class _Graph:
    """Assign each distinct input or operation one native graph slot."""

    def __init__(self, program: Program) -> None:
        self.inputs: list[dict[str, object]] = []
        self.nodes: list[dict[str, object]] = []
        self.slots: dict[str, int] = {}
        self.used_inputs: set[str] = set()
        for expression in program.inputs:
            node = expression._node
            name = _node_name(node)
            if node.op.name != "array_input" or value(node.attr("backend")) != "native":
                errors.raise_compile(
                    f"inputs.{name}",
                    errors.UNSUPPORTED_TYPE,
                    "prepared arrays require declared native array_input values",
                )
            self.slots[node.digest] = len(self.inputs)
            self.inputs.append(
                {
                    "name": name,
                    "dtype": value(node.attr("dtype")),
                    "shape": value(node.attr("shape")),
                }
            )

    def reference(self, node: Node) -> dict[str, int]:
        if node.op.name == "array_ta_output":
            (operation,) = node.args
            return {
                "node": self.slots[operation.digest],
                "port": cast(int, value(node.attr("port"))),
            }
        return {"node": self.slots[node.digest], "port": 0}

    def visit(self, node: Node, path: str) -> None:
        if node.op.name == "array_ta_output":
            (node,) = node.args
        if node.digest in self.slots:
            if node.op.name == "array_input":
                self.used_inputs.add(node.digest)
            return
        operation = _operation(node, path)
        for child in node.args:
            self.visit(child, path)
        inputs = [self.reference(child) for child in node.args]
        self.slots[node.digest] = len(self.inputs) + len(self.nodes)
        self.nodes.append({**operation, "inputs": inputs})

    def document(self, program: Program) -> dict[str, object]:
        outputs = []
        for name, expression in program.outputs:
            path = f"outputs.{name}"
            if not isinstance(expression, ArrayExpr):
                errors.raise_compile(
                    path, errors.UNSUPPORTED_TYPE, "expected a native array expression"
                )
            self.visit(expression._node, path)
            outputs.append(self.reference(expression._node))
        for expression in program.inputs:
            node = expression._node
            if node.digest not in self.used_inputs:
                errors.raise_compile(
                    f"inputs.{_node_name(node)}",
                    errors.INVALID_LITERAL,
                    "unconsumed explicit input; remove it from Program.inputs",
                )
        return {"inputs": self.inputs, "nodes": self.nodes, "outputs": outputs}


def _operation(node: Node, path: str) -> dict[str, object]:
    name = node.op.name
    if name in _POINTWISE:
        return {"op": _POINTWISE[name]}
    if name == "array_ta_kernel":
        options = cast(CMap, node.attr("options"))
        return {
            "op": value(node.attr("function")),
            **{key: value(option) for key, option in options.entries},
        }
    if name == "literal":
        literal = value(node.attr("value"))
        if type(literal) in (bool, int, float):
            return {
                "op": "literal",
                "dtype": "bool" if type(literal) is bool else "float64",
                "value": literal,
            }
    if name == "array_input":
        errors.raise_compile(
            f"inputs.{_node_name(node)}",
            errors.UNRESOLVED_TYPE,
            "array_input must match a declaration in Program.inputs",
        )
    errors.raise_compile(
        path,
        errors.UNSUPPORTED_TYPE,
        f"primitive {name!r} is unsupported in a prepared array graph",
    )


def prepare_array_graph(
    program: Program, runtime: Runtime, array_options: ArrayExecutionOptions | None
) -> _native.PreparedArrayGraph:
    if not isinstance(runtime, Runtime):
        raise TypeError("prepare_arrays requires an explicit calc_flow Runtime")
    options = _execution(array_options)
    limits = (options.max_elements, options.max_allocation_bytes)

    def compile_graph() -> _native.PreparedArrayGraph:
        if not any(
            item["kind"] == "native_provider"
            and (item["provider"], item["name"], item["version"])
            == ("native", "array_expr", "1")
            for item in runtime.registration_snapshot()
        ):
            errors.raise_compile(
                "runtime",
                errors.CAPABILITY_MISMATCH,
                "register_native must install the native array factory",
            )
        if not program.outputs:
            errors.raise_compile(
                "outputs", errors.INVALID_LITERAL, "expected at least one array output"
            )
        document = _canonical(_Graph(program).document(program))
        return _native._prepare_array_graph(
            document, tuple(name for name, _ in program.outputs), limits
        )

    return cast(
        _native.PreparedArrayGraph,
        runtime._cached_symbolic_compile(
            ("prepare_arrays", program.fingerprint, limits), compile_graph
        ),
    )
