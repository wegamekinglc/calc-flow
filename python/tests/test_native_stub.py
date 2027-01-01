from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from calc_flow import _native


def test_execution_options_stub_uses_opaque_constructor_defaults() -> None:
    stub_path = Path(__file__).resolve().parents[1] / "calc_flow" / "_native.pyi"
    module = ast.parse(stub_path.read_text(encoding="utf-8"))
    execution_options = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "ExecutionOptions"
    )
    constructor = next(
        node
        for node in execution_options.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )

    parameters = constructor.args.posonlyargs + constructor.args.args
    assert [parameter.arg for parameter in parameters] == [
        "self",
        "settings",
        "deadline",
    ]
    settings_default, deadline_default = constructor.args.defaults
    assert isinstance(settings_default, ast.Constant)
    assert settings_default.value is Ellipsis
    assert isinstance(deadline_default, ast.Constant)
    assert deadline_default.value is Ellipsis


def test_continuous_native_stub_matches_registered_runtime_surface() -> None:
    stub_path = Path(__file__).resolve().parents[1] / "calc_flow" / "_native.pyi"
    module = ast.parse(stub_path.read_text(encoding="utf-8"))
    classes = {
        node.name: node for node in module.body if isinstance(node, ast.ClassDef)
    }

    for name in (
        "StreamExecutionPlan",
        "_ManagedCheckpointRuntime",
        "_StreamingRunner",
        "_StreamingJob",
        "StreamingRuntimeError",
        "CheckpointPublicationUnknownError",
    ):
        assert name in classes
        assert hasattr(_native, name)
    assert str(inspect.signature(_native._ManagedCheckpointRuntime)) == "(directory, /)"
    assert str(inspect.signature(_native._StreamingRunner)) == (
        "(plan, sources, sinks, checkpoints, config, static_inputs, *, "
        "window_key_sharding=False)"
    )
    with pytest.raises(TypeError, match="positional-only"):
        _native._ManagedCheckpointRuntime(directory="checkpoint")


def test_native_stub_omits_legacy_continuous_classes() -> None:
    stub_path = Path(__file__).resolve().parents[1] / "calc_flow" / "_native.pyi"
    module = ast.parse(stub_path.read_text(encoding="utf-8"))
    classes = {
        node.name: node for node in module.body if isinstance(node, ast.ClassDef)
    }

    for name in (
        "_ContinuousStreamingRunner",
        "_FileCheckpointStore",
        "_MicroBatchRunner",
    ):
        assert name not in classes
    assert "_StreamingRunner" in classes


def test_session_stubs_match_native_methods() -> None:
    stub_path = Path(__file__).resolve().parents[1] / "calc_flow" / "_native.pyi"
    module = ast.parse(stub_path.read_text(encoding="utf-8"))
    classes = {
        node.name: {
            item.name: item for item in node.body if isinstance(item, ast.FunctionDef)
        }
        for node in module.body
        if isinstance(node, ast.ClassDef)
    }

    for method in (
        "push",
        "_push_table",
        "advance",
        "_advance_table",
        "finish",
        "_finish_table",
    ):
        assert method in classes["_StreamSession"]
        assert hasattr(_native._StreamSession, method)

    for owner, name, result in (
        ("_ArrowResultQueue", "try_next_table", "tuple[str, pa.Table] | None"),
        (
            "_ArrowResultQueue",
            "next_table_async",
            "Awaitable[tuple[str, pa.Table] | None]",
        ),
        ("_StreamSession", "_push_array", "NativeArray"),
    ):
        assert name in classes[owner]
        method = classes[owner][name]
        runtime = getattr(getattr(_native, owner), name)
        assert [arg.arg for arg in method.args.args] == list(
            inspect.signature(runtime).parameters
        )
        assert ast.unparse(method.returns) == result
