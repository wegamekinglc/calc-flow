"""Caller-thread sessions for an ordered native array sequence."""

from __future__ import annotations

from types import TracebackType
from typing import TYPE_CHECKING

import pyarrow as pa

from calc_flow._native import Batch, NativeArray, _StreamSession
from calc_flow._native_array import ArrayExecutionOptions, from_arrow
from calc_flow.compute import _require_blocking
from calc_flow.options import _RESTORE_UNSET, _run_options
from calc_flow.pipeline import PipelineBuilder, Runtime
from calc_flow.runtime import ManagedCheckpointRuntime, _runner_config
from calc_flow.session import _session_controls
from calc_flow.symbolic.expr import ArrayExpr
from calc_flow.symbolic.native_arrays import array_sequence_kernel, node_id, value
from calc_flow.symbolic.program import _node_name

if TYPE_CHECKING:
    from calc_flow.options import RunOptions, _ArraySessionKeywords
    from calc_flow.runtime import StreamRuntimeConfig
    from calc_flow.symbolic.nodes import Node


class ArrayStreamSession:
    """Run one native array sequence with synchronous, ordered pushes.

    Create sessions with :meth:`ArrayExpr.session`. Push one native float
    vector at a time to get one aligned float64 vector. Construction and
    checkpointing are blocking. Pushes and finish can run on a thread that
    owns an event loop.
    """

    __slots__ = (
        "_native",
        "_source",
        "_input_id",
        "_output_id",
        "_input_path",
        "_dtype",
    )

    def __init__(self, native: _StreamSession, source: ArrayExpr) -> None:
        self._native = native
        self._source = source
        (self._input_id,) = native.input_ids
        (self._output_id,) = native.output_ids
        self._input_path = f"session.inputs.{_node_name(source._node)}"
        self._dtype = str(value(source._node.attr("dtype")))

    def push(self, values: NativeArray | Batch, /) -> NativeArray:
        """Process a native vector or native array Batch in arrival order."""
        return self._native._push_array(
            self._input_id,
            values,
            self._output_id,
            self._dtype,
            self._input_path,
        )

    def checkpoint(self) -> int:
        """Save the sequence state to configured managed storage."""
        _require_blocking("session.checkpoint")
        return self._native.checkpoint()

    def finish(self) -> NativeArray:
        """Finish the session and return an empty float64 vector."""
        self._native.finish()
        return from_arrow(pa.array([], type=pa.float64()))

    def close(self) -> None:
        """Release the session without flushing. Repeated calls do nothing."""
        self._native.close()

    def __enter__(self) -> ArrayStreamSession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _sequence_input(node: Node) -> Node:
    if node.op.name != "array_sequence":
        raise ValueError(
            "session: expected one rolling mean, EWMA or "
            "rolling standard deviation declaration"
        )
    (source,) = node.args
    if source.op.name != "array_input" or value(source.attr("backend")) != "native":
        raise ValueError("session: expected a direct native array_input")
    if value(source.attr("shape")) != [None]:
        raise ValueError("session: expected a rank-one array_input of unknown length")
    if value(source.attr("dtype")) not in ("float32", "float64"):
        raise ValueError("session: expected a float32 or float64 array_input")
    return source


def _array_session_controls(
    selected: RunOptions,
    *,
    config: StreamRuntimeConfig | None = None,
    checkpoints: ManagedCheckpointRuntime | None = None,
    restore: bool = _RESTORE_UNSET,
) -> tuple[dict[str, int | bool], ManagedCheckpointRuntime | None, bool]:
    if restore is not _RESTORE_UNSET and type(restore) is not bool:
        raise TypeError("session.restore: expected a bool")
    if checkpoints is not None and not isinstance(
        checkpoints, ManagedCheckpointRuntime
    ):
        raise TypeError("session.checkpoints: expected ManagedCheckpointRuntime")
    config, _, checkpoints, restore = _session_controls(
        selected, config=config, checkpoints=checkpoints, restore=restore
    )
    native_config = _runner_config(config)._native()
    if selected.checkpoint_directory is not None:
        if not native_config["checkpointing"]:
            raise ValueError("options.checkpoint_directory requires checkpointing")
        checkpoints = ManagedCheckpointRuntime(selected.checkpoint_directory)
    return native_config, checkpoints, restore


def _open_array_session(
    expression: ArrayExpr,
    runtime: Runtime,
    options: RunOptions | None,
    array_options: ArrayExecutionOptions | None,
    streaming: _ArraySessionKeywords,
) -> ArrayStreamSession:
    _require_blocking("session")
    if not isinstance(runtime, Runtime):
        raise TypeError("session requires an explicit calc_flow Runtime")
    node = expression._node
    source = _sequence_input(node)
    selected = _run_options(
        options, "session", "stream", "checkpoint_directory", "restore"
    )
    native_config, checkpoints, restore = _array_session_controls(selected, **streaming)
    if array_options is not None and not isinstance(
        array_options, ArrayExecutionOptions
    ):
        raise TypeError("array_options must be ArrayExecutionOptions or None")
    limits = ArrayExecutionOptions() if array_options is None else array_options
    kernel = array_sequence_kernel(node)
    provider_options = {
        "ir_version": 1 if kernel["function"] == "ewma" else 4,
        "input_dtype": value(source.attr("dtype")),
        "kernel": kernel,
        "execution": {
            "max_elements": limits.max_elements,
            "max_allocation_bytes": limits.max_allocation_bytes,
        },
    }
    plan = (
        PipelineBuilder("array_session")
        .external(node_id(node), "native", "array_sequence", "1", provider_options)
        .compile_stream(runtime=runtime)
    )
    native = _StreamSession(
        plan._inner,
        native_config,
        {},
        checkpoints=None if checkpoints is None else checkpoints._inner,
        restore=restore,
    )
    return ArrayStreamSession(native, ArrayExpr(source))
