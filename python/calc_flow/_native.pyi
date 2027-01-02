from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import Literal, Protocol, TypedDict, final

import pyarrow as pa
from typing_extensions import Never, TypeAlias

from calc_flow._array_ta import (
    BbandsOutputs,
    MinMaxIndexOutputs,
    StochRsiOutputs,
    SupertrendOutputs,
)
from calc_flow.symbolic.query_analysis import QueryAnalysis

def _union_all_queries(query: str, aliases: list[str]) -> str: ...
def _native_relation_query(
    query: str, aliases: list[str]
) -> tuple[str, str] | None: ...
def _asof_join_query(query: str, aliases: list[str]) -> str: ...
def _inner_join_query(query: str, aliases: list[str]) -> str: ...
def _event_window_query(query: str, aliases: list[str]) -> str: ...
def _sql_passthrough_columns(query: str, alias: str) -> str: ...
def _event_window_schema(spec: str, schema: pa.Schema) -> pa.Schema: ...
def _over_query(query: str, aliases: list[str]) -> str: ...
def _over_schema(spec: str, expressions: str, schema: pa.Schema) -> pa.Schema: ...
def _order_query(query: str, aliases: list[str]) -> str: ...
def _order_schema(
    spec: str, by: str, fetch: int | None, schema: pa.Schema
) -> pa.Schema: ...
def _distinct_query(query: str, aliases: list[str]) -> str: ...
def _distinct_schema(spec: str, columns: list[str], schema: pa.Schema) -> pa.Schema: ...

JSONValue: TypeAlias = (
    None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
)
_JSONInput: TypeAlias = (
    None | bool | int | float | str | list["_JSONInput"] | Mapping[str, "_JSONInput"]
)
StreamingFailureReasonCode: TypeAlias = Literal[
    "state_budget_exceeded",
    "join_state_limit_exceeded",
    "join_match_limit_exceeded",
    "join_counter_overflow",
    "join_time_conversion_failed",
    "asof_invalid_input",
    "asof_duplicate_identity",
    "asof_late_row",
    "asof_state_limit_exceeded",
    "asof_workspace_limit_exceeded",
    "asof_output_limit_exceeded",
    "asof_counter_overflow",
    "asof_protocol_error",
]

class _ArrowCStream(Protocol):
    def __arrow_c_stream__(
        self, requested_schema: object | None = None, /
    ) -> object: ...

class CalcFlowError(Exception): ...

class ConfigError(CalcFlowError):
    @property
    def issues(self) -> tuple[dict[str, str], ...]: ...

class CompileError(CalcFlowError):
    query_analysis: QueryAnalysis

class ExecutionError(CalcFlowError): ...
class ProviderError(ExecutionError): ...
class CheckpointError(CalcFlowError): ...
class CancelledError(ExecutionError): ...

@final
class NativeArray:
    @property
    def element_count(self) -> int: ...
    @property
    def dtype(self) -> str: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def estimated_bytes(self) -> int: ...
    @property
    def retained_buffer_bytes(self) -> int: ...
    def __len__(self) -> int: ...
    def to_arrow(self) -> pa.Array: ...
    @property
    def __array_interface__(self) -> dict[str, object]: ...
    def to_numpy(
        self, *, fill_value: float | int | bool | None = None, copy: bool = True
    ) -> object: ...

@final
class PreparedArrayGraph:
    def run(self, bindings: Mapping[str, NativeArray], /) -> dict[str, NativeArray]: ...

def _prepare_array_graph(
    document: str, output_names: Sequence[str], execution: tuple[int, int]
) -> PreparedArrayGraph: ...

@final
class _PreparedBop:
    @property
    def lookback(self) -> int: ...
    def __call__(
        self,
        open: NativeArray,
        high: NativeArray,
        low: NativeArray,
        close: NativeArray,
        /,
    ) -> NativeArray: ...

@final
class _PreparedSma:
    @property
    def lookback(self) -> int: ...
    def __call__(self, values: NativeArray, /) -> NativeArray: ...

@final
class _PreparedBbands:
    @property
    def lookback(self) -> int: ...
    def __call__(self, values: NativeArray, /) -> BbandsOutputs: ...

@final
class _PreparedMinMaxIndex:
    @property
    def lookback(self) -> int: ...
    def __call__(self, values: NativeArray, /) -> MinMaxIndexOutputs: ...

@final
class _PreparedCdlEngulfing:
    @property
    def lookback(self) -> int: ...
    def __call__(
        self,
        open: NativeArray,
        high: NativeArray,
        low: NativeArray,
        close: NativeArray,
        /,
    ) -> NativeArray: ...

@final
class _PreparedSupertrend:
    @property
    def lookback(self) -> int: ...
    def __call__(
        self,
        high: NativeArray,
        low: NativeArray,
        close: NativeArray,
        /,
    ) -> SupertrendOutputs: ...

@final
class _PreparedMavp:
    @property
    def lookback(self) -> int: ...
    def __call__(self, values: NativeArray, periods: NativeArray, /) -> NativeArray: ...

@final
class _PreparedStochRsi:
    @property
    def lookback(self) -> int: ...
    def __call__(self, values: NativeArray, /) -> StochRsiOutputs: ...

def _prepare_ta_mavp(
    min_period: int, max_period: int, execution: tuple[int, int]
) -> _PreparedMavp: ...
def _prepare_ta_stochrsi(
    time_period: int,
    k_window: int,
    smoothing_period: int,
    execution: tuple[int, int],
    result_type: type[StochRsiOutputs],
) -> _PreparedStochRsi: ...
def _prepare_ta_minmaxindex(
    time_period: int,
    execution: tuple[int, int],
    result_type: type[MinMaxIndexOutputs],
) -> _PreparedMinMaxIndex: ...
def _prepare_ta_cdlengulfing(execution: tuple[int, int]) -> _PreparedCdlEngulfing: ...
def _prepare_ta_bop(execution: tuple[int, int]) -> _PreparedBop: ...
def _prepare_ta_sma(time_period: int, execution: tuple[int, int]) -> _PreparedSma: ...
def _prepare_ta_bbands(
    time_period: int,
    nb_dev_up: float,
    nb_dev_dn: float,
    execution: tuple[int, int],
    result_type: type[BbandsOutputs],
) -> _PreparedBbands: ...
def _prepare_ta_supertrend(
    time_period: int,
    multiplier: float,
    execution: tuple[int, int],
    result_type: type[SupertrendOutputs],
) -> _PreparedSupertrend: ...
def _native_array_from_numpy(values: object) -> NativeArray: ...
def _native_array_from_bytes(
    values: bytes, dtype: str, shape: list[int]
) -> NativeArray: ...
def _native_array_from_arrow(values: pa.Array, shape: list[int]) -> NativeArray: ...
def _native_array_reduce(
    array: NativeArray,
    operation: str,
    options: tuple[bool, int | None, bool],
    max_elements: int,
    max_allocation_bytes: int,
    ddof: int | None = None,
) -> NativeArray: ...
def _native_array_ewma(
    array: NativeArray,
    span: int,
    min_periods: int,
    max_elements: int,
    max_allocation_bytes: int,
) -> NativeArray: ...
def _native_array_macd_components(
    array: NativeArray,
    options: tuple[int, int, int, int, int],
    max_elements: int,
    max_allocation_bytes: int,
) -> tuple[NativeArray, NativeArray, NativeArray]: ...
def _native_array_rsi(
    array: NativeArray,
    period: int,
    max_elements: int,
    max_allocation_bytes: int,
) -> NativeArray: ...
def _native_array_atr(
    high: NativeArray,
    low: NativeArray,
    close: NativeArray,
    period: int,
    max_elements: int,
    max_allocation_bytes: int,
) -> NativeArray: ...
def _native_array_rolling_mean(
    array: NativeArray,
    window: int,
    min_periods: int,
    max_elements: int,
    max_allocation_bytes: int,
) -> NativeArray: ...
def _native_array_rolling_std(
    array: NativeArray,
    window: int,
    min_periods: int,
    ddof: int,
    max_elements: int,
    max_allocation_bytes: int,
) -> NativeArray: ...
def _native_array_unary(
    array: NativeArray,
    operation: str,
    max_elements: int,
    max_allocation_bytes: int,
) -> NativeArray: ...
def _native_array_binary(
    left: NativeArray,
    right: NativeArray,
    operation: str,
    max_elements: int,
    max_allocation_bytes: int,
) -> NativeArray: ...
def _native_array_where(
    condition: NativeArray,
    if_true: NativeArray,
    if_false: NativeArray,
    max_elements: int,
    max_allocation_bytes: int,
) -> NativeArray: ...
def _native_array_matmul(
    left: NativeArray, right: NativeArray, max_elements: int, max_allocation_bytes: int
) -> NativeArray: ...
def _native_array_reshape(
    array: NativeArray, shape: list[int], max_elements: int, max_allocation_bytes: int
) -> NativeArray: ...
def _native_array_transpose(
    array: NativeArray, max_elements: int, max_allocation_bytes: int
) -> NativeArray: ...

class StreamingRuntimeError(CalcFlowError):
    @property
    def category(self) -> str: ...
    @property
    def reason_code(self) -> StreamingFailureReasonCode | None: ...
    @property
    def message(self) -> str: ...
    @property
    def job_id(self) -> int | None: ...
    @property
    def epoch(self) -> int | None: ...
    @property
    def checkpoint_phase(self) -> str | None: ...
    @property
    def component_kind(self) -> str | None: ...
    @property
    def component_id(self) -> str | None: ...
    @property
    def diagnostic_id(self) -> int | None: ...
    @property
    def position(self) -> int: ...

class CheckpointPublicationUnknownError(StreamingRuntimeError): ...

def _ordered_event_time(
    batch: Batch, column: str, previous: int | None
) -> int | None: ...

@final
class _ArrowSource:
    @staticmethod
    def _complete_ticks(
        batch: Batch, max_rows: int, max_bytes: int, event_time: str
    ) -> _ArrowSource: ...
    def __init__(
        self,
        batch: Batch,
        max_rows: int,
        max_bytes: int,
        ordered_column: str | None = ...,
    ) -> None: ...

@final
class _ArrowResultQueue:
    def __init__(self, capacity: int, /) -> None: ...
    def seal(self) -> None: ...
    def try_next(self) -> tuple[str, Batch] | None: ...
    def try_next_table(self) -> tuple[str, pa.Table] | None: ...
    def next_table_async(self) -> Awaitable[tuple[str, pa.Table] | None]: ...
    def next_async(self) -> Awaitable[tuple[str, Batch] | None]: ...
    def close_async(self) -> Awaitable[None]: ...

@final
class _ArrowResultSink:
    def __init__(self, queue: _ArrowResultQueue, name: str, /) -> None: ...

@final
class ExecutionOptions:
    def __init__(
        self,
        settings: Mapping[str, _JSONInput] | None = ...,
        deadline: datetime | None = ...,
    ) -> None: ...
    @property
    def settings(self) -> dict[str, JSONValue]: ...
    @property
    def deadline(self) -> datetime | None: ...

@final
class ProviderContext:
    def __new__(cls) -> Never:
        """Engine-created; application construction is not public API."""
        ...
    @property
    def settings(self) -> dict[str, JSONValue]: ...
    @property
    def deadline(self) -> datetime | None: ...

class _ExecutionCancellation(Protocol):
    def cancel(self) -> None: ...

class Batch:
    @staticmethod
    def from_pyarrow(
        table: pa.Table | pa.RecordBatch | pa.RecordBatchReader | _ArrowCStream,
        metadata: Mapping[str, object] | None = None,
        *,
        active_entities: int | None = None,
    ) -> Batch: ...
    @staticmethod
    def from_array(
        array: object,
        *,
        backend: str,
        metadata: Mapping[str, object] | None = None,
        active_entities: int | None = None,
    ) -> Batch: ...
    @staticmethod
    def _from_external(
        object: object, backend: str, len: int, metadata: Mapping[str, object]
    ) -> Batch:
        """Build an internal Python-provider batch; this is not a stable public API."""
        ...
    def _replace_array(self, array: object) -> Batch:
        """Replace a Python-provider batch array while preserving its metadata."""
        ...
    def _replace_table(self, table: pa.Table | pa.RecordBatch) -> Batch:
        """Replace a table batch payload while preserving its metadata."""
        ...
    def _with_metadata_from(
        self, source: Batch, updates: Mapping[str, object]
    ) -> Batch:
        """Copy source metadata and merge updates without a source JSON round trip."""
        ...
    @staticmethod
    def _new_owned_numpy(shape: Sequence[int], dtype: str) -> tuple[object, object]:
        """Allocate private Rust-owned NumPy storage."""
        ...
    @staticmethod
    def _from_owned_array(
        array: object,
        *,
        backend: str,
        token: object | None,
        metadata: Mapping[str, object],
    ) -> Batch:
        """Adopt a trusted provider result; this is not a stable public API."""
        ...

    def to_pyarrow(self) -> pa.Table: ...
    def _arrow_schema(self) -> pa.Schema:
        """Export only the table schema without copying or exporting Arrow buffers."""
        ...
    def _strip_arrow_metadata(self) -> Batch | None:
        """Strip top-level Arrow schema and field metadata in Rust without FFI."""
        ...
    @property
    def array(self) -> object: ...
    @property
    def backend(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def num_rows(self) -> int: ...
    @property
    def metadata(self) -> dict[str, object]: ...

class Runtime:
    def __init__(self) -> None: ...
    @staticmethod
    def _single_worker() -> Runtime: ...
    def _worker_threads(self) -> int: ...
    def _register_native_array(self) -> None:
        """Atomically register four lifecycle entries for three native identities."""
        ...
    def register_provider(
        self,
        provider: str,
        name: str,
        version: str,
        callback: object,
        *,
        accepts_context: bool = False,
    ) -> None: ...
    def _register_mapping_provider(
        self,
        provider: str,
        name: str,
        version: str,
        callback: object,
        *,
        input_ports: Sequence[tuple[str, str]],
        output_ports: Sequence[tuple[str, str]],
        accepts_context: bool = False,
    ) -> None: ...
    def _register_stateless_stream_provider(
        self,
        provider: str,
        name: str,
        version: str,
        callback: object,
        *,
        microbatch_invariant: bool,
        deterministic: bool,
        replay_safe: bool,
    ) -> None: ...
    def _register_stateless_stream_mapping_provider(
        self,
        provider: str,
        name: str,
        version: str,
        callback: object,
        *,
        input_ports: Sequence[tuple[str, str]],
        output_ports: Sequence[tuple[str, str]],
        microbatch_invariant: bool,
        deterministic: bool,
        replay_safe: bool,
    ) -> None: ...
    def register_scalar_udf(
        self,
        *,
        provider: str,
        name: str,
        version: str,
        input_types: Sequence[str],
        return_type: str,
        volatility: str,
        function: Callable[..., object],
    ) -> None: ...
    def register_kafka_decoder(
        self,
        *,
        name: str,
        version: str,
        function: Callable[[bytes], object],
    ) -> None: ...
    def catalog(self) -> list[dict[str, object]]: ...
    def _analyze_query_graph(self, declaration: str) -> str:
        """Analyze declarations with update_semantics; return report v2/r4."""
        ...
    def _infer_sql_schema(
        self,
        query: str,
        schemas: Mapping[str, pa.Schema],
        aggregate_output: str | None = ...,
    ) -> pa.Schema: ...
    def _plan_union_all(self, query: str, schemas: Mapping[str, pa.Schema]) -> str: ...
    def validation_report(self, project_json: str) -> dict[str, object]: ...
    def compile_batch_project(
        self, project_json: str
    ) -> ExecutionPlan | _BatchConnectorPlan: ...
    def compile_batch_connector_project(
        self, project_json: str
    ) -> _BatchConnectorPlan: ...
    def compile_project(self, project_json: str) -> ExecutionPlan:
        """Compile project-v3, including rolling cumulative summary declarations."""
        ...
    def compile_stream_project(
        self, project_json: str, delivery: Mapping[str, str]
    ) -> StreamExecutionPlan: ...
    def _compile_stream_connector_results(
        self, project_json: str
    ) -> StreamExecutionPlan: ...
    def _compile_stream_graph_project(
        self, project_json: str, delivery: Mapping[str, str]
    ) -> StreamExecutionPlan: ...

class _BatchConnectorPlan:
    @property
    def fingerprint(self) -> str: ...
    @property
    def output(self) -> str: ...
    def collect(
        self, *, options: ExecutionOptions | None = None
    ) -> tuple[asyncio.Future[Batch], _ExecutionCancellation]: ...
    def write(
        self, operation_id: str, *, options: ExecutionOptions | None = None
    ) -> tuple[asyncio.Future[dict[str, object]], _ExecutionCancellation]: ...
    def verify(self, operation_id: str) -> asyncio.Future[dict[str, object]]: ...

class ExecutionPlan:
    @property
    def name(self) -> str: ...
    @property
    def fingerprint(self) -> str: ...
    @property
    def external_inputs(self) -> tuple[str, ...]: ...
    @property
    def external_outputs(self) -> tuple[str, ...]: ...
    def execute(
        self,
        inputs: dict[str, Batch],
        *,
        options: ExecutionOptions | None = None,
    ) -> RunResult: ...
    def execute_async(
        self,
        inputs: dict[str, Batch],
        *,
        options: ExecutionOptions | None = None,
    ) -> Awaitable[RunResult]: ...
    def _execute_async_cancellable(
        self,
        inputs: dict[str, Batch],
        *,
        options: ExecutionOptions | None = None,
    ) -> tuple[asyncio.Future[RunResult], _ExecutionCancellation]: ...
    def snapshot_async(self) -> Awaitable[dict[str, object]]: ...
    def restore_async(self, state_json: str) -> Awaitable[None]: ...
    def reset_async(self) -> Awaitable[None]: ...

class StreamExecutionPlan:
    def validate_runtime_config(self, config: Mapping[str, int | bool]) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def fingerprint(self) -> str: ...
    @property
    def source_binding_ids(self) -> tuple[str, ...]: ...
    @property
    def static_input_ids(self) -> tuple[str, ...]: ...
    @property
    def sink_binding_ids(self) -> tuple[str, ...]: ...
    @property
    def requirements(self) -> dict[str, str]: ...

@final
class _ManagedCheckpointRuntime:
    def __init__(self, directory: str, /) -> None: ...

@final
class _StreamSession:
    def __init__(
        self,
        plan: StreamExecutionPlan,
        config: Mapping[str, int | bool],
        watermarks: Mapping[str, Mapping[str, object]],
        *,
        checkpoints: _ManagedCheckpointRuntime | None = ...,
        restore: bool = ...,
    ) -> None: ...
    def checkpoint(self) -> int: ...
    def push(
        self, input: str, batch: object, watermark_micros: int | None = ...
    ) -> dict[str, list[pa.RecordBatch]]: ...
    def _push_array(
        self,
        input: str,
        values: object,
        output: str,
        expected_dtype: str,
        input_path: str,
    ) -> NativeArray: ...
    def _push_table(
        self,
        input: str,
        batch: object,
        output: str,
        watermark_micros: int | None = ...,
        input_path: str | None = ...,
    ) -> pa.Table | None: ...
    def advance(
        self, input: str, watermark_micros: int
    ) -> dict[str, list[pa.RecordBatch]]: ...
    def _advance_table(
        self, input: str, output: str, watermark_micros: int
    ) -> pa.Table | None: ...
    def finish(self) -> dict[str, list[pa.RecordBatch]]: ...
    def _finish_table(self, output: str) -> pa.Table | None: ...
    def close(self) -> None: ...
    @property
    def input_ids(self) -> tuple[str, ...]: ...
    @property
    def output_ids(self) -> tuple[str, ...]: ...

@final
class _StreamingRunner:
    def __init__(
        self,
        plan: StreamExecutionPlan,
        sources: Mapping[str, object],
        sinks: Mapping[str, Sequence[object]],
        checkpoints: _ManagedCheckpointRuntime | None,
        config: Mapping[str, int | bool],
        static_inputs: Mapping[str, object],
        *,
        window_key_sharding: bool = False,
    ) -> None: ...
    def preflight_checkpoint_async(
        self, root: str
    ) -> Awaitable[tuple[int, int, int, bool, int, int, int, int]]: ...
    def validate_operator_state_async(
        self, root: str
    ) -> Awaitable[
        tuple[
            tuple[int, int, int, bool, int, int, int, int],
            dict[str, Literal["passed", "failed", "not_covered"]],
        ]
    ]: ...
    def start_async(self) -> Awaitable[_StreamingJob]: ...
    def _wait_start_cleanup_async(self) -> Awaitable[None]: ...
    def _release_roots(self) -> None: ...

@final
class _StreamingJob:
    @property
    def id(self) -> int: ...
    def status(self) -> dict[str, object]: ...
    def trigger_checkpoint_async(self) -> Awaitable[int]: ...
    def shutdown_async(self) -> Awaitable[dict[str, object]]: ...
    def cancel_async(self) -> Awaitable[dict[str, object]]: ...
    def wait_async(self) -> Awaitable[dict[str, object]]: ...
    def _release_roots(self) -> None: ...
    def _enable_callback_profiling(self) -> None: ...
    def _take_callback_profile(self) -> str: ...

class _FileProjectStore:
    def __init__(self, directory: str) -> None: ...
    def create(self, project_json: str) -> Awaitable[None]: ...
    def put(self, project_json: str) -> Awaitable[None]: ...
    def get(self, project_id: str) -> Awaitable[str]: ...
    def list(self) -> Awaitable[list[str]]: ...
    def delete(self, project_id: str) -> Awaitable[None]: ...

def import_project_json(document: bytes) -> str: ...
def import_project_yaml(document: bytes) -> str: ...
def export_project_json(project_json: str) -> str: ...
def export_project_yaml(project_json: str) -> str: ...

class _NodeTiming(TypedDict):
    duration_ns: int
    input_rows: dict[str, int]
    output_rows: dict[str, int]

class _DataFusionMetric(TypedDict):
    query_id: int
    node_id: str | None
    runtime_acquire_ns: int
    session_state_create_ns: int
    input_adapter_ns: int
    table_register_ns: int
    sql_parse_ns: int
    logical_planning_ns: int
    physical_planning_ns: int
    physical_planning_count: int
    planning_ns: int
    stream_open_ns: int
    execution_to_first_batch_ns: int
    execution_remaining_ns: int
    execution_ns: int
    collect_ns: int
    output_arrow_wrap_ns: int
    audit_ns: int
    metrics_traversal_ns: int
    logical_plan_string_ns: int
    physical_plan_string_ns: int
    batch_envelope_ns: int
    run_result_ns: int
    physical_metric_count: int
    output_partition_count: int
    output_partition_rows: list[int]
    window_partition_count: int
    window_partition_rows: list[int]
    spill_bytes: int
    elapsed_compute_ns: int
    window_compute_ns: int
    repartition_sort_compute_ns: int
    window_operator_count: int
    repartition_operator_count: int
    sort_operator_count: int
    coalesce_operator_count: int
    output_rows: int
    configured_batch_size: int
    parallelism_mode: Literal["fixed", "auto", "auto_rows", "auto_plan"]
    configured_target_partitions: int
    requested_target_partitions: int
    effective_target_partitions: int
    available_parallelism: int
    max_partitions: int
    min_rows_per_partition: int
    small_rows_threshold: int
    parallelism_decision_reused: bool
    decision_input_rows: int
    decision_active_entities: int | None
    decision_active_entities_source: str
    input_rows: int
    active_entities: int | None
    active_entities_source: str
    partition_limit_reason: str
    rolling_rewrite_enabled: bool
    diagnostics_collected: bool
    rolling_candidate_windows: int
    rolling_rewritten_windows: int
    rolling_fallback_reasons: list[str]
    logical_plan: str
    physical_plan: str

class RunResult:
    @property
    def outputs(self) -> dict[str, Batch]: ...
    @property
    def metadata(self) -> dict[str, str]: ...
    @property
    def node_timings(self) -> dict[str, _NodeTiming]: ...
    @property
    def datafusion_metrics(self) -> list[_DataFusionMetric]: ...

def project_json_schema() -> str: ...
def validate_project_json(project_json: str) -> str: ...
def version() -> str: ...
def registered_connectors() -> list[dict[str, object]]: ...
def _native_array_capability() -> dict[str, object]: ...
def _infer_native_array_program(program_json: str) -> str: ...
def _native_array_capabilities() -> list[dict[str, object]]:
    """Return array_expr, array_sequence and table_array descriptor records."""
    ...
