from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import os
import sys
import threading
from collections.abc import (
    Awaitable,
    Callable,
    ItemsView,
    Iterator,
    KeysView,
    Mapping,
    Sequence,
    ValuesView,
)
from copy import deepcopy
from dataclasses import field, replace
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NoReturn,
    Protocol,
    TypedDict,
    TypeVar,
    Union,
)

from calc_flow import _native
from calc_flow._compat import StrEnum, TypeAliasType, dataclass
from calc_flow.options import RunOptions, _legacy_option, _run_options
from calc_flow.store import _copy_json_value

if TYPE_CHECKING:
    from calc_flow.compute import TableData
    from calc_flow.pipeline import StreamExecutionPlan

JSONValue = TypeAliasType(
    "JSONValue",
    Union[None, bool, int, float, str, list["JSONValue"], dict[str, "JSONValue"]],
)
StreamingFailureReasonCode = TypeAliasType(
    "StreamingFailureReasonCode",
    Literal[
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
    ],
)
T = TypeVar("T")
UTC = timezone.utc
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


async def _raise_after_cancellation_cleanup(
    cleanup: Awaitable[object], cancellation: asyncio.CancelledError
) -> NoReturn:
    async def run_cleanup() -> None:
        await cleanup

    cleanup_task = asyncio.create_task(run_cleanup())
    while not cleanup_task.done():
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            continue
    try:
        cleanup_task.result()
    except BaseException as cleanup_error:
        raise cleanup_error from cancellation
    raise cancellation


async def _finish_cleanup(cleanup: Awaitable[object]) -> None:
    """Finish already-linearized terminal cleanup despite observer cancellation."""

    owner = asyncio.current_task()

    async def run_cleanup() -> None:
        await cleanup

    cleanup_task = asyncio.create_task(run_cleanup())
    while not cleanup_task.done():
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            if owner is not None and hasattr(owner, "uncancel"):
                while owner.cancelling():
                    owner.uncancel()
            continue
    cleanup_task.result()


class ReplayPositioning(StrEnum):
    """Replay protocol implemented by a stream source."""

    EXACT_PAUSE_REPORT_AND_SEEK = "exact_pause_report_and_seek"
    UNSUPPORTED = "unsupported"


class NativeWatermarkCapability(StrEnum):
    """Native watermark behavior declared by a stream source."""

    NEVER_EMITS = "never_emits"
    EMITS_NATIVE = "emits_native"
    RUNTIME_TOGGLEABLE = "runtime_toggleable"
    UNKNOWN = "unknown"


class SourceDeliveryCapability(StrEnum):
    """Whether admitted source events can be lost before observation."""

    LOSSLESS = "lossless"
    LOSSY = "lossy"


@dataclass(frozen=True, slots=True)
class SourceProvidedWatermarks:
    pass


@dataclass(frozen=True, slots=True)
class BoundedOutOfOrderness:
    event_time_column: str
    max_out_of_orderness: timedelta
    emit_interval: timedelta
    idle_timeout: timedelta | None = None


@dataclass(frozen=True, slots=True)
class DisabledWatermarks:
    idle_timeout: timedelta | None = None


WatermarkPolicy = TypeAliasType(
    "WatermarkPolicy",
    Union[SourceProvidedWatermarks, BoundedOutOfOrderness, DisabledWatermarks],
)


@dataclass(frozen=True, slots=True)
class OrdinaryDelivery:
    pass


@dataclass(frozen=True, slots=True)
class EpochIdempotentDelivery:
    mechanism: str
    retention: Literal["bounded", "unbounded"]


@dataclass(frozen=True, slots=True)
class TransactionalDelivery:
    pass


SinkDelivery = TypeAliasType(
    "SinkDelivery",
    Union[OrdinaryDelivery, EpochIdempotentDelivery, TransactionalDelivery],
)


class _IsolatedMappingView:
    __slots__ = ()
    _mapping: Mapping[str, Any]

    if sys.version_info >= (3, 10):

        @property
        def mapping(self) -> Mapping[str, Any]:
            return self._mapping


class _IsolatedKeysView(_IsolatedMappingView, KeysView[str]):
    __slots__ = ()

    def __reversed__(self) -> Iterator[str]:
        return reversed(self._mapping)


class _IsolatedItemsView(_IsolatedMappingView, ItemsView[str, Any]):
    __slots__ = ()

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, tuple) or tuple.__len__(item) != 2:
            return False
        key, value = tuple.__iter__(item)
        missing = object()
        stored = self._mapping.get(key, missing)
        return stored is not missing and (stored is value or stored == value)

    def __reversed__(self) -> Iterator[tuple[str, Any]]:
        for key in reversed(self._mapping):
            yield key, self._mapping[key]


class _IsolatedValuesView(_IsolatedMappingView, ValuesView[Any]):
    __slots__ = ()

    def __reversed__(self) -> Iterator[Any]:
        for key in reversed(self._mapping):
            yield self._mapping[key]


_IMMUTABLE_JSON_SCALARS = (type(None), bool, int, float, str)


def _isolate_json_value(value: Any) -> Any:
    if type(value) in _IMMUTABLE_JSON_SCALARS:
        return value
    return deepcopy(value)


class _IsolatedJsonMapping(Mapping[str, Any]):
    """Own a normalized JSON tree and isolate every value read."""

    __slots__ = ("_data",)

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return _isolate_json_value(self._data[key])

    def get(self, key: str, default: Any = None) -> Any:
        missing = object()
        value = self._data.get(key, missing)
        return default if value is missing else _isolate_json_value(value)

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __reversed__(self) -> Iterator[str]:
        return reversed(self._data)

    def __repr__(self) -> str:
        return repr(self._data)

    def keys(self) -> _IsolatedKeysView:
        return _IsolatedKeysView(MappingProxyType(self))

    def items(self) -> _IsolatedItemsView:
        return _IsolatedItemsView(MappingProxyType(self))

    def values(self) -> _IsolatedValuesView:
        return _IsolatedValuesView(MappingProxyType(self))

    def copy(self) -> dict[str, Any]:
        return {key: _isolate_json_value(value) for key, value in self._data.items()}

    def __or__(self, other: Any) -> Any:
        return self.copy() | other

    def __ror__(self, other: Any) -> Any:
        return other | self.copy()


def _frozen_json_mapping(value: Mapping[str, object], label: str) -> Mapping[str, Any]:
    copied = _copy_json_value(dict(value), root_mapping=True, label=label)
    return MappingProxyType(_IsolatedJsonMapping(copied))


@dataclass(frozen=True, slots=True)
class Cursor:
    """Owned or unbound immutable source replay position."""

    order: bytes
    payload: Mapping[str, Any]
    source_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.order) is not bytes:
            raise TypeError("cursor order must be bytes")
        if not self.order:
            raise ValueError("cursor order must not be empty")
        if self.source_id is not None and (
            not isinstance(self.source_id, str) or not self.source_id
        ):
            raise TypeError("cursor source_id must be a non-empty string or None")
        object.__setattr__(
            self, "payload", _frozen_json_mapping(self.payload, "cursor payload")
        )


class SourceBoundedness(StrEnum):
    """An authoritative fixed finite cut, independent of replay or batch limits."""

    BOUNDED = "bounded"
    UNBOUNDED = "unbounded"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class SourceCapabilities:
    """Source capability descriptor sampled once before connector open."""

    replay_positioning: ReplayPositioning
    delivery: SourceDeliveryCapability
    max_batch_rows: int
    max_batch_bytes: int
    schema: object | None = None
    native_watermarks: NativeWatermarkCapability = (
        NativeWatermarkCapability.EMITS_NATIVE
    )

    boundedness: SourceBoundedness = SourceBoundedness.UNKNOWN

    def __post_init__(self) -> None:
        if not isinstance(self.boundedness, SourceBoundedness):
            raise TypeError("boundedness must be a SourceBoundedness value")
        if not isinstance(self.replay_positioning, ReplayPositioning):
            raise TypeError("replay_positioning must be a ReplayPositioning value")
        if not isinstance(self.delivery, SourceDeliveryCapability):
            raise TypeError("delivery must be a SourceDeliveryCapability value")
        for name in ("max_batch_rows", "max_batch_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.native_watermarks, NativeWatermarkCapability):
            raise TypeError(
                "native_watermarks must be a NativeWatermarkCapability value"
            )


@dataclass(frozen=True, slots=True)
class Data:
    """One source batch paired with its replay cursor."""

    batch: _native.Batch
    cursor: Cursor

    def __post_init__(self) -> None:
        if not isinstance(self.batch, _native.Batch):
            raise TypeError("data batch must be a calc_flow.Batch")
        if not isinstance(self.cursor, Cursor):
            raise TypeError("data cursor must be a calc_flow.Cursor")


@dataclass(frozen=True, slots=True)
class Watermark:
    """Timezone-aware source-native event-time watermark."""

    at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.at, datetime) or self.at.utcoffset() is None:
            raise ValueError("watermark datetime must be timezone-aware")
        object.__setattr__(self, "at", self.at.astimezone(UTC))


@dataclass(frozen=True, slots=True)
class Idle:
    pass


SourceEvent = TypeAliasType("SourceEvent", Union[Data, Watermark, Idle])


@dataclass(frozen=True, slots=True)
class SinkRecovery:
    epoch: int
    terminal: bool
    delivery: SinkDelivery
    pre_commit: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "pre_commit",
            _frozen_json_mapping(self.pre_commit, "sink recovery pre_commit"),
        )


def _require_async_methods(
    connector: object, kind: str, methods: Sequence[str]
) -> None:
    for method in methods:
        callback = getattr(connector, method, None)
        if callback is None or not inspect.iscoroutinefunction(callback):
            raise TypeError(f"{kind}.{method} must be declared with async def")


def _duration_micros(value: timedelta, name: str) -> int:
    if not isinstance(value, timedelta):
        raise TypeError(f"{name} must be a datetime.timedelta")
    micros = (
        value.days * 86_400_000_000 + value.seconds * 1_000_000 + value.microseconds
    )
    if micros < 0:
        raise ValueError(f"{name} must not be negative")
    return micros


def _datetime_micros(value: datetime) -> int:
    normalized = value if value.tzinfo is UTC else value.astimezone(UTC)
    delta = normalized - _UTC_EPOCH
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


class StreamSource(Protocol):
    """Async-only source connector consumed by a continuous runner."""

    def capabilities(self) -> SourceCapabilities: ...
    async def open(self, cursor: Cursor | None) -> None: ...
    async def next(self) -> Data | Watermark | Idle | None: ...
    async def close(self) -> None: ...


class StreamSink(Protocol):
    """Async-only ordinary at-least-once sink connector."""

    async def open(self) -> None: ...
    async def write(self, batch: _native.Batch) -> None: ...
    async def close(self) -> None: ...


class TransactionalStreamSink(Protocol):
    """Async-only transactional or epoch-idempotent sink connector."""

    async def open(self) -> None: ...
    async def begin_epoch(self, epoch: int) -> None: ...
    async def write(self, batch: _native.Batch) -> None: ...
    async def pre_commit(self, epoch: int) -> Mapping[str, JSONValue]: ...
    async def commit(self, epoch: int, pre_commit: Mapping[str, JSONValue]) -> None: ...
    async def abort(
        self, epoch: int, pre_commit: Mapping[str, JSONValue] | None
    ) -> None: ...
    async def recover(self, recovery: SinkRecovery) -> None: ...
    async def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class SourceBinding:
    """Own a source connector and its immutable watermark policy."""

    source: StreamSource | _native._ArrowSource = field(repr=False)
    watermark_policy: WatermarkPolicy = field(default_factory=SourceProvidedWatermarks)

    def __init__(
        self,
        source: StreamSource | _native._ArrowSource,
        *,
        watermark_policy: WatermarkPolicy | None = None,
    ) -> None:
        if not isinstance(source, _native._ArrowSource):
            if not callable(getattr(source, "capabilities", None)):
                raise TypeError("source.capabilities must be callable")
            _require_async_methods(source, "source", ("open", "next", "close"))
        selected = (
            SourceProvidedWatermarks() if watermark_policy is None else watermark_policy
        )
        if not isinstance(
            selected,
            (SourceProvidedWatermarks, BoundedOutOfOrderness, DisabledWatermarks),
        ):
            raise TypeError("watermark_policy is not a supported watermark policy")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "watermark_policy", selected)

    @classmethod
    def from_arrow(
        cls,
        data: TableData,
        *,
        budget: EdgeBudget | None = None,
        watermark_policy: WatermarkPolicy | None = None,
    ) -> SourceBinding:
        """Import materialized Arrow once; each runner owns a native bounded cursor.

        Accept Table, RecordBatch or table Batch. Buffers stay shared and read-only.
        The binding retains its imported buffers for reuse; each job releases its
        own references on close. No durable replay or source-native watermarks.
        """
        return _arrow_source_binding(
            data,
            EdgeBudget() if budget is None else budget,
            DisabledWatermarks() if watermark_policy is None else watermark_policy,
        )

    @classmethod
    def from_complete_ticks(
        cls,
        data: TableData,
        *,
        event_time: str,
        budget: EdgeBudget | None = None,
    ) -> SourceBinding:
        """Pack a materialized table into batches of complete timestamps.

        The event time must be a non-null, nondecreasing microsecond timestamp.
        The native source coalesces Arrow chunks within the row and byte limits
        and emits a watermark at the last timestamp of every batch. A timestamp
        that cannot fit alone is rejected. No durable replay is provided.
        """
        from calc_flow.compute import _arrow_table

        if not isinstance(event_time, str) or not event_time:
            raise ValueError("source.complete_ticks.event_time: expected column name")
        limits = EdgeBudget() if budget is None else budget
        if not isinstance(limits, EdgeBudget):
            raise TypeError("source.complete_ticks.budget: expected EdgeBudget")
        batch = (
            data
            if isinstance(data, _native.Batch)
            else _native.Batch.from_pyarrow(_arrow_table(data, "source.complete_ticks"))
        )
        source = _native._ArrowSource._complete_ticks(
            batch, limits.max_rows, limits.max_bytes, event_time
        )
        return cls(source, watermark_policy=SourceProvidedWatermarks())

    def _native_capabilities(self) -> dict[str, object]:
        value = self.source.capabilities()
        if not isinstance(value, SourceCapabilities):
            raise TypeError("source.capabilities() must return SourceCapabilities")
        return {
            "replay_positioning": value.replay_positioning.value,
            "delivery": value.delivery.value,
            "max_batch_rows": value.max_batch_rows,
            "max_batch_bytes": value.max_batch_bytes,
            "schema": value.schema,
            "native_watermarks": value.native_watermarks.value,
            "boundedness": value.boundedness.value,
        }

    def _native_policy(self) -> dict[str, object]:
        policy = self.watermark_policy
        if isinstance(policy, SourceProvidedWatermarks):
            return {"kind": "source_provided"}
        if isinstance(policy, BoundedOutOfOrderness):
            if not policy.event_time_column:
                raise ValueError("event_time_column must not be empty")
            return {
                "kind": "bounded_out_of_orderness",
                "event_time_column": policy.event_time_column,
                "max_out_of_orderness_micros": _duration_micros(
                    policy.max_out_of_orderness, "max_out_of_orderness"
                ),
                "emit_interval_micros": _duration_micros(
                    policy.emit_interval, "emit_interval"
                ),
                "idle_timeout_micros": (
                    None
                    if policy.idle_timeout is None
                    else _duration_micros(policy.idle_timeout, "idle_timeout")
                ),
            }
        return {
            "kind": "disabled",
            "idle_timeout_micros": (
                None
                if policy.idle_timeout is None
                else _duration_micros(policy.idle_timeout, "idle_timeout")
            ),
        }

    async def _native_open(
        self,
        source_id: str | None,
        order: bytes | None,
        payload: Mapping[str, object] | None,
    ) -> None:
        cursor = (
            None
            if order is None
            else Cursor(order, {} if payload is None else payload, source_id)
        )
        await self.source.open(cursor)

    async def _native_next(self) -> tuple[object, ...] | None:
        value = await self.source.next()
        if value is None:
            return None
        if isinstance(value, Data):
            return (
                "data",
                value.batch,
                value.cursor.source_id,
                value.cursor.order,
                dict(value.cursor.payload),
            )
        if isinstance(value, Watermark):
            return ("watermark", _datetime_micros(value.at))
        if isinstance(value, Idle):
            return ("idle",)
        raise TypeError("source.next() must return Data, Watermark, Idle, or None")

    async def _native_close(self) -> None:
        await self.source.close()


_ORIGINAL_SOURCE_NATIVE_NEXT = SourceBinding._native_next


def _arrow_source_binding(
    data: TableData,
    budget: EdgeBudget,
    policy: WatermarkPolicy,
    ordered_column: str | None = None,
) -> SourceBinding:
    from calc_flow.compute import _arrow_table

    if not isinstance(budget, EdgeBudget):
        raise TypeError("source.arrow.budget: expected EdgeBudget")
    if isinstance(policy, SourceProvidedWatermarks):
        raise ValueError(
            "source.arrow: materialized input cannot emit native watermarks"
        )
    if isinstance(data, _native.Batch) and data.kind == "table":
        batch = data
    else:
        batch = _native.Batch.from_pyarrow(_arrow_table(data, "source.arrow"))
    source = _native._ArrowSource(
        batch, budget.max_rows, budget.max_bytes, ordered_column
    )
    return SourceBinding(source, watermark_policy=policy)


@dataclass(frozen=True, slots=True)
class SinkBinding:
    """Own a named sink connector and frozen delivery evidence."""

    sink_id: str
    sink: object = field(repr=False)
    delivery: SinkDelivery

    @classmethod
    def ordinary(
        cls, sink_id: str, sink: StreamSink | _native._ArrowResultSink
    ) -> SinkBinding:
        if not isinstance(sink, _native._ArrowResultSink):
            _require_async_methods(sink, "sink", ("open", "write", "close"))
        return cls(sink_id, sink, OrdinaryDelivery())

    @classmethod
    def transactional(cls, sink_id: str, sink: TransactionalStreamSink) -> SinkBinding:
        _require_async_methods(
            sink,
            "sink",
            (
                "open",
                "begin_epoch",
                "write",
                "pre_commit",
                "commit",
                "abort",
                "recover",
                "close",
            ),
        )
        return cls(sink_id, sink, TransactionalDelivery())

    @classmethod
    def epoch_idempotent(
        cls,
        sink_id: str,
        sink: TransactionalStreamSink,
        *,
        mechanism: str,
        retention: Literal["bounded", "unbounded"],
    ) -> SinkBinding:
        binding = cls.transactional(sink_id, sink)
        if not mechanism:
            raise ValueError("mechanism must not be empty")
        if retention not in ("bounded", "unbounded"):
            raise ValueError("retention must be 'bounded' or 'unbounded'")
        return cls(
            binding.sink_id,
            binding.sink,
            EpochIdempotentDelivery(mechanism, retention),
        )

    def __post_init__(self) -> None:
        if not isinstance(self.sink_id, str) or not self.sink_id:
            raise TypeError("sink_id must be a non-empty string")

    def _native_descriptor(self) -> dict[str, object]:
        if isinstance(self.delivery, OrdinaryDelivery):
            return {"kind": "ordinary"}
        if isinstance(self.delivery, TransactionalDelivery):
            return {"kind": "transactional"}
        return {
            "kind": "epoch_idempotent",
            "mechanism": self.delivery.mechanism,
            "retention": self.delivery.retention,
        }

    async def _native_open(self) -> None:
        await self.sink.open()

    async def _native_write(self, batch: _native.Batch) -> None:
        await self.sink.write(batch)

    async def _native_begin_epoch(self, epoch: int) -> None:
        await self.sink.begin_epoch(epoch)

    async def _native_pre_commit(self, epoch: int) -> dict[str, Any]:
        value = await self.sink.pre_commit(epoch)
        return dict(_frozen_json_mapping(value, "sink pre_commit"))

    async def _native_commit(
        self, epoch: int, pre_commit: Mapping[str, object]
    ) -> None:
        await self.sink.commit(
            epoch, _frozen_json_mapping(pre_commit, "sink pre_commit")
        )

    async def _native_abort(
        self, epoch: int, pre_commit: Mapping[str, object] | None
    ) -> None:
        copied = (
            None
            if pre_commit is None
            else _frozen_json_mapping(pre_commit, "sink pre_commit")
        )
        await self.sink.abort(epoch, copied)

    async def _native_recover(
        self,
        epoch: int,
        terminal: bool,
        delivery: Mapping[str, object],
        pre_commit: Mapping[str, object],
    ) -> None:
        kind = delivery["kind"]
        if kind == "ordinary":
            selected: SinkDelivery = OrdinaryDelivery()
        elif kind == "transactional":
            selected = TransactionalDelivery()
        else:
            selected = EpochIdempotentDelivery(
                str(delivery["mechanism"]),
                delivery["retention"],  # type: ignore[arg-type]
            )
        await self.sink.recover(SinkRecovery(epoch, terminal, selected, pre_commit))

    async def _native_close(self) -> None:
        await self.sink.close()


_ORIGINAL_SINK_NATIVE_WRITE = SinkBinding._native_write


@dataclass(frozen=True, slots=True)
class EdgeBudget:
    """Per-edge row backpressure with an optional explicit byte ceiling.

    Defaults allow one million queued rows and impose no byte ceiling below
    the native address-space limit. Explicit row budgets may exceed one
    million; both dimensions must fit the native address space. This does not
    limit total process memory.
    """

    max_rows: int = 1_000_000
    max_bytes: int = 2 * sys.maxsize + 1

    def __post_init__(self) -> None:
        for name in ("max_rows", "max_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class StateBudget:
    """Limit SQL input rows/bytes or compact groups/owned bytes, by config field."""

    max_rows: int
    max_bytes: int

    def __post_init__(self) -> None:
        for name in ("max_rows", "max_bytes"):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value <= 9_007_199_254_740_991:
                raise ValueError(f"{name} must be a positive JSON-safe integer")


@dataclass(frozen=True, slots=True)
class StreamRuntimeConfig:
    """Immutable runtime tuning excluded from the plan fingerprint.

    ``checkpointing=None`` selects the entrypoint's default mode: convenience
    streams run without checkpoints and an explicit ``StreamingRunner``
    checkpoints. ``True`` or ``False`` selects the mode explicitly. Disabled
    jobs omit snapshots and recovery bookkeeping, require ordinary sinks and
    provide best-effort delivery.
    ``sql_state_budget`` caps cumulative accepted aggregate input, including
    compact execution. ``sql_compact_state_budget`` caps each aggregate node's
    live groups and conservative owned state bytes, including candidate copies
    and cached checkpoints. It requires compact execution; input/output and
    serialization scratch use separate reservations. ``sql_snapshot_state_budget``
    limits relation rows and owned state bytes per snapshot SQL node.
    Aligned snapshots count all pending cuts and default to 1,000,000 rows
    and 64 MiB. Owned state includes candidates and cached segments.
    ``sql_replacement_state_budget`` is required for ordinary aggregates that
    consume complete snapshots under latest_relation. It also charges prepared
    output and is incompatible with compact-only state. These are not RSS limits.
    """

    checkpoint_interval: timedelta = timedelta(seconds=60)
    checkpoint_timeout: timedelta = timedelta(minutes=10)
    edge_budget: EdgeBudget = EdgeBudget()
    retained_epochs: int = 2
    checkpoint_inflight_max_bytes: int = 1 << 30
    sql_state_budget: StateBudget | None = None
    checkpointing: bool | None = None
    sql_compact_state_budget: StateBudget | None = None
    sql_snapshot_state_budget: StateBudget | None = None
    sql_replacement_state_budget: StateBudget | None = None

    def _native(self) -> dict[str, int | bool]:
        # Entrypoints resolve the mode first; unresolved lowering keeps the
        # explicit-runner default so the native layer only receives bools.
        checkpointing = _checkpointing_mode(self.checkpointing, True)
        if not isinstance(self.edge_budget, EdgeBudget):
            raise TypeError("edge_budget must be a calc_flow.EdgeBudget")
        if type(self.retained_epochs) is not int or self.retained_epochs <= 0:
            raise ValueError("retained_epochs must be a positive integer")
        if (
            type(self.checkpoint_inflight_max_bytes) is not int
            or not 0 < self.checkpoint_inflight_max_bytes <= 9_007_199_254_740_991
        ):
            raise ValueError(
                "checkpoint_inflight_max_bytes must be a positive JSON-safe integer"
            )
        budgets = (
            ("sql_state", self.sql_state_budget, "max_rows"),
            ("sql_compact_state", self.sql_compact_state_budget, "max_groups"),
            ("sql_snapshot_state", self.sql_snapshot_state_budget, "max_rows"),
            ("sql_replacement_state", self.sql_replacement_state_budget, "max_rows"),
        )
        for name, budget, _ in budgets:
            if budget is not None and not isinstance(budget, StateBudget):
                raise TypeError(
                    f"{name}_budget must be a calc_flow.StateBudget or None"
                )
        values = {
            "checkpointing": checkpointing,
            "checkpoint_interval_micros": _duration_micros(
                self.checkpoint_interval, "checkpoint_interval"
            ),
            "checkpoint_timeout_micros": _duration_micros(
                self.checkpoint_timeout, "checkpoint_timeout"
            ),
            "edge_max_rows": self.edge_budget.max_rows,
            "edge_max_bytes": self.edge_budget.max_bytes,
            "retained_epochs": self.retained_epochs,
            "checkpoint_inflight_max_bytes": self.checkpoint_inflight_max_bytes,
        }
        for name, budget, rows_key in budgets:
            if budget is not None:
                values[f"{name}_{rows_key}"] = budget.max_rows
                values[f"{name}_max_bytes"] = budget.max_bytes
        return values


class ManagedCheckpointRuntime:
    """Capture one local root for managed state and manifest storage."""

    __slots__ = ("_inner",)

    def __init__(self, directory: os.PathLike[str] | str, /) -> None:
        path = os.fspath(directory)
        if not isinstance(path, str):
            raise TypeError("checkpoint directory must resolve to a string path")
        self._inner = _native._ManagedCheckpointRuntime(path)


@dataclass(frozen=True, slots=True)
class StreamingError:
    """Payload-safe structured terminal error projection."""

    category: str
    reason_code: StreamingFailureReasonCode | None
    message: str
    job_id: int | None
    epoch: int | None
    checkpoint_phase: str | None
    component_kind: str | None
    component_id: str | None
    diagnostic_id: int | None
    position: int


@dataclass(frozen=True, slots=True)
class JobOutcome:
    """Immutable terminal outcome returned by job lifecycle methods."""

    state: str
    cause: str
    completed_epoch: int | None
    errors: tuple[StreamingError, ...]


class OutputDeliveryStatus(TypedDict):
    requested: Literal["best_effort", "at_least_once", "exactly_once"]
    effective: Literal["best_effort", "at_least_once", "exactly_once"]


class JobStatus(TypedDict):
    job_id: int
    state: Literal[
        "running",
        "draining",
        "completed",
        "cancelled",
        "failed",
        "recovery_required",
    ]
    terminal_cause: str | None
    delivery: dict[str, OutputDeliveryStatus]
    task_count: int
    task_errors: int
    metrics_overflowed: bool
    watermark_micros: int | None
    edges: dict[str, dict[str, object]]
    sources: dict[str, dict[str, object]]
    operators: dict[str, dict[str, object]]
    sinks: dict[str, dict[str, object]]
    stream_joins: dict[str, StreamJoinStatus]
    stream_asof_joins: dict[str, StreamAsofJoinStatus]
    rolling_metrics: dict[str, RollingMetrics]
    checkpoint: dict[str, object]


class RollingCallbackMetrics(TypedDict):
    """Lifetime attempted work and exclusive elapsed stages in nanoseconds."""

    started: int
    succeeded: int
    failed: int
    cancelled: int
    interrupted: int
    callback_duration_ns: int
    input_validation_duration_ns: int
    ordering_proof_duration_ns: int
    entity_resolution_duration_ns: int
    state_preparation_duration_ns: int
    numeric_update_duration_ns: int
    history_maintenance_duration_ns: int
    arrow_output_duration_ns: int
    budget_preparation_duration_ns: int
    send_wait_duration_ns: int
    other_duration_ns: int
    input_rows: int
    order_proof_rows: int
    resolved_rows: int
    touched_entities: int
    copied_entities: int
    numeric_rows: int
    numeric_lanes_started: int
    numeric_parallel_rows: int
    history_charge_scalar_rows: int
    history_charge_columnar_chunks: int
    history_append_rows_prepared: int
    history_evict_rows_prepared: int
    numeric_serial_calls: int
    numeric_general_calls: int
    numeric_parallel_calls: int
    parallel_fallback_no_work_client: int
    parallel_fallback_small_batch: int
    parallel_fallback_unsupported_plan: int
    parallel_fallback_cpu_limit: int
    parallel_fallback_prepared_ineligible: int
    parallel_fallback_lane_partition_rejected: int
    parallel_fallback_owner_busy: int
    parallel_fallback_owner_already_used: int
    parallel_fallback_generation_exhausted: int
    parallel_fallback_scratch_unrepresentable: int
    history_rows_materialized: int
    scalar_value_conversions: int
    output_rows_prepared: int
    output_chunks_prepared: int


class RollingMetrics(TypedDict):
    """Payload-free Native observations for this job, independent of checkpoints."""

    data: RollingCallbackMetrics
    watermark: RollingCallbackMetrics
    end: RollingCallbackMetrics
    overflowed: bool


class StreamJoinSideStatus(TypedDict):
    retained_rows: int
    retained_bytes: int
    evicted_rows: int
    late_rows: int
    late_affected_batches: int
    max_lateness_micros: int | None
    null_event_time_rows: int
    null_key_rows: int
    watermark_micros: int | None
    idle: bool
    ended: bool


class StreamJoinStatus(TypedDict):
    left: StreamJoinSideStatus
    right: StreamJoinSideStatus
    emitted_match_rows: int
    state_limit_failures: int
    match_limit_failures: int


class StreamAsofJoinSideStatus(TypedDict):
    accepted_rows: int
    late_rows: int
    duplicate_rows: int
    watermark_micros: int | None
    idle: bool
    ended: bool


class StreamAsofJoinStatus(TypedDict):
    left: StreamAsofJoinSideStatus
    right: StreamAsofJoinSideStatus
    pending_left_rows: int
    retained_right_rows: int
    identity_only_rows: int
    state_rows: int
    state_bytes: int
    emitted_left_rows: int
    matched_rows: int
    unmatched_rows: int
    evicted_right_rows: int
    state_limit_failures: int
    workspace_limit_failures: int
    output_limit_failures: int
    output_watermark_micros: int | None


def _outcome(value: Mapping[str, object]) -> JobOutcome:
    errors = tuple(StreamingError(**error) for error in value["errors"])  # type: ignore[arg-type]
    return JobOutcome(
        state=str(value["state"]),
        cause=str(value["cause"]),
        completed_epoch=value["completed_epoch"],  # type: ignore[arg-type]
        errors=errors,
    )


def _reject_active_loop(method: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"{method}() cannot run inside an event loop; use {method}_async()"
    )


class _BlockingEventLoop:
    __slots__ = ("_active", "_closed", "_loop", "_ready", "_stopping", "_thread")

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._active = 0
        self._closed = threading.Event()
        self._stopping = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="calc-flow-continuous",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            self._loop.close()
            self._closed.set()

    async def _invoke(self, factory: Callable[[], Awaitable[T]]) -> T:
        return await factory()

    def _submit(
        self, factory: Callable[[], Awaitable[T]]
    ) -> concurrent.futures.Future[T]:
        if self._closed.is_set() or self._stopping.is_set():
            raise RuntimeError("the calc-flow continuous event loop is closed")
        self._active += 1
        try:
            future = asyncio.run_coroutine_threadsafe(self._invoke(factory), self._loop)
        except BaseException:
            self._active -= 1
            raise
        future.add_done_callback(self._submission_finished)
        return future

    def _submission_finished(self, _future: concurrent.futures.Future[object]) -> None:
        self._active -= 1
        if self._active == 0 and self._stopping.is_set() and not self._closed.is_set():
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._loop.stop)

    def stopping(self) -> bool:
        return self._stopping.is_set() or self._closed.is_set()

    def run(self, factory: Callable[[], Awaitable[T]]) -> T:
        return self._submit(factory).result()

    async def run_async(self, factory: Callable[[], Awaitable[T]]) -> T:
        if self.owns_current_thread():
            return await factory()
        return await asyncio.wrap_future(self._submit(factory))

    def close_after(
        self,
        factory: Callable[[], Awaitable[object]],
        release: Callable[[], object],
    ) -> None:
        async def invoke() -> object:
            try:
                await factory()
            finally:
                release()

        try:
            future = self._submit(invoke)
        except RuntimeError:
            release()
            return
        future.add_done_callback(lambda _future: self._request_stop())

    def owns_current_thread(self) -> bool:
        return threading.current_thread() is self._thread

    def _request_stop(self) -> None:
        if self._closed.is_set() or self._stopping.is_set():
            return
        self._stopping.set()
        if self._active:
            return
        try:
            if self.owns_current_thread():
                self._loop.stop()
            else:
                self._loop.call_soon_threadsafe(self._loop.stop)
        except RuntimeError:
            if not self._closed.is_set():
                raise

    def close(self) -> None:
        self._request_stop()
        if not self.owns_current_thread():
            self._thread.join()

    async def close_async(self) -> None:
        if self.owns_current_thread():
            self._request_stop()
            return
        await asyncio.to_thread(self.close)


class StreamingJob:
    """Sole lifecycle owner returned after a streaming runner starts."""

    __slots__ = ("_blocking_loop", "_inner", "_release_task", "__weakref__")

    def __init__(
        self,
        inner: _native._StreamingJob,
        blocking_loop: _BlockingEventLoop | None = None,
    ) -> None:
        self._inner = inner
        self._blocking_loop = blocking_loop
        self._release_task: asyncio.Task[None] | None = None

    def _run_blocking(
        self,
        factory: Callable[[], Awaitable[T]],
        method: str,
        *,
        terminal: bool = False,
    ) -> T:
        _reject_active_loop(method)
        loop = self._blocking_loop
        if loop is not None and loop.stopping():
            loop.close()
            if self._blocking_loop is loop:
                self._blocking_loop = None
            loop = None
        if loop is None:
            return asyncio.run(factory())
        try:
            return loop.run(factory)
        finally:
            if terminal:
                loop.close()
                self._blocking_loop = None

    def _schedule_release_after_terminal(self) -> None:
        task = self._release_task
        if task is not None and not task.done():
            return

        async def release() -> None:
            try:
                await self._inner.wait_async()
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            finally:
                self._inner._release_roots()

        task = asyncio.ensure_future(release())
        self._release_task = task
        task.add_done_callback(self._clear_release_task)

    def _clear_release_task(self, task: asyncio.Task[None]) -> None:
        if self._release_task is task:
            self._release_task = None

    async def _run_terminal_async(
        self, factory: Callable[[], Awaitable[Mapping[str, object]]]
    ) -> JobOutcome:
        loop = self._blocking_loop
        if loop is not None and loop.stopping() and not loop.owns_current_thread():
            await _finish_cleanup(loop.close_async())
            if self._blocking_loop is loop:
                self._blocking_loop = None
            loop = None
        if loop is None or loop.owns_current_thread():
            try:
                value = await factory()
            except asyncio.CancelledError:
                if loop is not None:
                    loop.close_after(self._inner.wait_async, self._inner._release_roots)
                else:
                    self._schedule_release_after_terminal()
                raise
        else:
            try:
                value = await loop.run_async(factory)
            except asyncio.CancelledError:
                loop.close_after(self._inner.wait_async, self._inner._release_roots)
                raise
        self._inner._release_roots()
        if loop is not None and not loop.owns_current_thread():
            self._blocking_loop = None
            await _finish_cleanup(loop.close_async())
        return _outcome(value)

    @property
    def id(self) -> int:
        return self._inner.id

    def status(self) -> JobStatus:
        """Return a fresh CPU-local status snapshot; safe inside an event loop."""
        return self._inner.status()

    async def trigger_checkpoint_async(self) -> int:
        """Request and await one durable checkpoint epoch."""
        return await self._inner.trigger_checkpoint_async()

    def trigger_checkpoint(self) -> int:
        return self._run_blocking(self.trigger_checkpoint_async, "trigger_checkpoint")

    async def shutdown_async(self) -> JobOutcome:
        """Drain the job, publish terminal progress, and await cleanup."""
        return await self._run_terminal_async(self._inner.shutdown_async)

    def shutdown(self) -> JobOutcome:
        return self._run_blocking(self.shutdown_async, "shutdown", terminal=True)

    async def cancel_async(self) -> JobOutcome:
        """Cancel the job and await bounded connector cleanup."""
        return await self._run_terminal_async(self._inner.cancel_async)

    def cancel(self) -> JobOutcome:
        return self._run_blocking(self.cancel_async, "cancel", terminal=True)

    async def wait_async(self) -> JobOutcome:
        """Observe terminal completion without changing job state."""
        return await self._run_terminal_async(self._inner.wait_async)

    def wait(self) -> JobOutcome:
        return self._run_blocking(self.wait_async, "wait", terminal=True)

    def __del__(self) -> None:
        loop = self._blocking_loop
        if loop is None:
            return
        self._blocking_loop = None
        try:
            loop.close_after(self._inner.cancel_async, self._inner._release_roots)
        except BaseException:
            loop.close()


def _runner_sources(
    sources: Mapping[str, SourceBinding],
) -> dict[str, SourceBinding]:
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of source bindings")
    copied = dict(sources)
    if not all(
        isinstance(name, str) and isinstance(binding, SourceBinding)
        for name, binding in copied.items()
    ):
        raise TypeError("sources must map strings to SourceBinding values")
    return copied


def _runner_sinks(
    sinks: Mapping[str, Sequence[SinkBinding]],
) -> dict[str, tuple[SinkBinding, ...]]:
    if not isinstance(sinks, Mapping):
        raise TypeError("sinks must be a mapping of sink bindings")
    copied = {output: tuple(bindings) for output, bindings in sinks.items()}
    if not all(
        isinstance(output, str)
        and all(isinstance(binding, SinkBinding) for binding in bindings)
        for output, bindings in copied.items()
    ):
        raise TypeError("sinks must map strings to SinkBinding sequences")
    return copied


def _runner_static_inputs(
    static_inputs: Mapping[str, _native.Batch] | None,
) -> dict[str, _native.Batch]:
    if static_inputs is None:
        return {}
    if not isinstance(static_inputs, Mapping):
        raise TypeError("static_inputs must be a mapping of calc_flow.Batch values")
    copied = dict(static_inputs)
    if not all(
        isinstance(name, str) and isinstance(batch, _native.Batch)
        for name, batch in copied.items()
    ):
        raise TypeError("static_inputs must be a mapping of calc_flow.Batch values")
    return copied


def _runner_config(config: StreamRuntimeConfig | None) -> StreamRuntimeConfig:
    selected = StreamRuntimeConfig() if config is None else config
    if not isinstance(selected, StreamRuntimeConfig):
        raise TypeError("config must be a calc_flow.StreamRuntimeConfig or None")
    return selected


def _checkpointing_mode(value: object, default: bool) -> bool:
    if value is None:
        return default
    if type(value) is not bool:
        raise TypeError("checkpointing must be a bool or None")
    return value


def _resolved_config(
    config: StreamRuntimeConfig | None, default: bool
) -> StreamRuntimeConfig:
    """Return ``config`` with ``checkpointing=None`` resolved to ``default``."""
    selected = _runner_config(config)
    mode = _checkpointing_mode(selected.checkpointing, default)
    if selected.checkpointing is mode:
        return selected
    return replace(selected, checkpointing=mode)


def _runner_checkpoints(
    checkpoints: ManagedCheckpointRuntime | None,
    directory: str | None,
    enabled: bool,
) -> ManagedCheckpointRuntime | None:
    if directory is not None:
        if not enabled:
            raise ValueError("options.checkpoint_directory requires checkpointing")
        checkpoints = ManagedCheckpointRuntime(directory)
    if enabled and not isinstance(checkpoints, ManagedCheckpointRuntime):
        raise TypeError("checkpoints must be a calc_flow.ManagedCheckpointRuntime")
    if not enabled and checkpoints is not None:
        raise ValueError("checkpoints must be None when checkpointing is disabled")
    return checkpoints


def _validate_window_key_sharding(enabled: bool) -> None:
    if type(enabled) is not bool:
        raise TypeError("window_key_sharding must be a bool")


@dataclass(frozen=True, slots=True)
class CheckpointVerificationStats:
    """Totals for distinct physical checkpoint files, including shared packs."""

    objects: int
    bytes: int
    partition_indexes: int
    pages: int


@dataclass(frozen=True, slots=True)
class CheckpointPreflightReport:
    """The selected runner checkpoint and its verified object totals."""

    report_version: int
    epoch: int
    next_epoch: int
    runtime_config_changed: bool
    verification: CheckpointVerificationStats


class OperatorStateValidation(StrEnum):
    """Offline decode result for a single compiled operator."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_COVERED = "not_covered"


@dataclass(frozen=True, slots=True)
class OperatorStateValidationReport:
    """Verified checkpoint and per-operator results, keyed by compiled ID."""

    checkpoint: CheckpointPreflightReport
    operators: Mapping[str, OperatorStateValidation]


def _checkpoint_report(
    result: tuple[int, int, int, bool, int, int, int, int],
) -> CheckpointPreflightReport:
    version, epoch, next_epoch, changed, objects, size, indexes, pages = result
    return CheckpointPreflightReport(
        version,
        epoch,
        next_epoch,
        changed,
        CheckpointVerificationStats(objects, size, indexes, pages),
    )


class StreamingRunner:
    """One-shot source-driven continuous runner owning all bindings.

    Checkpointing is on unless ``config.checkpointing=False``: enabled jobs
    require managed checkpoint storage and disabled jobs require
    ``checkpoints=None``. Mode is fixed for the job's lifetime.

    Set ``window_key_sharding=True`` for a supported keyed tumbling Window.
    Qualifying batches use four lanes and share the serial Window checkpoint format.
    """

    __slots__ = ("_inner", "_operation", "__weakref__")

    def __init__(
        self,
        plan: StreamExecutionPlan,
        sources: Mapping[str, SourceBinding] | None = None,
        sinks: Mapping[str, Sequence[SinkBinding]] | None = None,
        checkpoints: ManagedCheckpointRuntime | None = None,
        *,
        options: RunOptions | None = None,
        config: StreamRuntimeConfig | None = None,
        static_inputs: Mapping[str, _native.Batch] | None = None,
        window_key_sharding: bool = False,
    ) -> None:
        from calc_flow.pipeline import StreamExecutionPlan

        if not isinstance(plan, StreamExecutionPlan):
            raise TypeError("plan must be a calc_flow.StreamExecutionPlan")
        controls = _run_options(
            options, "StreamingRunner", "stream", "checkpoint_directory"
        )
        config = _legacy_option("stream", controls.stream, config)
        directory = controls.checkpoint_directory
        if directory is not None and checkpoints is not None:
            raise TypeError(
                "options.checkpoint_directory was also provided through checkpoints"
            )
        settings = plan._project_settings
        if settings is not None:
            if any(
                value is not None
                for value in (sources, sinks, checkpoints, config, directory)
            ):
                raise TypeError(
                    "connector-backed project plans own sources, sinks, checkpoints, "
                    "and runtime config"
                )
            sources = {}
            sinks = {}
            checkpoints = ManagedCheckpointRuntime(settings.state_root)
            config = StreamRuntimeConfig(
                checkpoint_interval=timedelta(
                    milliseconds=settings.checkpoint_interval_ms
                ),
                edge_budget=EdgeBudget(
                    settings.max_batch_rows, settings.max_batch_bytes
                ),
                retained_epochs=settings.retained_epochs,
                checkpointing=True,
            )
        if not isinstance(sources, Mapping):
            raise TypeError("sources must be a mapping of source bindings")
        if not isinstance(sinks, Mapping):
            raise TypeError("sinks must be a mapping of sink bindings")
        selected_config = _resolved_config(config, True)
        _validate_window_key_sharding(window_key_sharding)
        native_config = selected_config._native()
        checkpoints = _runner_checkpoints(
            checkpoints, directory, selected_config.checkpointing
        )
        self._inner = _native._StreamingRunner(
            plan._inner,
            _runner_sources(sources),
            _runner_sinks(sinks),
            None if checkpoints is None else checkpoints._inner,
            native_config,
            _runner_static_inputs(static_inputs),
            window_key_sharding=window_key_sharding,
        )
        self._operation = threading.Lock()

    async def preflight_checkpoint_async(
        self, root: str | os.PathLike[str]
    ) -> CheckpointPreflightReport:
        """Check runner identity and object integrity against a stable offline root.

        A managed, unstarted runner is required. Preflight performs no checkpoint
        writes or connector callbacks. Startup still checks cursor positioning,
        state decoding, and sink recovery. Concurrent preflight or startup on
        this runner raises RuntimeError. Cancellation waits for the active read
        to settle before the runner can be used again.
        """
        result = await self._preflight(root, self._inner.preflight_checkpoint_async)
        return _checkpoint_report(result)

    async def validate_operator_state_async(
        self, root: str | os.PathLike[str]
    ) -> OperatorStateValidationReport:
        """Verify a stable offline checkpoint and decode supported operator state.

        Inspect every entry in ``operators``. Paged rolling means, snapshot SQL
        and native ASOF decode in isolation. Opaque rolling state, ASOF source
        replay and other unsupported operators are ``not_covered``. Identity,
        manifest or opaque version, terminal progress and integrity errors
        raise. Decoder failures appear as ``failed``. No connector is opened or
        state written. Cancellation waits for the check to settle and release
        the runner, including any blocking reads.
        """
        checkpoint, operators = await self._preflight(
            root, self._inner.validate_operator_state_async
        )
        return OperatorStateValidationReport(
            _checkpoint_report(checkpoint),
            MappingProxyType(
                {
                    key: OperatorStateValidation(value)
                    for key, value in operators.items()
                }
            ),
        )

    async def _preflight(
        self, root: str | os.PathLike[str], check: Callable[[str], Awaitable[T]]
    ) -> T:
        if not self._operation.acquire(blocking=False):
            raise RuntimeError("another streaming runner operation is in progress")
        try:
            operation = asyncio.ensure_future(check(os.fspath(root)))
            try:
                return await asyncio.shield(operation)
            except asyncio.CancelledError as cancellation:
                await _raise_after_cancellation_cleanup(
                    asyncio.gather(operation, return_exceptions=True), cancellation
                )
        finally:
            self._operation.release()

    async def start_async(self) -> StreamingJob:
        """Consume this runner and asynchronously launch one owning job."""
        if not self._operation.acquire(blocking=False):
            raise RuntimeError("another streaming runner operation is in progress")
        try:
            try:
                native = await self._inner.start_async()
                job = StreamingJob(native)
                self._inner._ack_start_result(native)
                return job
            except asyncio.CancelledError as cancellation:
                await _raise_after_cancellation_cleanup(
                    self._inner._wait_start_cleanup_async(), cancellation
                )
        finally:
            self._inner._release_roots()
            self._operation.release()

    def start(self) -> StreamingJob:
        """Start outside an event loop using the guarded blocking facade."""
        _reject_active_loop("start")
        loop = _BlockingEventLoop()
        try:
            job = loop.run(self.start_async)
        except BaseException:
            loop.close()
            raise
        job._blocking_loop = loop
        return job
