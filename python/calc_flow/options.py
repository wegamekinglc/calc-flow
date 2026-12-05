"""Immutable options for compiling and executing table calculations."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypedDict, TypeVar, cast

from typing_extensions import Unpack

from calc_flow._compat import dataclass
from calc_flow._native import ExecutionOptions

if TYPE_CHECKING:
    from calc_flow.runtime import (
        ManagedCheckpointRuntime,
        StreamRuntimeConfig,
        WatermarkPolicy,
    )
    from calc_flow.symbolic.query_analysis import PortabilityRequest


class _DataFusionSettings(TypedDict, total=False):
    batch_size: int
    target_partitions: int
    parallelism_mode: Literal["fixed", "auto", "auto_rows", "auto_plan"]
    max_partitions: int
    min_rows_per_partition: int
    small_rows_threshold: int
    enable_rolling_rewrite: bool
    collect_diagnostics: bool


@dataclass(frozen=True, slots=True)
class DataFusionConfig:
    """DataFusion planning and execution settings for a compiled graph.

    The default fixed policy uses one partition. The opt-in automatic modes
    limit parallelism using the host and graph or input statistics.
    """

    batch_size: int = 8_192
    target_partitions: int = 1
    parallelism_mode: Literal["fixed", "auto", "auto_rows", "auto_plan"] = "fixed"
    max_partitions: int = 32
    min_rows_per_partition: int = 65_536
    small_rows_threshold: int = 10_001
    enable_rolling_rewrite: bool = True
    collect_diagnostics: bool = True

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "target_partitions",
            "max_partitions",
            "min_rows_per_partition",
            "small_rows_threshold",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be a positive integer")
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.parallelism_mode) is not str:
            raise TypeError("parallelism_mode must be a string")
        if self.parallelism_mode not in {"fixed", "auto", "auto_rows", "auto_plan"}:
            raise ValueError(
                "parallelism_mode must be fixed, auto, auto_rows, or auto_plan"
            )
        for name in ("enable_rolling_rewrite", "collect_diagnostics"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be an exact bool")

    def _document(self) -> dict[str, object]:
        return asdict(self)


# Preserve the difference between omitting restore and explicitly passing False.
_RESTORE_UNSET = cast("bool", object())


class _StreamKeywords(TypedDict, total=False):
    config: StreamRuntimeConfig | None
    watermarks: WatermarkPolicy | Mapping[str, WatermarkPolicy] | None


class _ArraySessionKeywords(TypedDict, total=False):
    config: StreamRuntimeConfig | None
    checkpoints: ManagedCheckpointRuntime | None
    restore: bool


class _SessionKeywords(_StreamKeywords, total=False):
    checkpoints: ManagedCheckpointRuntime | None
    restore: bool


def _stream_controls(
    *,
    config: StreamRuntimeConfig | None = None,
    watermarks: WatermarkPolicy | Mapping[str, WatermarkPolicy] | None = None,
) -> tuple[
    StreamRuntimeConfig | None, WatermarkPolicy | Mapping[str, WatermarkPolicy] | None
]:
    return config, watermarks


class _RunOptionValues(TypedDict, total=False):
    execution: ExecutionOptions | None
    datafusion: DataFusionConfig | None
    stream: StreamRuntimeConfig | None
    watermarks: WatermarkPolicy | Mapping[str, WatermarkPolicy] | None
    checkpoint_directory: str | os.PathLike[str] | None
    portability: PortabilityRequest | None


_RUN_OPTION_KEYS = frozenset(_RunOptionValues.__annotations__)


def _check_runtime_configs(
    execution: ExecutionOptions | None,
    datafusion: DataFusionConfig | None,
    stream: StreamRuntimeConfig | None,
) -> None:
    if execution is not None and type(execution) is not ExecutionOptions:
        raise TypeError("options.execution must be a calc_flow.ExecutionOptions")
    if datafusion is not None and not isinstance(datafusion, DataFusionConfig):
        raise TypeError("options.datafusion must be a calc_flow.DataFusionConfig")
    if stream is not None:
        from calc_flow.runtime import StreamRuntimeConfig

        if not isinstance(stream, StreamRuntimeConfig):
            raise TypeError("options.stream must be a calc_flow.StreamRuntimeConfig")


def _restore_value(restore: bool, copied: bool | None) -> bool | None:
    value = copied if restore is _RESTORE_UNSET else restore
    if restore is None or (value is not None and type(value) is not bool):
        raise TypeError("options.restore must be a bool")
    return value


def _checkpoint_path(directory: str | os.PathLike[str]) -> str:
    path = os.fspath(directory)
    if not isinstance(path, str):
        raise TypeError("options.checkpoint_directory must resolve to a string path")
    return path


@dataclass(frozen=True, slots=True, init=False)
class RunOptions:
    """Options shared by the batch and streaming execution entry points.

    Configure DataFusion before compiling a symbolic graph. Execution settings
    apply to batch runs. Stream tuning, watermark policies, and checkpoint
    storage apply to the streaming entry points that own them.
    """

    execution: ExecutionOptions | None = None
    datafusion: DataFusionConfig | None = None
    stream: StreamRuntimeConfig | None = None
    watermarks: WatermarkPolicy | Mapping[str, WatermarkPolicy] | None = None
    checkpoint_directory: str | None = None
    portability: PortabilityRequest | None = None
    # The stored field is passed by dataclasses.replace. The effective property
    # stays boolean and participates in duplicate checks through this field.
    _restore: bool | None = field(default=None, repr=False)

    def __init__(
        self,
        *,
        restore: bool = _RESTORE_UNSET,
        _restore: bool | None = None,
        **values: Unpack[_RunOptionValues],
    ) -> None:
        if values and not _RUN_OPTION_KEYS.issuperset(values):
            unknown = min(values.keys() - _RUN_OPTION_KEYS)
            raise TypeError(
                f"RunOptions got an unexpected keyword argument {unknown!r}"
            )
        resolved_restore = _restore_value(restore, _restore)
        execution = values.get("execution")
        datafusion = values.get("datafusion")
        stream = values.get("stream")
        if values:
            _check_runtime_configs(execution, datafusion, stream)
        watermarks = values.get("watermarks")
        if isinstance(watermarks, Mapping):
            watermarks = MappingProxyType(dict(watermarks))
        checkpoint_directory = values.get("checkpoint_directory")
        object.__setattr__(self, "execution", execution)
        object.__setattr__(self, "datafusion", datafusion)
        object.__setattr__(self, "stream", stream)
        object.__setattr__(self, "watermarks", watermarks)
        object.__setattr__(
            self,
            "checkpoint_directory",
            None
            if checkpoint_directory is None
            else _checkpoint_path(checkpoint_directory),
        )
        object.__setattr__(self, "portability", values.get("portability"))
        object.__setattr__(self, "_restore", resolved_restore)

    @property
    def restore(self) -> bool:
        """Whether to resume a durable session from its checkpoint storage."""
        return self._restore is True


_DEFAULT_OPTIONS = RunOptions()
_OPTION_FIELDS = (
    "execution",
    "datafusion",
    "stream",
    "watermarks",
    "checkpoint_directory",
    "restore",
    "portability",
)
T = TypeVar("T")


def _run_options(
    options: RunOptions | None, entry: str, /, *allowed: str
) -> RunOptions:
    if options is None:
        return _DEFAULT_OPTIONS
    if not isinstance(options, RunOptions):
        raise TypeError(f"{entry}.options must be a calc_flow.RunOptions or None")
    for name in _OPTION_FIELDS:
        if name in allowed:
            continue
        supplied = (
            options._restore is not None
            if name == "restore"
            else getattr(options, name) is not None
        )
        if supplied:
            message = f"{entry}.options.{name} is unavailable at this entry point"
            if name == "datafusion":
                message += (
                    ". Set it on Program.compile_batch() or Program.compile_stream()"
                )
            raise ValueError(message)
    return options


def _legacy_option(name: str, option: T | None, legacy: T | None) -> T | None:
    if option is not None and legacy is not None:
        raise TypeError(f"options.{name} was also provided through a legacy argument")
    return option if option is not None else legacy


def _execution_options(
    options: ExecutionOptions | RunOptions | None, entry: str, /
) -> ExecutionOptions | None:
    if isinstance(options, RunOptions):
        return _run_options(options, entry, "execution").execution
    if options is not None and type(options) is not ExecutionOptions:
        raise TypeError(
            "options must be a calc_flow.ExecutionOptions, RunOptions, or None"
        )
    return options
