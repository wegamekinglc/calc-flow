"""TA-Lib 0.8.4 indicators for native arrays and prepared array declarations."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple, overload

from calc_flow import _native
from calc_flow._native_array import (
    ArrayExecutionOptions,
    NativeArray,
    _execution,
    _integer,
    asarray,
)

if TYPE_CHECKING:
    from calc_flow._native import (
        _PreparedBbands,
        _PreparedBop,
        _PreparedCdlEngulfing,
        _PreparedMavp,
        _PreparedMinMaxIndex,
        _PreparedSma,
        _PreparedStochRsi,
        _PreparedSupertrend,
    )
    from calc_flow.symbolic.expr import ArrayExpr
    from calc_flow.symbolic.nodes import Node


class BbandsOutputs(NamedTuple):
    """Same-length upper, middle, and lower Bollinger Bands."""

    real_upper_band: NativeArray
    real_middle_band: NativeArray
    real_lower_band: NativeArray


class _BbandsExpressions(NamedTuple):
    real_upper_band: ArrayExpr
    real_middle_band: ArrayExpr
    real_lower_band: ArrayExpr


class MinMaxIndexOutputs(NamedTuple):
    """Same-length Int32 input indices of the minimum and maximum."""

    min_idx: NativeArray
    max_idx: NativeArray


class _MinMaxIndexExpressions(NamedTuple):
    min_idx: ArrayExpr
    max_idx: ArrayExpr


class SupertrendOutputs(NamedTuple):
    """Same-length Float64 band and signed Int32 direction."""

    supertrend: NativeArray
    trend: NativeArray


class _SupertrendExpressions(NamedTuple):
    supertrend: ArrayExpr
    trend: ArrayExpr


def _limits(execution: ArrayExecutionOptions | None) -> tuple[int, int]:
    limits = _execution(execution)
    return limits.max_elements, limits.max_allocation_bytes


def _real(value: float, field: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{field} must be a real number")
    return float(value)


def _declaration_inputs(
    execution: ArrayExecutionOptions | None, *inputs: object
) -> tuple[Node, ...]:
    if all(isinstance(item, NativeArray) for item in inputs):
        return ()
    from calc_flow.symbolic.expr import ArrayExpr

    declarations = tuple(item._node for item in inputs if isinstance(item, ArrayExpr))
    if not declarations:
        return ()
    if len(declarations) != len(inputs):
        raise TypeError("TA declarations require ArrayExpr for every input")
    if execution is not None:
        raise TypeError(
            "set array_options when preparing a Program for TA declarations"
        )
    return declarations


def _declare(
    function: str, inputs: tuple[Node, ...], count: int, /, **options: int | float
) -> tuple[ArrayExpr, ...]:
    from calc_flow.symbolic.expr import ArrayExpr
    from calc_flow.symbolic.nodes import CInt, CMap, CStr, build, literal_value

    for name, option in options.items():
        if isinstance(option, float) and not math.isfinite(option):
            raise _native.ConfigError(f"options.{name}: must be finite")
    kernel = build(
        "array_ta_kernel",
        inputs,
        {
            "function": CStr(function),
            "options": CMap.from_mapping(
                {name: literal_value(option) for name, option in options.items()}
            ),
        },
    )
    return tuple(
        ArrayExpr(build("array_ta_output", (kernel,), {"port": CInt(port)}))
        for port in range(count)
    )


def _require_sma(mode: int, field: str) -> None:
    if _integer(mode, field) != 0:
        raise _native.ConfigError(f"{field}: expected SMA (0)")


class _Bop:
    @overload
    def __call__(
        self,
        open: ArrayExpr,
        high: ArrayExpr,
        low: ArrayExpr,
        close: ArrayExpr,
        /,
        *,
        execution: None = None,
    ) -> ArrayExpr: ...

    @overload
    def __call__(
        self,
        open: object,
        high: object,
        low: object,
        close: object,
        /,
        *,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray: ...

    def __call__(
        self,
        open: object,
        high: object,
        low: object,
        close: object,
        /,
        *,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray | ArrayExpr:
        """Compute Balance of Power for each bar in OHLC order."""
        if declarations := _declaration_inputs(execution, open, high, low, close):
            (expression,) = _declare("bop", declarations, 1)
            return expression
        return self.prepare(execution=execution)(
            asarray(open, copy=False),
            asarray(high, copy=False),
            asarray(low, copy=False),
            asarray(close, copy=False),
        )

    def prepare(
        self, *, execution: ArrayExecutionOptions | None = None
    ) -> _PreparedBop:
        """Return a reusable call that accepts native OHLC arrays."""
        return _native._prepare_ta_bop(_limits(execution))


class _Sma:
    @overload
    def __call__(
        self,
        values: ArrayExpr,
        /,
        *,
        time_period: int = 30,
        execution: None = None,
    ) -> ArrayExpr: ...

    @overload
    def __call__(
        self,
        values: object,
        /,
        *,
        time_period: int = 30,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray: ...

    def __call__(
        self,
        values: object,
        /,
        *,
        time_period: int = 30,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray | ArrayExpr:
        """Compute a simple moving average with a null warmup prefix."""
        if declarations := _declaration_inputs(execution, values):
            (expression,) = _declare(
                "sma",
                declarations,
                1,
                time_period=_ta_period(time_period, "options.time_period"),
            )
            return expression
        return self.prepare(time_period=time_period, execution=execution)(
            asarray(values, copy=False)
        )

    def prepare(
        self,
        *,
        time_period: int = 30,
        execution: ArrayExecutionOptions | None = None,
    ) -> _PreparedSma:
        """Validate the period and return a reusable native-array call."""
        return _native._prepare_ta_sma(
            _integer(time_period, "options.time_period"), _limits(execution)
        )


class _Bbands:
    # Preserve named TA parameters on the public callable.
    @overload
    def __call__(  # noqa: PLR0913
        self,
        values: ArrayExpr,
        /,
        *,
        time_period: int = 20,
        nb_dev_up: float = 2.0,
        nb_dev_dn: float = 2.0,
        ma_type: int = 0,
        execution: None = None,
    ) -> _BbandsExpressions: ...

    @overload
    def __call__(  # noqa: PLR0913
        self,
        values: object,
        /,
        *,
        time_period: int = 20,
        nb_dev_up: float = 2.0,
        nb_dev_dn: float = 2.0,
        ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> BbandsOutputs: ...

    def __call__(  # noqa: PLR0913
        self,
        values: object,
        /,
        *,
        time_period: int = 20,
        nb_dev_up: float = 2.0,
        nb_dev_dn: float = 2.0,
        ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> BbandsOutputs | _BbandsExpressions:
        """Compute three Bollinger Bands with an SMA middle band."""
        if declarations := _declaration_inputs(execution, values):
            _require_sma(ma_type, "options.ma_type")
            return _BbandsExpressions(
                *_declare(
                    "bbands",
                    declarations,
                    3,
                    time_period=_ta_period(time_period, "options.time_period"),
                    nb_dev_up=_real(nb_dev_up, "options.nb_dev_up"),
                    nb_dev_dn=_real(nb_dev_dn, "options.nb_dev_dn"),
                )
            )
        return self.prepare(
            time_period=time_period,
            nb_dev_up=nb_dev_up,
            nb_dev_dn=nb_dev_dn,
            ma_type=ma_type,
            execution=execution,
        )(asarray(values, copy=False))

    def prepare(
        self,
        *,
        time_period: int = 20,
        nb_dev_up: float = 2.0,
        nb_dev_dn: float = 2.0,
        ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> _PreparedBbands:
        """Validate parameters and return a reusable native-array call."""
        _require_sma(ma_type, "options.ma_type")
        return _native._prepare_ta_bbands(
            _integer(time_period, "options.time_period"),
            _real(nb_dev_up, "options.nb_dev_up"),
            _real(nb_dev_dn, "options.nb_dev_dn"),
            _limits(execution),
            BbandsOutputs,
        )


class _MinMaxIndex:
    @overload
    def __call__(
        self,
        values: ArrayExpr,
        /,
        *,
        time_period: int = 30,
        execution: None = None,
    ) -> _MinMaxIndexExpressions: ...

    @overload
    def __call__(
        self,
        values: object,
        /,
        *,
        time_period: int = 30,
        execution: ArrayExecutionOptions | None = None,
    ) -> MinMaxIndexOutputs: ...

    def __call__(
        self,
        values: object,
        /,
        *,
        time_period: int = 30,
        execution: ArrayExecutionOptions | None = None,
    ) -> MinMaxIndexOutputs | _MinMaxIndexExpressions:
        """Compute zero-based input indices of the latest window extrema."""
        if declarations := _declaration_inputs(execution, values):
            return _MinMaxIndexExpressions(
                *_declare(
                    "minmaxindex",
                    declarations,
                    2,
                    time_period=_ta_period(time_period, "options.time_period"),
                )
            )
        return self.prepare(time_period=time_period, execution=execution)(
            asarray(values, copy=False)
        )

    def prepare(
        self,
        *,
        time_period: int = 30,
        execution: ArrayExecutionOptions | None = None,
    ) -> _PreparedMinMaxIndex:
        """Validate the period and return a reusable native-array call."""
        return _native._prepare_ta_minmaxindex(
            _integer(time_period, "options.time_period"),
            _limits(execution),
            MinMaxIndexOutputs,
        )


class _CdlEngulfing:
    @overload
    def __call__(
        self,
        open: ArrayExpr,
        high: ArrayExpr,
        low: ArrayExpr,
        close: ArrayExpr,
        /,
        *,
        execution: None = None,
    ) -> ArrayExpr: ...

    @overload
    def __call__(
        self,
        open: object,
        high: object,
        low: object,
        close: object,
        /,
        *,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray: ...

    def __call__(
        self,
        open: object,
        high: object,
        low: object,
        close: object,
        /,
        *,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray | ArrayExpr:
        """Score the Engulfing Pattern for each bar in OHLC order."""
        if declarations := _declaration_inputs(execution, open, high, low, close):
            (expression,) = _declare("cdlengulfing", declarations, 1)
            return expression
        return self.prepare(execution=execution)(
            asarray(open, copy=False),
            asarray(high, copy=False),
            asarray(low, copy=False),
            asarray(close, copy=False),
        )

    def prepare(
        self, *, execution: ArrayExecutionOptions | None = None
    ) -> _PreparedCdlEngulfing:
        """Return a reusable call that accepts native OHLC arrays."""
        return _native._prepare_ta_cdlengulfing(_limits(execution))


class _Supertrend:
    # Preserve named TA parameters on the public callable.
    @overload
    def __call__(  # noqa: PLR0913
        self,
        high: ArrayExpr,
        low: ArrayExpr,
        close: ArrayExpr,
        /,
        *,
        time_period: int = 10,
        multiplier: float = 3.0,
        execution: None = None,
    ) -> _SupertrendExpressions: ...

    @overload
    def __call__(  # noqa: PLR0913
        self,
        high: object,
        low: object,
        close: object,
        /,
        *,
        time_period: int = 10,
        multiplier: float = 3.0,
        execution: ArrayExecutionOptions | None = None,
    ) -> SupertrendOutputs: ...

    def __call__(  # noqa: PLR0913
        self,
        high: object,
        low: object,
        close: object,
        /,
        *,
        time_period: int = 10,
        multiplier: float = 3.0,
        execution: ArrayExecutionOptions | None = None,
    ) -> SupertrendOutputs | _SupertrendExpressions:
        """Compute the trailing band and a signed direction for each HLC bar."""
        if declarations := _declaration_inputs(execution, high, low, close):
            return _SupertrendExpressions(
                *_declare(
                    "supertrend",
                    declarations,
                    2,
                    time_period=_ta_period(time_period, "options.time_period"),
                    multiplier=_real(multiplier, "options.multiplier"),
                )
            )
        return self.prepare(
            time_period=time_period, multiplier=multiplier, execution=execution
        )(
            asarray(high, copy=False),
            asarray(low, copy=False),
            asarray(close, copy=False),
        )

    def prepare(
        self,
        *,
        time_period: int = 10,
        multiplier: float = 3.0,
        execution: ArrayExecutionOptions | None = None,
    ) -> _PreparedSupertrend:
        """Return a reusable native HLC call with validated parameters."""
        return _native._prepare_ta_supertrend(
            _integer(time_period, "options.time_period"),
            _real(multiplier, "options.multiplier"),
            _limits(execution),
            SupertrendOutputs,
        )


class StochRsiOutputs(NamedTuple):
    """Fast K and its SMA-smoothed fast D, aligned to the original rows."""

    fast_k: NativeArray
    fast_d: NativeArray


class _StochRsiExpressions(NamedTuple):
    fast_k: ArrayExpr
    fast_d: ArrayExpr


def _ta_period(value: int, field: str) -> int:
    value = _integer(value, field)
    if value > 2**31 - 1:
        raise _native.ConfigError(f"{field}: exceeds TA-Lib's integer range")
    return value


class _Mavp:
    # Preserve named TA parameters on the public callable.
    @overload
    def __call__(  # noqa: PLR0913
        self,
        values: ArrayExpr,
        periods: ArrayExpr,
        /,
        *,
        min_period: int = 2,
        max_period: int = 30,
        ma_type: int = 0,
        execution: None = None,
    ) -> ArrayExpr: ...

    @overload
    def __call__(  # noqa: PLR0913
        self,
        values: object,
        periods: object,
        /,
        *,
        min_period: int = 2,
        max_period: int = 30,
        ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray: ...

    def __call__(  # noqa: PLR0913
        self,
        values: object,
        periods: object,
        /,
        *,
        min_period: int = 2,
        max_period: int = 30,
        ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray | ArrayExpr:
        """Select the SMA window independently at each output row."""
        if declarations := _declaration_inputs(execution, values, periods):
            _require_sma(ma_type, "options.ma_type")
            (expression,) = _declare(
                "mavp",
                declarations,
                1,
                min_period=_ta_period(min_period, "options.min_period"),
                max_period=_ta_period(max_period, "options.max_period"),
            )
            return expression
        return self.prepare(
            min_period=min_period,
            max_period=max_period,
            ma_type=ma_type,
            execution=execution,
        )(asarray(values, copy=False), asarray(periods, copy=False))

    def prepare(
        self,
        *,
        min_period: int = 2,
        max_period: int = 30,
        ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> _PreparedMavp:
        """Validate the inclusive period bounds and return a reusable call."""
        _require_sma(ma_type, "options.ma_type")
        return _native._prepare_ta_mavp(
            _ta_period(min_period, "options.min_period"),
            _ta_period(max_period, "options.max_period"),
            _limits(execution),
        )


class _StochRsi:
    # Preserve named TA parameters on the public callable.
    @overload
    def __call__(  # noqa: PLR0913
        self,
        values: ArrayExpr,
        /,
        *,
        time_period: int = 14,
        fast_k_period: int = 5,
        fast_d_period: int = 3,
        fast_d_ma_type: int = 0,
        execution: None = None,
    ) -> _StochRsiExpressions: ...

    @overload
    def __call__(  # noqa: PLR0913
        self,
        values: object,
        /,
        *,
        time_period: int = 14,
        fast_k_period: int = 5,
        fast_d_period: int = 3,
        fast_d_ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> StochRsiOutputs: ...

    def __call__(  # noqa: PLR0913
        self,
        values: object,
        /,
        *,
        time_period: int = 14,
        fast_k_period: int = 5,
        fast_d_period: int = 3,
        fast_d_ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> StochRsiOutputs | _StochRsiExpressions:
        """Compute stochastic RSI with SMA smoothing of the fast D line."""
        if declarations := _declaration_inputs(execution, values):
            _require_sma(fast_d_ma_type, "options.fast_d_ma_type")
            return _StochRsiExpressions(
                *_declare(
                    "stochrsi",
                    declarations,
                    2,
                    time_period=_ta_period(time_period, "options.time_period"),
                    fast_k_period=_ta_period(fast_k_period, "options.fast_k_period"),
                    fast_d_period=_ta_period(fast_d_period, "options.fast_d_period"),
                )
            )
        return self.prepare(
            time_period=time_period,
            fast_k_period=fast_k_period,
            fast_d_period=fast_d_period,
            fast_d_ma_type=fast_d_ma_type,
            execution=execution,
        )(asarray(values, copy=False))

    def prepare(
        self,
        *,
        time_period: int = 14,
        fast_k_period: int = 5,
        fast_d_period: int = 3,
        fast_d_ma_type: int = 0,
        execution: ArrayExecutionOptions | None = None,
    ) -> _PreparedStochRsi:
        """Validate all three windows and return a reusable call."""
        _require_sma(fast_d_ma_type, "options.fast_d_ma_type")
        return _native._prepare_ta_stochrsi(
            _ta_period(time_period, "options.time_period"),
            _ta_period(fast_k_period, "options.fast_k_period"),
            _ta_period(fast_d_period, "options.fast_d_period"),
            _limits(execution),
            StochRsiOutputs,
        )


bop = _Bop()
sma = _Sma()
bbands = _Bbands()
minmaxindex = _MinMaxIndex()
cdlengulfing = _CdlEngulfing()
supertrend = _Supertrend()
mavp = _Mavp()
stochrsi = _StochRsi()
