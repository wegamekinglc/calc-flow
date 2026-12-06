"""TA-Lib 0.8.4 batch indicators for read-only native arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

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


class BbandsOutputs(NamedTuple):
    """Same-length upper, middle, and lower Bollinger Bands."""

    real_upper_band: NativeArray
    real_middle_band: NativeArray
    real_lower_band: NativeArray


class MinMaxIndexOutputs(NamedTuple):
    """Same-length Int32 input indices of the minimum and maximum."""

    min_idx: NativeArray
    max_idx: NativeArray


class SupertrendOutputs(NamedTuple):
    """Same-length Float64 band and signed Int32 direction."""

    supertrend: NativeArray
    trend: NativeArray


def _limits(execution: ArrayExecutionOptions | None) -> tuple[int, int]:
    limits = _execution(execution)
    return limits.max_elements, limits.max_allocation_bytes


def _real(value: float, field: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{field} must be a real number")
    return float(value)


class _Bop:
    def __call__(
        self,
        open: object,
        high: object,
        low: object,
        close: object,
        /,
        *,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray:
        """Compute Balance of Power for each bar in OHLC order."""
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
    def __call__(
        self,
        values: object,
        /,
        *,
        time_period: int = 30,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray:
        """Compute a simple moving average with a null warmup prefix."""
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
    ) -> BbandsOutputs:
        """Compute three Bollinger Bands with an SMA middle band."""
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
        if _integer(ma_type, "options.ma_type") != 0:
            raise _native.ConfigError("options.ma_type: expected SMA (0)")
        return _native._prepare_ta_bbands(
            _integer(time_period, "options.time_period"),
            _real(nb_dev_up, "options.nb_dev_up"),
            _real(nb_dev_dn, "options.nb_dev_dn"),
            _limits(execution),
            BbandsOutputs,
        )


class _MinMaxIndex:
    def __call__(
        self,
        values: object,
        /,
        *,
        time_period: int = 30,
        execution: ArrayExecutionOptions | None = None,
    ) -> MinMaxIndexOutputs:
        """Compute zero-based input indices of the latest window extrema."""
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
    def __call__(
        self,
        open: object,
        high: object,
        low: object,
        close: object,
        /,
        *,
        execution: ArrayExecutionOptions | None = None,
    ) -> NativeArray:
        """Score the Engulfing Pattern for each bar in OHLC order."""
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
    ) -> SupertrendOutputs:
        """Compute the trailing band and a signed direction for each HLC bar."""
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


def _ta_period(value: int, field: str) -> int:
    value = _integer(value, field)
    if value > 2**31 - 1:
        raise _native.ConfigError(f"{field}: exceeds TA-Lib's integer range")
    return value


class _Mavp:
    # Preserve named TA parameters on the public callable.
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
    ) -> NativeArray:
        """Select the SMA window independently at each output row."""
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
        if _integer(ma_type, "options.ma_type") != 0:
            raise _native.ConfigError("options.ma_type: expected SMA (0)")
        return _native._prepare_ta_mavp(
            _ta_period(min_period, "options.min_period"),
            _ta_period(max_period, "options.max_period"),
            _limits(execution),
        )


class _StochRsi:
    # Preserve named TA parameters on the public callable.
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
    ) -> StochRsiOutputs:
        """Compute stochastic RSI with SMA smoothing of the fast D line."""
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
        if _integer(fast_d_ma_type, "options.fast_d_ma_type") != 0:
            raise _native.ConfigError("options.fast_d_ma_type: expected SMA (0)")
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
