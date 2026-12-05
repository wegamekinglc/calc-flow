"""The row, ts, cs, window, table, and linalg declaration namespaces.

Every namespace function only constructs declaration nodes. Domain checks
run before node construction so a wrongly typed operand never produces a
wrongly typed expression.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from typing_extensions import Unpack

from calc_flow._macd import _MACD_PARAMETER_NAMES, MacdOutputs, _macd_parameters
from calc_flow.symbolic.domains import (
    is_strict_scalar_type,
    namespace_error,
    type_name,
)
from calc_flow.symbolic.expr import (
    ArrayExpr,
    ColumnExpr,
    Parameter,
    TableExpr,
)
from calc_flow.symbolic.nodes import (
    CBool,
    CDType,
    CEnum,
    CFloat,
    CInt,
    CMap,
    CSeq,
    CStr,
    CValue,
    Node,
    build,
    literal_value,
)
from calc_flow.symbolic.types import (
    check_table_field_type,
    require_int,
    require_non_empty_str,
    require_positive_int,
)
from calc_flow.symbolic.windows import (
    CrossSectionGroup,
    DurationFrame,
    RowFrame,
    WindowAggregate,
)

if TYPE_CHECKING:
    from datetime import timedelta

    from calc_flow.asof_join_spec import AsofStateLimits
    from calc_flow.pipeline import JoinStateLimits, JoinTimeBounds
    from calc_flow.symbolic.asof import _AsofJoinOptions


def _column(value: object, function: str, parameter: str, /) -> ColumnExpr:
    if not isinstance(value, ColumnExpr):
        raise namespace_error(function, parameter, "ColumnExpr", value)
    return value


def _indicator_period(period: int, function: str) -> CInt:
    path = f"calc_flow.symbolic.{function}.period"
    require_int(period, path)
    if not 1 <= period <= 2**64 - 1:
        raise ValueError(f"{path}: invalid_literal: must be a positive u64")
    return CInt(period)


def _table(value: object, function: str, parameter: str, /) -> TableExpr:
    if not isinstance(value, TableExpr):
        raise namespace_error(function, parameter, "TableExpr", value)
    return value


def _array(value: object, function: str, parameter: str, /) -> ArrayExpr:
    if not isinstance(value, ArrayExpr):
        raise namespace_error(function, parameter, "ArrayExpr", value)
    return value


def _column_operand(value: object, function: str, parameter: str, /) -> Node:
    if isinstance(value, ColumnExpr):
        return value._node
    if is_strict_scalar_type(value):
        return build("literal", (), {"value": literal_value(value)})
    raise namespace_error(function, parameter, "ColumnOperand", value)


def _str_sequence(values: object, function: str, parameter: str, /) -> CSeq:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise namespace_error(function, parameter, "Sequence[str]", values)
    return CSeq(
        tuple(
            CStr(
                require_non_empty_str(
                    value, f"calc_flow.symbolic.{function}.{parameter}[{index}]"
                )
            )
            for index, value in enumerate(values)
        )
    )


def _frame(value: object, function: str, /) -> CMap:
    if isinstance(value, RowFrame):
        return CMap.from_mapping(
            {"frame": CEnum("frame", "rows"), "size": CInt(value.size)}
        )
    if isinstance(value, DurationFrame):
        return CMap.from_mapping(
            {"frame": CEnum("frame", "duration"), "micros": CInt(value.micros)}
        )
    raise namespace_error(function, "window", "RowFrame | DurationFrame", value)


def _min_periods(value: object, frame: object, function: str, /) -> int:
    path = f"calc_flow.symbolic.{function}.min_periods"
    periods = require_positive_int(value, path)
    if isinstance(frame, RowFrame) and periods > frame.size:
        raise ValueError(
            f"{path}: invalid_literal: min_periods must not exceed the row-frame size"
        )
    return periods


def _min_samples(value: object, function: str, /) -> int:
    return require_positive_int(value, f"calc_flow.symbolic.{function}.min_samples")


def _include_ties(value: object, function: str, /) -> bool:
    path = f"calc_flow.symbolic.{function}.include_ties"
    if type(value) is not bool:
        raise TypeError(f"{path} must be a boolean; got {type_name(value)}")
    return value


def _ddof(value: object, function: str, /) -> int:
    path = f"calc_flow.symbolic.{function}.ddof"
    ddof = require_int(value, path)
    if ddof not in (0, 1):
        raise ValueError(f"{path}: invalid_literal: ddof must be 0 or 1")
    return ddof


def _enum_value(
    value: object,
    family: str,
    variants: tuple[str, ...],
    function: str,
    parameter: str,
    /,
) -> CEnum:
    path = f"calc_flow.symbolic.{function}.{parameter}"
    if type(value) is not str:
        raise TypeError(f"{path} must be a string; got {type_name(value)}")
    if value not in variants:
        raise ValueError(
            f"{path}: invalid_literal: {parameter} must be one of"
            f" {', '.join(repr(variant) for variant in variants)}"
        )
    return CEnum(family, value)


def _horner(value: ColumnExpr, coefficients: tuple[float, ...], /) -> ColumnExpr:
    result = row.cast(coefficients[0], "float64")
    for coefficient in coefficients[1:]:
        result = result * value + coefficient
    return result


class RowNamespace:
    """Row-local expressions over column operands."""

    __slots__ = ()

    def where(
        self,
        condition: ColumnExpr,
        when_true: object,
        when_false: object,
        /,
    ) -> ColumnExpr:
        return ColumnExpr(
            build(
                "where",
                (
                    _column(condition, "row.where", "condition")._node,
                    _column_operand(when_true, "row.where", "when_true"),
                    _column_operand(when_false, "row.where", "when_false"),
                ),
                {},
            )
        )

    def coalesce(self, *values: object) -> ColumnExpr:
        if not values:
            raise ValueError(
                "calc_flow.symbolic.row.coalesce.values: invalid_literal:"
                " coalesce requires at least one value"
            )
        return ColumnExpr(
            build(
                "coalesce",
                tuple(
                    _column_operand(value, "row.coalesce", f"values[{index}]")
                    for index, value in enumerate(values)
                ),
                {},
            )
        )

    def log(self, value: object, /) -> ColumnExpr:
        return ColumnExpr(
            build(
                "log",
                (_column_operand(value, "row.log", "value"),),
                {},
            )
        )

    def exp(self, value: object, /) -> ColumnExpr:
        return ColumnExpr(
            build(
                "exp",
                (_column_operand(value, "row.exp", "value"),),
                {},
            )
        )

    def sqrt(self, value: object, /) -> ColumnExpr:
        return ColumnExpr(
            build(
                "sqrt",
                (_column_operand(value, "row.sqrt", "value"),),
                {},
            )
        )

    def abs(self, value: object, /) -> ColumnExpr:
        return ColumnExpr(
            build(
                "abs",
                (_column_operand(value, "row.abs", "value"),),
                {},
            )
        )

    def sign(self, value: object, /) -> ColumnExpr:
        """Return -1, 0, or 1 for a valid numeric value."""

        numeric = self.cast(
            ColumnExpr(_column_operand(value, "row.sign", "value")), "float64"
        )
        signed = self.where(
            numeric > 0.0,
            1.0,
            self.where(numeric < 0.0, -1.0, 0.0),
        )
        valid = (numeric == numeric) & ~self.isnan(numeric)
        return self.where(valid, signed, self.cast(None, "float64"))

    def isnan(self, value: object, /) -> ColumnExpr:
        """Test whether a numeric value is NaN, preserving Arrow nulls."""

        numeric = self.cast(
            ColumnExpr(_column_operand(value, "row.isnan", "value")), "float64"
        )
        return ColumnExpr(build("isnan", (numeric._node,), {}))

    def maximum(self, left: object, right: object, /) -> ColumnExpr:
        """Choose the larger value, accepting a valid value on either side."""

        first = self.cast(
            ColumnExpr(_column_operand(left, "row.maximum", "left")), "float64"
        )
        second = self.cast(
            ColumnExpr(_column_operand(right, "row.maximum", "right")), "float64"
        )
        first = self.where(self.isnan(first), self.cast(None, "float64"), first)
        second = self.where(self.isnan(second), self.cast(None, "float64"), second)
        return self.where(first >= second, first, self.coalesce(second, first))

    def minimum(self, left: object, right: object, /) -> ColumnExpr:
        """Choose the smaller value, accepting a valid value on either side."""

        first = self.cast(
            ColumnExpr(_column_operand(left, "row.minimum", "left")), "float64"
        )
        second = self.cast(
            ColumnExpr(_column_operand(right, "row.minimum", "right")), "float64"
        )
        first = self.where(self.isnan(first), self.cast(None, "float64"), first)
        second = self.where(self.isnan(second), self.cast(None, "float64"), second)
        return self.where(first <= second, first, self.coalesce(second, first))

    def pow(self, value: object, exponent: object, /) -> ColumnExpr:
        """Raise a floating value to a floating exponent."""

        return ColumnExpr(
            build(
                "power",
                (
                    self.cast(
                        ColumnExpr(_column_operand(value, "row.pow", "value")),
                        "float64",
                    )._node,
                    self.cast(
                        ColumnExpr(_column_operand(exponent, "row.pow", "exponent")),
                        "float64",
                    )._node,
                ),
                {},
            )
        )

    def _float_unary(self, kind: str, value: object) -> ColumnExpr:
        numeric = self.cast(
            ColumnExpr(_column_operand(value, f"row.{kind}", "value")), "float64"
        )
        return ColumnExpr(build(kind, (numeric._node,), {}))

    def acos(self, value: object, /) -> ColumnExpr:
        return self._float_unary("acos", value)

    def acosh(self, value: object, /) -> ColumnExpr:
        return self._float_unary("acosh", value)

    def asin(self, value: object, /) -> ColumnExpr:
        return self._float_unary("asin", value)

    def asinh(self, value: object, /) -> ColumnExpr:
        return self._float_unary("asinh", value)

    def ceil(self, value: object, /) -> ColumnExpr:
        return self._float_unary("ceil", value)

    def floor(self, value: object, /) -> ColumnExpr:
        return self._float_unary("floor", value)

    def round(self, value: object, /) -> ColumnExpr:
        return self._float_unary("round", value)

    def norminv(self, value: object, /) -> ColumnExpr:
        """Approximate the standard normal quantile on the open unit interval."""

        probability = self.cast(
            ColumnExpr(_column_operand(value, "row.norminv", "value")), "float64"
        )
        lower_tail = self.sqrt(-2.0 * self.log(probability))
        upper_tail = self.sqrt(-2.0 * self.log(1.0 - probability))
        tail_numerator = (
            -0.007784894002430293,
            -0.3223964580411365,
            -2.400758277161838,
            -2.549732539343734,
            4.374664141464968,
            2.938163982698783,
        )
        tail_denominator = (
            0.007784695709041462,
            0.3224671290700398,
            2.445134137142996,
            3.754408661907416,
        )
        lower = _horner(lower_tail, tail_numerator) / (
            _horner(lower_tail, tail_denominator) * lower_tail + 1.0
        )
        upper = -_horner(upper_tail, tail_numerator) / (
            _horner(upper_tail, tail_denominator) * upper_tail + 1.0
        )
        q = probability - 0.5
        r = q * q
        middle = (
            _horner(
                r,
                (
                    -39.69683028665376,
                    220.9460984245205,
                    -275.9285104469687,
                    138.3577518672690,
                    -30.66479806614716,
                    2.506628277459239,
                ),
            )
            * q
            / (
                _horner(
                    r,
                    (
                        -54.47609879822406,
                        161.5858368580409,
                        -155.6989798598866,
                        66.80131188771972,
                        -13.28068155288572,
                    ),
                )
                * r
                + 1.0
            )
        )
        estimate = self.where(
            probability < 0.02425,
            lower,
            self.where(probability > 0.97575, upper, middle),
        )
        return self.where(
            (probability > 0.0) & (probability < 1.0),
            estimate,
            self.cast(None, "float64"),
        )

    def clip(
        self,
        value: object,
        /,
        *,
        lower: object,
        upper: object,
    ) -> ColumnExpr:
        function = "row.clip"
        lower_value = literal_value(lower)
        upper_value = literal_value(upper)
        numeric = (CInt, CFloat)
        if (
            isinstance(lower_value, numeric)
            and isinstance(upper_value, numeric)
            and lower_value.value > upper_value.value
        ):
            raise ValueError(
                f"calc_flow.symbolic.{function}.lower: invalid_literal:"
                " clip lower bound must not exceed the upper bound"
            )
        return ColumnExpr(
            build(
                "clip",
                (_column_operand(value, function, "value"),),
                {"lower": lower_value, "upper": upper_value},
            )
        )

    def cast(self, value: object, data_type: str, /) -> ColumnExpr:
        path = "calc_flow.symbolic.row.cast.data_type"
        dtype = require_non_empty_str(data_type, path)
        check_table_field_type(dtype, path)
        return ColumnExpr(
            build(
                "cast",
                (_column_operand(value, "row.cast", "value"),),
                {"data_type": CDType(dtype)},
            )
        )


class TsNamespace:
    """Row-preserving temporal primitives."""

    __slots__ = ()

    def lag(self, value: ColumnExpr, /, *, periods: int = 1) -> ColumnExpr:
        function = "ts.lag"
        return ColumnExpr(
            build(
                "lag",
                (_column(value, function, "value")._node,),
                {
                    "periods": CInt(
                        require_positive_int(
                            periods, f"calc_flow.symbolic.{function}.periods"
                        )
                    )
                },
            )
        )

    def delta(self, value: ColumnExpr, /, *, periods: int = 1) -> ColumnExpr:
        function = "ts.delta"
        return ColumnExpr(
            build(
                "delta",
                (_column(value, function, "value")._node,),
                {
                    "periods": CInt(
                        require_positive_int(
                            periods, f"calc_flow.symbolic.{function}.periods"
                        )
                    )
                },
            )
        )

    def ewma(
        self,
        value: ColumnExpr,
        /,
        *,
        span: int,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Declare an unadjusted exponentially weighted moving average."""

        function = "ts.ewma"
        return ColumnExpr(
            build(
                "ewma",
                (_column(value, function, "value")._node,),
                {
                    "span": CInt(
                        require_positive_int(
                            span, f"calc_flow.symbolic.{function}.span"
                        )
                    ),
                    "min_periods": CInt(
                        require_positive_int(
                            min_periods,
                            f"calc_flow.symbolic.{function}.min_periods",
                        )
                    ),
                },
            )
        )

    def rsi(self, value: ColumnExpr, /, *, period: int) -> ColumnExpr:
        """Declare Wilder RSI with a mandatory difference warm-up period."""
        return ColumnExpr(
            build(
                "rsi",
                (_column(value, "ts.rsi", "value")._node,),
                {"period": _indicator_period(period, "ts.rsi")},
            )
        )

    def atr(
        self,
        high: ColumnExpr,
        low: ColumnExpr,
        close: ColumnExpr,
        /,
        *,
        period: int,
    ) -> ColumnExpr:
        """Declare Wilder ATR over synchronized high, low and close columns."""
        return ColumnExpr(
            build(
                "atr",
                tuple(
                    _column(value, "ts.atr", name)._node
                    for name, value in (("high", high), ("low", low), ("close", close))
                ),
                {"period": _indicator_period(period, "ts.atr")},
            )
        )

    def ema(
        self,
        value: ColumnExpr,
        /,
        *,
        span: int,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Alias :meth:`ewma` without introducing a second primitive."""

        return self.ewma(value, span=span, min_periods=min_periods)

    def average(self, value: ColumnExpr, /, *, min_periods: int = 1) -> ColumnExpr:
        """Arithmetic mean of every valid sample seen for each entity."""

        function = "ts.average"
        return ColumnExpr(
            build(
                "cumulative_mean",
                (_column(value, function, "value")._node,),
                {
                    "min_periods": CInt(
                        require_positive_int(
                            min_periods, f"calc_flow.symbolic.{function}.min_periods"
                        )
                    )
                },
            )
        )

    def _cumulative(
        self, kind: str, value: ColumnExpr, min_periods: int, ddof: int | None = None
    ) -> ColumnExpr:
        function = f"ts.{kind}"
        attrs = {
            "min_periods": CInt(
                require_positive_int(
                    min_periods, f"calc_flow.symbolic.{function}.min_periods"
                )
            ),
        }
        if ddof is not None:
            attrs["ddof"] = CInt(_ddof(ddof, function))
        return ColumnExpr(
            build(kind, (_column(value, function, "value")._node,), attrs)
        )

    def cumulative_sum(
        self, value: ColumnExpr, /, *, min_periods: int = 1
    ) -> ColumnExpr:
        """Checked sum of all valid samples per entity; skip null and NaN."""
        return self._cumulative("cumulative_sum", value, min_periods)

    def cumulative_min(
        self, value: ColumnExpr, /, *, min_periods: int = 1
    ) -> ColumnExpr:
        """Minimum of all valid samples per entity, preserving input type."""
        return self._cumulative("cumulative_min", value, min_periods)

    def cumulative_max(
        self, value: ColumnExpr, /, *, min_periods: int = 1
    ) -> ColumnExpr:
        """Maximum of all valid samples per entity, preserving input type."""
        return self._cumulative("cumulative_max", value, min_periods)

    def cumulative_variance(
        self,
        value: ColumnExpr,
        /,
        *,
        min_periods: int = 1,
        ddof: Literal[0, 1] = 1,
    ) -> ColumnExpr:
        """Online Float64 variance; null until n >= min_periods and n > ddof.

        Null and NaN inputs are skipped. Infinity is a valid sample and makes
        variance NaN once the count gates pass.
        """
        return self._cumulative(
            "cumulative_variance",
            value,
            min_periods,
            _ddof(ddof, "ts.cumulative_variance"),
        )

    def last(self, value: ColumnExpr, /) -> ColumnExpr:
        """Latest valid numeric sample for each entity."""

        return self.ewma(_column(value, "ts.last", "value"), span=1)

    # The versioned public API exposes five named MACD parameters.
    def macd_components(  # noqa: PLR0913
        self,
        value: ColumnExpr,
        /,
        *,
        fast_span: int = 12,
        slow_span: int = 26,
        signal_span: int = 9,
        min_periods: int = 1,
        signal_min_periods: int = 1,
    ) -> MacdOutputs[ColumnExpr]:
        """Declare line, signal and histogram references sharing one MACD owner."""
        column = _column(value, "ts.macd_components", "value")
        counts = _macd_parameters(
            (fast_span, slow_span, signal_span, min_periods, signal_min_periods),
            "calc_flow.symbolic.ts.macd_components",
        )
        attributes = {
            name: CInt(count) for name, count in zip(_MACD_PARAMETER_NAMES, counts)
        }
        return MacdOutputs(
            *(
                ColumnExpr(
                    build(
                        "macd_component",
                        (column._node,),
                        {**attributes, "component": CEnum("macd_component", component)},
                    )
                )
                for component in ("line", "signal", "histogram")
            )
        )

    def macd(
        self,
        value: ColumnExpr,
        /,
        *,
        fast_span: int = 12,
        slow_span: int = 26,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Declare MACD as the difference of two shared EWMA nodes."""

        function = "ts.macd"
        column = _column(value, function, "value")
        fast = require_positive_int(
            fast_span, f"calc_flow.symbolic.{function}.fast_span"
        )
        slow = require_positive_int(
            slow_span, f"calc_flow.symbolic.{function}.slow_span"
        )
        periods = require_positive_int(
            min_periods, f"calc_flow.symbolic.{function}.min_periods"
        )
        if fast >= slow:
            raise ValueError(
                f"calc_flow.symbolic.{function}.fast_span: invalid_literal:"
                " fast_span must be less than slow_span"
            )
        return self.ewma(column, span=fast, min_periods=periods) - self.ewma(
            column, span=slow, min_periods=periods
        )

    def _rolling(
        self,
        primitive: str,
        value: ColumnExpr,
        frame_value: object,
        min_periods: object,
        /,
    ) -> ColumnExpr:
        function = f"ts.{primitive}"
        column = _column(value, function, "value")
        frame = _frame(frame_value, function)
        periods = _min_periods(min_periods, frame_value, function)
        return ColumnExpr(
            build(
                primitive,
                (column._node,),
                {"frame": frame, "min_periods": CInt(periods)},
            )
        )

    def _rolling_ddof(
        self,
        primitive: str,
        value: ColumnExpr,
        frame_value: object,
        min_periods: object,
        ddof: object,
        /,
    ) -> ColumnExpr:
        function = f"ts.{primitive}"
        column = _column(value, function, "value")
        frame = _frame(frame_value, function)
        periods = _min_periods(min_periods, frame_value, function)
        return ColumnExpr(
            build(
                primitive,
                (column._node,),
                {
                    "frame": frame,
                    "min_periods": CInt(periods),
                    "ddof": CInt(_ddof(ddof, function)),
                },
            )
        )

    def count(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        return self._rolling("count", value, window, min_periods)

    def count_positive(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Count positive samples, returning zero for valid nonpositive frames."""

        column = row.cast(_column(value, "ts.count_positive", "value"), "float64")
        valid = (column == column) & ~row.isnan(column)
        indicator = row.where(
            valid, row.cast(column > 0.0, "int64"), row.cast(None, "int64")
        )
        return self.sum(indicator, window=window, min_periods=min_periods)

    def mean_positive(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Average positive samples, returning zero when none are positive."""

        column = row.cast(_column(value, "ts.mean_positive", "value"), "float64")
        valid = (column == column) & ~row.isnan(column)
        contribution = row.where(
            valid,
            row.where(column > 0.0, column, 0.0),
            row.cast(None, "float64"),
        )
        positive_count = self.count_positive(
            value, window=window, min_periods=min_periods
        )
        positive_sum = self.sum(contribution, window=window, min_periods=min_periods)
        zero = row.where(
            positive_count == positive_count, 0.0, row.cast(None, "float64")
        )
        return row.where(
            positive_count > 0,
            positive_sum / row.cast(positive_count, "float64"),
            zero,
        )

    def all_true(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Require every valid sample in the frame to be truthy."""

        column = _column(value, "ts.all_true", "value")
        truthy = row.where(
            row.isnan(column), row.cast(None, "bool"), row.cast(column, "bool")
        )
        numeric = row.cast(truthy, "int64")
        true_count = row.cast(
            self.sum(numeric, window=window, min_periods=min_periods), "uint64"
        )
        valid_count = self.count(numeric, window=window, min_periods=min_periods)
        return true_count == valid_count

    def any_true(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Report whether at least one valid sample in the frame is truthy."""

        column = _column(value, "ts.any_true", "value")
        truthy = row.where(
            row.isnan(column), row.cast(None, "bool"), row.cast(column, "bool")
        )
        numeric = row.cast(truthy, "int64")
        return self.sum(numeric, window=window, min_periods=min_periods) > 0

    def sum(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        return self._rolling("sum", value, window, min_periods)

    def mean(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        return self._rolling("mean", value, window, min_periods)

    def min(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        return self._rolling("min", value, window, min_periods)

    def max(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        return self._rolling("max", value, window, min_periods)

    def argmax(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Age in rows of the oldest maximum in the frame."""

        return self._rolling("argmax", value, window, min_periods)

    def argmin(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Age in rows of the oldest minimum in the frame."""

        return self._rolling("argmin", value, window, min_periods)

    def rank(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Zero-based ascending rank of the current valid value."""

        return self._rolling("rolling_rank", value, window, min_periods)

    def quantile(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Current value's rank divided by valid sample count minus one."""

        return self._rolling("rolling_quantile", value, window, min_periods)

    def unique_count(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Count distinct valid values in the frame."""

        return self._rolling("unique_count", value, window, min_periods)

    def decay(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
    ) -> ColumnExpr:
        """Linearly weighted mean with the newest sample weighted highest."""

        return self._rolling("decay", value, window, min_periods)

    def variance(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
        ddof: Literal[0, 1] = 1,
    ) -> ColumnExpr:
        return self._rolling_ddof("variance", value, window, min_periods, ddof)

    def stddev(
        self,
        value: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
        ddof: Literal[0, 1] = 1,
    ) -> ColumnExpr:
        return self._rolling_ddof("stddev", value, window, min_periods, ddof)

    def covariance(
        self,
        left: ColumnExpr,
        right: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
        ddof: Literal[0, 1] = 1,
    ) -> ColumnExpr:
        function = "ts.covariance"
        return ColumnExpr(
            build(
                "covariance",
                (
                    _column(left, function, "left")._node,
                    _column(right, function, "right")._node,
                ),
                {
                    "frame": _frame(window, function),
                    "min_periods": CInt(_min_periods(min_periods, window, function)),
                    "ddof": CInt(_ddof(ddof, function)),
                },
            )
        )

    def correlation(
        self,
        left: ColumnExpr,
        right: ColumnExpr,
        /,
        *,
        window: RowFrame | DurationFrame,
        min_periods: int = 1,
        ddof: Literal[0, 1] = 1,
    ) -> ColumnExpr:
        function = "ts.correlation"
        return ColumnExpr(
            build(
                "correlation",
                (
                    _column(left, function, "left")._node,
                    _column(right, function, "right")._node,
                ),
                {
                    "frame": _frame(window, function),
                    "min_periods": CInt(_min_periods(min_periods, window, function)),
                    "ddof": CInt(_ddof(ddof, function)),
                },
            )
        )


class CsNamespace:
    """Cross-section features over explicit complete groups."""

    __slots__ = ()

    @staticmethod
    def _group(value: object, function: str, /) -> CrossSectionGroup:
        if not isinstance(value, CrossSectionGroup):
            raise namespace_error(function, "group", "CrossSectionGroup", value)
        return value

    @staticmethod
    def _grouping(group: CrossSectionGroup, /) -> CValue:
        if group.bucket is None:
            return CEnum("grouping", "exact_time")
        return CMap.from_mapping(
            {
                "grouping": CEnum("grouping", "fixed_bucket"),
                "width_micros": CInt(group.bucket.width_micros),
            }
        )

    @staticmethod
    def _group_args(group: CrossSectionGroup, /) -> tuple[Node, ...]:
        return (
            group.event_time._node,
            *(column._node for column in group.partition_by),
        )

    def rank(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        direction: Literal["ascending", "descending"] = "ascending",
        tie_method: Literal["average", "min", "max"] = "average",
        null_placement: Literal["exclude", "first", "last"] = "exclude",
        min_samples: int = 1,
    ) -> ColumnExpr:
        function = "cs.rank"
        validated = self._group(group, function)
        return ColumnExpr(
            build(
                "rank",
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "direction": _enum_value(
                        direction,
                        "direction",
                        ("ascending", "descending"),
                        function,
                        "direction",
                    ),
                    "tie_method": _enum_value(
                        tie_method,
                        "rank_tie_method",
                        ("average", "min", "max"),
                        function,
                        "tie_method",
                    ),
                    "null_placement": _enum_value(
                        null_placement,
                        "null_placement",
                        ("exclude", "first", "last"),
                        function,
                        "null_placement",
                    ),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                },
            )
        )

    def percentile(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        direction: Literal["ascending", "descending"] = "ascending",
        tie_method: Literal["average", "min", "max"] = "average",
        null_placement: Literal["exclude", "first", "last"] = "exclude",
        min_samples: int = 1,
    ) -> ColumnExpr:
        function = "cs.percentile"
        validated = self._group(group, function)
        return ColumnExpr(
            build(
                "percentile",
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "direction": _enum_value(
                        direction,
                        "direction",
                        ("ascending", "descending"),
                        function,
                        "direction",
                    ),
                    "tie_method": _enum_value(
                        tie_method,
                        "rank_tie_method",
                        ("average", "min", "max"),
                        function,
                        "tie_method",
                    ),
                    "null_placement": _enum_value(
                        null_placement,
                        "null_placement",
                        ("exclude", "first", "last"),
                        function,
                        "null_placement",
                    ),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                },
            )
        )

    def demean(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        min_samples: int = 1,
    ) -> ColumnExpr:
        function = "cs.demean"
        validated = self._group(group, function)
        return ColumnExpr(
            build(
                "demean",
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                },
            )
        )

    def mean(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        min_samples: int = 1,
    ) -> ColumnExpr:
        """Repeat the complete group's valid-sample mean for every member."""

        function = "cs.mean"
        validated = self._group(group, function)
        return ColumnExpr(
            build(
                "cross_mean",
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                },
            )
        )

    def residual(
        self,
        dependent: ColumnExpr,
        independent: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        min_samples: int = 2,
    ) -> ColumnExpr:
        """Residual from an ordinary least-squares line within each group.

        Only rows with both numeric operands contribute to the fitted line.
        A constant independent sample produces null residuals.
        """

        function = "cs.residual"
        validated = self._group(group, function)
        return ColumnExpr(
            build(
                "residual",
                (
                    _column(dependent, function, "dependent")._node,
                    _column(independent, function, "independent")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                },
            )
        )

    def zscore(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        min_samples: int = 1,
        ddof: Literal[0, 1] = 0,
    ) -> ColumnExpr:
        function = "cs.zscore"
        validated = self._group(group, function)
        return ColumnExpr(
            build(
                "zscore",
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                    "ddof": CInt(_ddof(ddof, function)),
                },
            )
        )

    def winsorize(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        lower: float,
        upper: float,
        min_samples: int = 1,
    ) -> ColumnExpr:
        function = "cs.winsorize"
        validated = self._group(group, function)
        lower_value = _finite_bound(lower, function, "lower")
        upper_value = _finite_bound(upper, function, "upper")
        if not 0 <= lower_value <= upper_value <= 1:
            path = (
                f"calc_flow.symbolic.{function}.lower"
                if lower_value < 0 or lower_value > upper_value
                else f"calc_flow.symbolic.{function}.upper"
            )
            raise ValueError(
                f"{path}: invalid_literal: bounds must satisfy 0 <= lower <= upper <= 1"
            )
        return ColumnExpr(
            build(
                "winsorize",
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                    "lower": _number_value(lower_value),
                    "upper": _number_value(upper_value),
                },
            )
        )

    def _selection(
        self,
        kind: Literal["top", "bottom"],
        value: ColumnExpr,
        group: CrossSectionGroup,
        count: int,
        include_ties: bool,
        min_samples: int,
        /,
    ) -> ColumnExpr:
        function = f"cs.{kind}"
        validated = self._group(group, function)
        return ColumnExpr(
            build(
                kind,
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "count": CInt(
                        require_positive_int(
                            count, f"calc_flow.symbolic.{function}.count"
                        )
                    ),
                    "include_ties": CBool(_include_ties(include_ties, function)),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                },
            )
        )

    def top(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        count: int,
        include_ties: bool = True,
        min_samples: int = 1,
    ) -> ColumnExpr:
        """Select the largest valid values in each complete group."""

        return self._selection("top", value, group, count, include_ties, min_samples)

    def bottom(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        count: int,
        include_ties: bool = True,
        min_samples: int = 1,
    ) -> ColumnExpr:
        """Select the smallest valid values in each complete group."""

        return self._selection("bottom", value, group, count, include_ties, min_samples)

    def _quantile_selection(
        self,
        kind: Literal["top_quantile", "bottom_quantile"],
        value: ColumnExpr,
        group: CrossSectionGroup,
        fraction: float,
        min_samples: int,
        /,
    ) -> ColumnExpr:
        function = f"cs.{kind}"
        validated = self._group(group, function)
        threshold = _finite_bound(fraction, function, "fraction")
        if not 0 <= threshold <= 1:
            raise ValueError(
                f"calc_flow.symbolic.{function}.fraction: invalid_literal:"
                " fraction must be between 0 and 1"
            )
        return ColumnExpr(
            build(
                kind,
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "fraction": _number_value(threshold),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                },
            )
        )

    def top_quantile(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        fraction: float,
        min_samples: int = 1,
    ) -> ColumnExpr:
        """Select by average descending rank divided by valid group size."""

        return self._quantile_selection(
            "top_quantile", value, group, fraction, min_samples
        )

    def bottom_quantile(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        fraction: float,
        min_samples: int = 1,
    ) -> ColumnExpr:
        """Select by average ascending rank divided by valid group size."""

        return self._quantile_selection(
            "bottom_quantile", value, group, fraction, min_samples
        )

    def mean_fill(
        self,
        value: ColumnExpr,
        /,
        *,
        group: CrossSectionGroup,
        min_samples: int = 1,
    ) -> ColumnExpr:
        """Fill nulls with the complete group's mean while preserving NaN."""

        function = "cs.mean_fill"
        validated = self._group(group, function)
        return ColumnExpr(
            build(
                "mean_fill",
                (
                    _column(value, function, "value")._node,
                    *self._group_args(validated),
                ),
                {
                    "grouping": self._grouping(validated),
                    "min_samples": CInt(_min_samples(min_samples, function)),
                },
            )
        )


def _finite_bound(value: object, function: str, parameter: str, /) -> int | float:
    path = f"calc_flow.symbolic.{function}.{parameter}"
    if type(value) not in (int, float):
        raise TypeError(f"{path} must be a finite number; got {type_name(value)}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path}: invalid_literal: must be finite")
    return value


def _number_value(value: int | float, /) -> CValue:
    return CInt(value) if type(value) is int else CFloat(value)


class TableNamespace:
    """Table-scope bridging and structural operations."""

    __slots__ = ()

    def project(self, value: TableExpr, columns: Sequence[str], /) -> TableExpr:
        function = "table.project"
        return TableExpr(
            build(
                "project",
                (_table(value, function, "value")._node,),
                {"columns": _str_sequence(columns, function, "columns")},
            )
        )

    def filter(self, value: TableExpr, predicate: ColumnExpr, /) -> TableExpr:
        function = "table.filter"
        return TableExpr(
            build(
                "filter",
                (
                    _table(value, function, "value")._node,
                    _column(predicate, function, "predicate")._node,
                ),
                {},
            )
        )

    def attach_columns(
        self,
        value: TableExpr,
        array: ArrayExpr,
        /,
        *,
        names: Sequence[str],
    ) -> TableExpr:
        function = "table.attach_columns"
        return TableExpr(
            build(
                "attach_columns",
                (
                    _table(value, function, "value")._node,
                    _array(array, function, "array")._node,
                ),
                {"names": _str_sequence(names, function, "names")},
            )
        )

    def asof_join(
        self,
        left: TableExpr,
        right: TableExpr,
        /,
        *,
        tolerance: timedelta,
        limits: AsofStateLimits,
        **options: Unpack[_AsofJoinOptions],
    ) -> TableExpr:
        """Declare a bounded backward ASOF join for batch or stream execution.

        ``collect`` consumes complete finite inputs. ``stream`` finalizes each
        match when both inputs pass its event time or end.

        ``keys`` can override the inputs' entity keys. Time and sequence come
        from their current temporal metadata. ``late_policy`` is ``"error"``
        by default, or ``"drop"``. ``prefixes`` defaults to ``("left", "right")``.
        """
        from calc_flow.symbolic.asof import _AsofOptions, declare_asof

        return declare_asof(left, right, tolerance, limits, _AsofOptions(**options))

    stream_asof_join = asof_join

    def stream_join(
        self,
        left: TableExpr,
        right: TableExpr,
        /,
        *,
        left_keys: Sequence[str],
        right_keys: Sequence[str],
        left_event_time: str,
        right_event_time: str,
        bounds: JoinTimeBounds,
        limits: JoinStateLimits,
        join_type: str = "inner",
        left_prefix: str = "left",
        right_prefix: str = "right",
        output_entity_by: Sequence[str] = (),
        output_event_time: str | None = None,
        output_sequence_by: Sequence[str] = (),
    ) -> TableExpr:
        """Declare a bounded native inner, left semi, or left anti join.

        An inner join produces pairs. A left semi join emits an original left
        row once when any right row satisfies the keys and inclusive bounds.
        A left anti join emits an unmatched left row when absence is established
        by right progress or EOF. Identical left rows keep separate identities.

        Finite limits cover each complete input Batch, including all RecordBatches.
        Each finite execution owns fresh state. Streaming state persists across batches.
        Output ordering is optional for a terminal row-local join. Declare all
        three output ordering arguments when the result feeds another join or
        a stateful symbolic stage.
        """

        from calc_flow.join_spec import (
            require_distinct_prefixes,
            require_equal_key_counts,
            require_event_time_columns,
            require_join_bounds,
            require_join_limits,
            require_join_type,
            timedelta_micros,
        )

        function = "table.stream_join"
        left_value = _table(left, function, "left")
        right_value = _table(right, function, "right")
        left_key_values = _str_sequence(left_keys, function, "left_keys")
        right_key_values = _str_sequence(right_keys, function, "right_keys")
        if not left_key_values.items or not right_key_values.items:
            raise ValueError(
                "calc_flow.symbolic.table.stream_join.keys: invalid_literal:"
                " key sequences must be non-empty"
            )
        require_equal_key_counts(
            tuple(item.value for item in left_key_values.items),
            tuple(item.value for item in right_key_values.items),
        )
        require_event_time_columns(left_event_time, right_event_time)
        require_join_bounds(bounds)
        require_join_limits(limits)
        require_distinct_prefixes(left_prefix, right_prefix)
        output_entities = _str_sequence(output_entity_by, function, "output_entity_by")
        output_sequences = _str_sequence(
            output_sequence_by, function, "output_sequence_by"
        )
        has_output_event_time = output_event_time is not None
        has_output_entities = bool(output_entities.items)
        has_output_sequences = bool(output_sequences.items)
        if any(
            (has_output_event_time, has_output_entities, has_output_sequences)
        ) and not all(
            (has_output_event_time, has_output_entities, has_output_sequences)
        ):
            raise ValueError(
                "calc_flow.symbolic.table.stream_join.output_ordering:"
                " invalid_literal: output ordering requires non-empty"
                " output_entity_by, output_event_time, and output_sequence_by"
            )
        attrs = {
            "left_keys": left_key_values,
            "right_keys": right_key_values,
            "left_event_time": CStr(left_event_time),
            "right_event_time": CStr(right_event_time),
            "before_micros": CInt(timedelta_micros(bounds.before, "before")),
            "after_micros": CInt(timedelta_micros(bounds.after, "after")),
            "max_state_rows_per_side": CInt(limits.max_state_rows_per_side),
            "max_state_bytes_per_side": CInt(limits.max_state_bytes_per_side),
            "max_matches_per_input_batch": CInt(limits.max_matches_per_input_batch),
            "left_prefix": CStr(left_prefix),
            "right_prefix": CStr(right_prefix),
        }
        if require_join_type(join_type) != "inner":
            attrs["join_type"] = CStr(join_type)
        if has_output_event_time:
            attrs.update(
                {
                    "output_entity_by": output_entities,
                    "output_event_time": CStr(
                        require_non_empty_str(
                            output_event_time,
                            f"calc_flow.symbolic.{function}.output_event_time",
                        )
                    ),
                    "output_sequence_by": output_sequences,
                }
            )
        return TableExpr(
            build(
                "stream_join",
                (left_value._node, right_value._node),
                attrs,
                version=2 if has_output_event_time else 1,
            )
        )


class LinalgNamespace:
    """Explicit table/array boundary operations."""

    __slots__ = ()

    def from_columns(
        self,
        value: TableExpr,
        /,
        *,
        columns: Sequence[str],
        backend: str,
    ) -> ArrayExpr:
        function = "linalg.from_columns"
        backend_value = require_non_empty_str(
            backend, f"calc_flow.symbolic.{function}.backend"
        )
        return ArrayExpr(
            build(
                "from_columns",
                (_table(value, function, "value")._node,),
                {
                    "columns": _str_sequence(columns, function, "columns"),
                    "backend": CStr(backend_value),
                },
            )
        )

    def matmul(
        self,
        left: ArrayExpr,
        right: ArrayExpr | Parameter[ArrayExpr],
        /,
    ) -> ArrayExpr:
        function = "linalg.matmul"
        left_node = _array(left, function, "left")._node
        if isinstance(right, ArrayExpr) or (
            isinstance(right, Parameter) and right.kind == "array"
        ):
            right_node = right._node
        else:
            raise namespace_error(
                function,
                "right",
                "ArrayExpr | Parameter[ArrayExpr]",
                right,
            )
        return ArrayExpr(build("matmul", (left_node, right_node), {}))


class WindowNamespace:
    """Cardinality-changing event-time windows."""

    __slots__ = ()

    @staticmethod
    def _aggregate(
        function: Literal["count", "sum", "min", "max", "avg"],
        column: str,
        output: str,
        /,
    ) -> WindowAggregate:
        path = f"calc_flow.symbolic.window.{function}"
        return WindowAggregate(
            function,
            require_non_empty_str(column, f"{path}.column"),
            require_non_empty_str(output, f"{path}.output"),
        )

    def count(self, column: str, /, *, output: str) -> WindowAggregate:
        """Count the non-null values of a named input column."""

        return self._aggregate("count", column, output)

    def sum(self, column: str, /, *, output: str) -> WindowAggregate:
        """Sum the non-null values of a named numeric input column."""

        return self._aggregate("sum", column, output)

    def min(self, column: str, /, *, output: str) -> WindowAggregate:
        """Find the minimum non-null value of a named input column."""

        return self._aggregate("min", column, output)

    def max(self, column: str, /, *, output: str) -> WindowAggregate:
        """Find the maximum non-null value of a named input column."""

        return self._aggregate("max", column, output)

    def avg(self, column: str, /, *, output: str) -> WindowAggregate:
        """Compute the arithmetic mean of a named numeric input column."""

        return self._aggregate("avg", column, output)

    def tumbling(
        self,
        value: TableExpr,
        /,
        *,
        event_time: str,
        size_micros: int,
        group_by: Sequence[str] = (),
        aggregates: Sequence[WindowAggregate] | None = None,
    ) -> TableExpr:
        """Declare a fixed UTC tumbling window; aggregates opt into execution."""

        function = "window.tumbling"
        groups = _str_sequence(group_by, function, "group_by")
        return TableExpr(
            build(
                "window_tumbling",
                (_table(value, function, "value")._node,),
                {
                    "event_time": CStr(
                        require_non_empty_str(
                            event_time,
                            f"calc_flow.symbolic.{function}.event_time",
                        )
                    ),
                    "size_micros": _window_micros(
                        size_micros, function, "size_micros", aggregates is not None
                    ),
                    "group_by": groups,
                    **_window_aggregate_attrs(aggregates, function, groups),
                },
                version=1 if aggregates is None else 2,
            )
        )

    def hopping(
        self,
        value: TableExpr,
        /,
        *,
        event_time: str,
        size_micros: int,
        slide_micros: int,
        group_by: Sequence[str] = (),
        aggregates: Sequence[WindowAggregate] | None = None,
    ) -> TableExpr:
        """Declare a fixed UTC hopping window; aggregates opt into execution."""

        function = "window.hopping"
        groups = _str_sequence(group_by, function, "group_by")
        return TableExpr(
            build(
                "window_hopping",
                (_table(value, function, "value")._node,),
                {
                    "event_time": CStr(
                        require_non_empty_str(
                            event_time,
                            f"calc_flow.symbolic.{function}.event_time",
                        )
                    ),
                    "size_micros": _window_micros(
                        size_micros, function, "size_micros", aggregates is not None
                    ),
                    "slide_micros": _window_slide(
                        size_micros, slide_micros, aggregates is not None
                    ),
                    "group_by": groups,
                    **_window_aggregate_attrs(aggregates, function, groups),
                },
                version=1 if aggregates is None else 2,
            )
        )


def _window_micros(value: int, function: str, field: str, executable: bool, /) -> CInt:
    path = f"calc_flow.symbolic.{function}.{field}"
    micros = require_positive_int(value, path)
    if executable and micros > 2**64 - 1:
        raise ValueError(f"{path}: invalid_literal: must not exceed 2^64 - 1")
    return CInt(micros)


def _window_slide(size: int, slide: int, executable: bool, /) -> CInt:
    value = _window_micros(slide, "window.hopping", "slide_micros", executable)
    if executable and (size % slide != 0 or not 1 <= size // slide <= 1024):
        raise ValueError(
            "calc_flow.symbolic.window.hopping.slide_micros: invalid_literal:"
            " size must be an integer multiple of slide with overlap from 1 to 1024"
        )
    return value


def _window_aggregate_attrs(
    aggregates: Sequence[WindowAggregate] | None,
    function: str,
    groups: CSeq,
    /,
) -> dict[str, CValue]:
    if aggregates is None:
        return {}
    if isinstance(aggregates, (str, bytes)) or not isinstance(aggregates, Sequence):
        raise namespace_error(
            function, "aggregates", "Sequence[WindowAggregate]", aggregates
        )
    declarations = tuple(aggregates)
    path = f"calc_flow.symbolic.{function}"
    if not declarations:
        raise ValueError(f"{path}.aggregates: invalid_literal: must not be empty")
    names = _window_group_names(groups, function)
    for index, aggregate in enumerate(declarations):
        if type(aggregate) is not WindowAggregate:
            raise namespace_error(
                function, f"aggregates[{index}]", "WindowAggregate", aggregate
            )
        _window_output_name(
            aggregate.output, names, f"{path}.aggregates[{index}].output"
        )
        names.add(aggregate.output)
    return {
        "aggregates": CSeq(
            tuple(
                CMap.from_mapping(
                    {
                        "function": CStr(aggregate.function),
                        "column": CStr(aggregate.column),
                        "output": CStr(aggregate.output),
                    }
                )
                for aggregate in declarations
            )
        )
    }


def _window_group_names(groups: CSeq, function: str, /) -> set[str]:
    names = {"window_start", "window_end"}
    for index, group in enumerate(groups.items):
        parameter = f"group_by[{index}]"
        if not isinstance(group, CStr):
            raise namespace_error(function, parameter, "str", group)
        path = f"calc_flow.symbolic.{function}.{parameter}"
        _window_output_name(group.value, names, path)
        names.add(group.value)
    return names


def _window_output_name(name: str, names: set[str], path: str, /) -> None:
    if name in names:
        raise ValueError(
            f"{path}: duplicate_name: output name {name!r} is already used"
        )


row = RowNamespace()
ts = TsNamespace()
cs = CsNamespace()
table = TableNamespace()
linalg = LinalgNamespace()
window = WindowNamespace()
