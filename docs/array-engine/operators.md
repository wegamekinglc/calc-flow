# Array operator contracts

[Array engine](README.md) · [Table engine](../table-engine/README.md)

## Operator identifiers

Array operation identifiers use lowercase ASCII snake case for Python
callables, serialized `op` and `function` values, and sequence kernel names.
Examples include `rolling_mean`, `logical_not`,
and `stochrsi`. Rust type names such as `PreparedPlan` describe types.
TA-Lib is the library name. Use `from calc_flow import array as cfa` and
`cfa.ta.sma(...)` to call its Calc Flow adapter.

### Finite native provider documents

`native:array_expr@1` admits IR versions 1 and 2. Version 1 has the following
`op` values:

- `input`, `literal`
- `unary`, `binary`, `where`, `reduce`
- `rolling_mean`, `ewma`

Version 2 also admits `rolling_std`, `matmul`, `reshape`, and `transpose`.
`native:table_array@1` admits the version 2 vocabulary. The table bridge
enforces row lineage and separate stream admission rules.

| Node     | `function` values                                                                                                                                                  |
|----------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `unary`  | `neg`, `abs`, `sqrt`, `log`, `exp`, `logical_not`                                                                                                                  |
| `binary` | `add`, `subtract`, `multiply`, `divide`, `pow`, `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`, `logical_and`, `logical_or`, `logical_xor` |
| `reduce` | `sum`, `mean`, `min`, `max`. IR 2 also admits `var` and `std`                                                                                                      |

Use the [Rust provider reference](rust-api.md#native-array-batch-provider) for
the document layout and the [bridge contract](rust-api.md#native-tablearray-bridge)
for table bindings.

### Prepared native graph documents

A [prepared graph](rust-api.md#prepared-native-array-graphs) uses a flat `op`
value per operation. Input positions and output ports are references in the
graph; input declarations are separate from operation nodes.

- Scalars and selection use `literal` and `where`.
- Numeric unary operations use `neg`, `abs`, `sqrt`, `log`, and `exp`.
- Numeric binary operations use `add`, `subtract`, `multiply`, `divide`, and `pow`.
- Comparisons use `equal`, `not_equal`, `less`, `less_equal`, `greater`, and
  `greater_equal`.
- Boolean operations use `logical_not`, `logical_and`, `logical_or`,
  and `logical_xor`.
- TA-Lib nodes use `bop`, `sma`, `bbands`, `mavp`, `stochrsi`,
  `minmaxindex`, `cdlengulfing`, and `supertrend`.

### Sequence kernel documents

`native:array_sequence@1` uses `kernel.function`. The vocabulary grows with
the IR version:

| IR version | Kernel functions added |
|------------|------------------------|
| 1          | `rolling_mean`, `ewma` |
| 2          | `rsi`, `atr`           |
| 3          | `macd_components`      |
| 4          | `rolling_std`          |

IR 4 also selects the exact implementation of `rolling_mean`. The lowercase
kernel name, IR version, parameters, and layout contribute to the checkpoint
identity. Keep the original wire values when reopening a saved project or
sequence. See [sequence recovery](sequence-recovery.md).

### Optional NumPy and JAX provider documents

The shared `symbolic_matrix@1` parser accepts `input`, `weights`, `literal`,
`neg`, `not`, `matmul`, `add`, `sub`, `mul`, `truediv`, `eq`, `ne`,
`lt`, `le`, `gt`, `ge`, `and`, and `or`. Both providers' `expression@1`
evaluators accept the function names `sum`, `mean`, `min`, `max`,
`reshape`, and `transpose`. These names belong to the specified provider
format. See [NumPy and JAX](python-api.md#numpy-and-jax).

## Choose a Python entry point

| Entry point                            | Accepted declarations or inputs                                                        | Result                          |
|----------------------------------------|----------------------------------------------------------------------------------------|---------------------------------|
| `cfa.<operator>(owners, ...)`          | Eager native owners. TA direct calls also accept inputs eligible for strict borrowing. | One owner or typed result tuple |
| `expr.collect_array(inputs, ...)`      | One admitted native expression with array, table, or SQL roots and declared bindings   | One `NativeArray`               |
| `program.prepare_arrays(...).run(...)` | Pure native batch graph with exact named `NativeArray` inputs                          | Named `NativeArray` results     |
| `program.collect_arrays(inputs, ...)`  | Same pure native graph and bindings                                                    | Named `NativeArray` results     |
| `expr.session(...)`                    | Supported sequence directly over one ordered, rank-one native floating input           | One owner per pushed chunk      |

Python exposes arithmetic, comparisons, negation, and Boolean operators on
`ArrayExpr`. The Rust prepared document also accepts operations such as
`abs`, `sqrt`, `log`, `exp`, `pow`, `logical_xor`, and `where`. Check the
entry point before using an operation exposed in another form. For example,
prepared graphs accept rank-one Int32 bindings for pass-through and Int32
comparisons. The standalone provider descriptor used by `collect_array`
does not admit Int32 input declarations. Prepared graphs admit TA-Lib symbolic
calls. The existing collection path admits reductions, reshape, transpose,
and row sequences.

See the [Python array API](python-api.md#prepared-native-array-graphs) for
declaration and binding examples.

## Table counterparts

Compare values after aligning input dtype, table entity and order, window
geometry, warmup, and missing-value policy. A vector represents one ordered
table entity. An array axis reduction represents a reduction over one column
of selected rows. Table event-time frames and cross-entity calculations have
their own geometry.

| Calculation                                    | Array call                                 | Table call or expression                               | Shared input and parameters                                                             |
|------------------------------------------------|--------------------------------------------|--------------------------------------------------------|-----------------------------------------------------------------------------------------|
| Trailing mean                                  | `rolling_mean(x, window=n, min_periods=m)` | `ts.mean(x, window=rows(n), min_periods=m)`            | Same ordered rows, `n` and `m`                                                          |
| Trailing standard deviation                    | `rolling_std(x, window=n, ddof=d)`         | `ts.stddev(x, window=rows(n), ddof=d)`                 | Same ordered rows, `min_periods` and `ddof`                                             |
| Exponential weighted mean                      | `ewma(x, span=s, min_periods=m)`           | `ts.ewma(x, span=s, min_periods=m)`                    | Unadjusted weights and the same warmup                                                  |
| Wilder RSI                                     | `rsi(x, period=p)`                         | `ts.rsi(x, period=p)`                                  | Same ordered prices and segment resets                                                  |
| Wilder ATR                                     | `atr(high, low, close, period=p)`          | `ts.atr(high, low, close, period=p)`                   | Same ordered OHLC rows and segment resets                                               |
| MACD components                                | `macd_components(x, ...)`                  | `ts.macd_components(x, ...)`                           | Same spans and min periods. Match `line`, `signal`, and `histogram`.                    |
| Column reduction                               | `sum`, `mean`, `min`, `max`                | Column `sum`, `mean`, `min`, `max`                     | Default skips nulls. Min/max preserve the selected float bits.                          |
| Variance and standard deviation                | `var`, `std`                               | SQL `var_pop`, `var_samp`, `stddev_pop`, `stddev_samp` | Default skips nulls. Use `ddof=0` for population and `ddof=1` for sample.               |
| Conditional selection                          | `where(condition, yes, no)`                | `row.where(condition, yes, no)`                        | False and null select the false branch.                                                 |
| Floating comparison                            | `equal`, `less` and related comparisons    | Column comparison operators                            | Same dtype, ordered NaNs, equal signed zeros, and null propagation.                     |
| Square root, natural logarithm and exponential | `sqrt`, `log`, `exp`                       | `row.sqrt`, `row.log`, `row.exp`                       | Float64 output for either floating input dtype. SQL lowering uses `ln` for natural log. |
| Addition and multiplication                    | `add`, `multiply` or array expressions     | Column `+`, `*`                                        | Same admitted Float64 operands and broadcast-compatible scalar or rows                  |

The comparison uses the documented [table expression
API](../table-engine/expressions.md). The TA-Lib `sma` and `bbands` adapters
use TA-Lib lookbacks and require finite, non-null inputs. Use `rolling_mean`
for the native table row-window mean.

### Parity review

Array and table default reductions of `[1.0, null, 3.0]` return `4.0`, `2.0`,
`1.0`, and `3.0` for sum, mean, min, and max respectively. Array callers can
set `skip_nulls=False` to propagate nulls. In a Float64 comparison the same
positive NaN compares equal to itself and greater than finite values. Min of
`[1.0, nan, 3.0]` with a positive NaN returns `1.0`.

The following cases differ for the current public inputs.

| Case                                 | Array behavior                                              | Table behavior                                     |
|--------------------------------------|-------------------------------------------------------------|----------------------------------------------------|
| Float32 input plus a Float64 literal | Prepared graph promotes to Float64                          | Table declaration requires an explicit cast        |
| `pow([2.0, 3.0], [3.0, 2.0])`        | Admits a finite scalar exponent with magnitude at most 64   | Admits paired row exponents and returns [8.0, 9.0] |
| Reduction of an Int32 vector         | Native reductions admit Float32 and Float64                 | Table column reductions also admit Int32           |
| `mean([1e308, 1e308])`               | Returns `1e308` by dividing the exact total before rounding | SQL `avg` returns positive infinity                |
