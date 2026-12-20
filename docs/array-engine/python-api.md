# Array engine Python API

[Engine index](README.md) · [Operator reference](operators.md)

- [Native storage and buffer sharing](#native-arrays)
- [TA-Lib batch indicators](#ta-lib-batch-indicators)
- [Prepared native array graphs](#prepared-native-array-graphs)
- [Native elementwise operations](#native-elementwise-operations)
- [Native sequence provider](#native-sequence-provider)
- [Native ArrayExpr declarations and collection](#native-arrayexpr-declarations-and-collection)
- [Native array sessions](#native-array-sessions)
- [NumPy and JAX](#numpy-and-jax)

## Native arrays

`calc_flow.array` exposes owned CPU arrays and synchronous Rust calculations.
The native owner accepts float32, float64, int32 and Boolean scalars, vectors and
packed row-major matrices. Arrow imports retain the producer's buffer owners.
NumPy is optional and imported only for NumPy conversion.

```python
import pyarrow as pa
import calc_flow.array as cfa
from calc_flow import Batch

values = cfa.from_arrow(pa.array([2.0, None, 4.0]))
assert values.dtype == "float64"
assert values.shape == (3,)
assert cfa.sum(values).to_arrow().to_pylist() == [6.0]
assert cfa.mean(values).to_arrow().to_pylist() == [3.0]
assert cfa.ewma(values, span=3).to_arrow().to_pylist() == [2.0, 2.0, 3.0]
batch = Batch.from_array(values, backend="native", metadata={"source": "prices"})
assert batch.array.to_arrow().to_pylist() == [2.0, None, 4.0]
```

`NativeArray` has read-only `dtype`, `shape`, `element_count`, `estimated_bytes` and
`retained_buffer_bytes` properties. `len(array)` counts logical rows, including
one row for a scalar. Matrices count their first dimension as rows;
`element_count` counts flat positions, so shape `(3, 0)` has three rows and no
positions. Arrow export is flat; NumPy export restores the stored shape. Byte estimates charge visible values, validity and shape;
retained bytes count backing-buffer capacities, rather than process RSS.
`from_arrow(array, shape=())` declares a scalar and requires one element;
the default shape is `(len(array),)`. `from_numpy(ndarray)` accepts exact native-endian
bool/float32/float64/int32 ndarrays with zero, one or two dimensions, including
empty vectors and zero-sized matrix axes.

`to_arrow()` preserves validity. `to_numpy()` rejects arrays containing nulls
unless a numeric `fill_value` is supplied, for example
`values.to_numpy(fill_value=float("nan"))`. Boolean arrays also accept Boolean
fill values. Rust reads the Arrow validity bitmap, fills only null positions,
and unpacks Boolean values. Int32 arrays require integer fill values in the
signed 32-bit range. Valid NaN values remain valid NaNs. NumPy views
the resulting immutable bytes without an additional copy. Neither the returned
array nor its base arrays can regain write access. Conversions never mutate
the caller's array.

Use `array.asarray(values, copy=False)` to require shared storage. It returns
an existing `NativeArray` by identity and borrows supported aligned PyArrow
arrays. The Arrow producer must keep borrowed values and validity stable for
the lifetime of every consumer. In particular, writing through a NumPy alias
to a borrowed PyArrow buffer violates this contract. Nullable primitive slices imported
from Arrow keep the values and validity buffers and their original shared
offset when exported after an aliasing reshape, transpose, or native Batch
roundtrip.

NumPy borrowing requires a native-endian float32, float64 or int32 array of rank zero
through two with natural alignment and C-contiguous storage. The underlying
owner must be verifiably immutable, such as immutable bytes or a compatible
native array. Compatible read-only memoryviews and buffer-backed
`__array_interface__` exporters are also accepted. A read-only view of a
writable owner or a descriptor carrying only an external pointer raises
`BufferError`. Use `from_numpy(values)` or `asarray(values, copy=True)`
with an ordinary ndarray to take a snapshot of mutable input.

`NativeArray.to_numpy(copy=False)` shares dense floating-point or Int32 values and retains
their native owner. It requires NumPy and accepts arrays without actual nulls.
Use `to_arrow()` to share packed Boolean values or retain null masks, or use the
copying NumPy conversion above. `numpy.asarray(owner)` uses the same view when
the requested dtype and layout match; NumPy 2 also accepts
`numpy.asarray(owner, copy=False)` to require sharing. [Array guide](guide.md#share-array-buffers)

Int32 arrays preserve signed integer values through comparisons, `where`,
`reshape`, and `transpose`. Comparing or selecting Int32 values requires
matching Int32 operands. Construct a scalar branch explicitly with
`from_numpy(np.array(0, dtype="int32"))`. Arithmetic, matrix products and
reductions require floating-point operands. Array expressions and sessions
continue to use the dtypes declared in their respective capability rules.

`sum`, `mean`, `min`, `max`, `var`, and `std` return scalar native arrays
and skip nulls by default, matching table aggregation. Pass
`skip_nulls=False` to propagate nulls. Empty or all-null
inputs produce null scalars. Sum, mean, variance and standard deviation return
Float64. Min and max retain the input dtype and use the table ordering for
NaN, infinity and signed zero. For `var` and `std`, `ddof` accepts 0 and 1
and defaults to 1. A lane with at most `ddof` accepted samples returns null.
With enough samples, a valid NaN or infinity produces a valid NaN.

`ewma(values, span=..., min_periods=1)` returns an aligned float64 vector,
seeds from the first valid value, and shares the table EWMA transition.
Null and NaN observations are skipped; their readout carries prior state once
the valid-observation warmup is met. `min_periods` may exceed `span`.

`rolling_mean(values, window=..., min_periods=1)` uses a row window: nulls and
NaNs occupy positions without counting as valid samples. `min_periods` must be
between one and the window size. It returns an aligned float64 vector and shares
the table rolling mean's compensated sliding sum, divided only at readout.

`rolling_std(values, window=..., min_periods=1, ddof=1)` returns an aligned
float64 vector using shifted, compensated sliding moments. Null and NaN
observations occupy positions in the window and do not count toward
`min_periods`. A window emits null until it has at least `min_periods` samples
and more than `ddof` samples. Infinity counts as a sample and produces a valid
NaN after warm-up. `min_periods` must be between one and the window size and
`ddof` must be 0 or 1. For differing finite samples, a scaled calculation
handles windows whose squared offsets are too small or too large for the
sliding accumulator.

`rsi(values, period=n)` and `atr(high, low, close, period=n)` use Wilder
transitions and return nullable float64 vectors aligned to the inputs. Period
is required and must be an exact positive Python integer no larger than
`2**64 - 1`; Boolean values are rejected. Inputs must be immutable NativeArray
float32/float64 vectors. ATR permits mixed floating dtypes, requires equal
lengths and uses no broadcasting. The eager functions need no provider
registration or NumPy/JAX import.

```python
import pyarrow as pa
import calc_flow.array as cfa

close = cfa.from_arrow(pa.array([10.0, 11.0, 12.0, 11.0, 11.0]))
high = cfa.from_arrow(pa.array([11.0, 12.0, 13.0, 12.0, 12.0]))
low = cfa.from_arrow(pa.array([9.0, 10.0, 11.0, 10.0, 10.0]))
assert cfa.rsi(close, period=2).to_arrow().to_pylist() == [
    None,
    None,
    100.0,
    50.0,
    50.0,
]
assert cfa.atr(high, low, close, period=2).to_arrow().to_pylist() == [
    None,
    None,
    2.0,
    2.0,
    2.0,
]
```

The first complete row establishes the previous price/close. The first valid
output follows `period` differences or true ranges, at index `period` in a
complete segment. A null or NaN resets warm-up; any missing ATR operand resets
all three inputs' segment. Valid infinities and unrepresentable finite
differences fail the call before publishing output. ATR checks every valid
operand for infinity even when another operand is missing, and validates
finite `high >= low` and `high - low` whenever that pair is present.

Flat RSI is 50; a positive-gain/zero-loss mean gives 100 and the reverse gives
0. Seeds and later means use the specified float64 incremental operation
order. Underflow can change the normalized ratio substantially: period 2 over
`[0.0, 2**-1074, 0.0]` yields `[None, None, 100.0]`, although its exact rational
ratio would give 50. All valid results follow the float64 transition, including
that case. Period one first returns at the second complete row. Large periods
use constant numerical state; `period=2**64 - 1` cannot complete warm-up before
the checked processed-position counter is exhausted.

`macd_components(values, fast_span=12, slow_span=26, signal_span=9,
min_periods=1, signal_min_periods=1)` returns a frozen, slotted
`calc_flow.MacdOutputs[NativeArray]`, also exported by `calc_flow.array`.
Its `line`, `signal` and `histogram` fields hold three immutable, aligned
nullable float64 arrays. Input must be one native float32/float64 vector;
`from_arrow` and `from_numpy` remain the explicit import boundaries.

All five counts are exact positive u64 values, with `fast_span < slow_span`.
Both minima may exceed their respective spans. The line is fast EWMA minus
slow EWMA, signal is the EWMA of that line, and histogram is line minus signal.
A null or NaN price skips the price averages but can yield a carried line;
that carried line still advances the signal average. Infinity and generated
NaN follow existing EWMA/subtraction arithmetic. The three recurrences advance
together even when the caller consumes only one field. `execution.max_elements`
counts all three output lengths, and the allocation limit includes all three
arrays. There are no Python indicator state handles.

### TA-Lib batch indicators

`calc_flow.array.ta` provides `bop`, `sma`, `bbands`, `mavp`, `stochrsi`,
`minmaxindex`, `cdlengulfing`, and `supertrend` from TA-Lib 0.8.4.
The selectable moving-average branches of `bbands`, `mavp`, and
`stochrsi` use simple moving averages. Inputs are rank-one Float64 arrays.
`bop` and `cdlengulfing` take four equal-length arrays in open, high, low,
close order. Eager calls can borrow compatible inputs through
`array.asarray(..., copy=False)`. The callable returned by `ta.<op>.prepare`
accepts `NativeArray` owners and reuses its validated parameters and limits
across independent batches. To include an indicator in a prepared array
graph, call the operator with `ArrayExpr` operands and name its result ports
in the program.

```python
from calc_flow import array as cfa
import pyarrow as pa

close = cfa.from_arrow(pa.array([1.0, 2.0, 3.0, 4.0]))
bands = cfa.ta.bbands.prepare(time_period=2, nb_dev_up=1.0, nb_dev_dn=3.0)
result = bands(close)
if result.real_middle_band.to_arrow().to_pylist() != [None, 1.5, 2.5, 3.5]:
    raise ValueError("unexpected Bollinger Bands warmup or middle band")
```

Results have the input length, with nulls for the prefix before the first
calculated value. Empty input produces empty results. The inputs must be finite
and have no nulls. TA-Lib can produce non-finite numeric results for some finite
inputs under its arithmetic rules. The band result contains
`real_upper_band`, `real_middle_band`, and `real_lower_band`, which share one
validity bitmap when warmup needs one.

`sma` defaults to a 30-row period and accepts periods from 1 through 100,000.
`bbands` defaults to 20 rows and a multiplier of 2 on each side. It accepts
periods from 2 through 10,000 and multipliers from −3e37 through 3e37.
`ma_type=0` selects the supported simple moving average branch. The output budget counts
all result positions, packed validity, and shape descriptors. `bbands` separately
caps its worst-case seed and variance rebuilds at 100 million value visits per
call. If the series has at least one valid output, this bound charges
`(period - 1) + 3 * period * output_count`. TA-Lib runs the entire admitted
series in one call so its recurrence continues across every row. Python signals
are checked before the Rust call and again before returning a result or error.

`minmaxindex` defaults to 30 rows and accepts periods from 2 through 100,000.
It returns `min_idx` and `max_idx` as Int32 owners with a shared warmup mask.
Indices are zero-based within the entire input array, including a sliced array
passed as the input. Equal extrema use the latest index. The possible rescans
are limited to 100 million value visits per call, with a charge of
`2 * (period - 1) * output_count`. `cdlengulfing` returns a single Int32 owner.
Its first two items are null. Bullish scores are `100` or `80` and bearish
scores are `-100` or `-80`. Zero is a valid neutral score.

`ta.supertrend(high, low, close, time_period=10, multiplier=3.0)` returns
`supertrend`, a Float64 trailing band, and `trend`, an Int32 direction
that is +1 while tracking the lower band and −1 while tracking the upper
band. The outputs share a warmup bitmap. Periods range from 2 to 100,000
and multipliers from 0 through 3e37. The default TA-Lib settings start
in an upward trend at the first valid result. Use `ta.supertrend.prepare(...)`
to reuse the configuration with new native HLC columns. The values occupy
12 bytes per input position. The allocation limit also charges both shape
descriptors and one validity bitmap. The upstream kernel carries the ATR
and bands as scalar state. The linear batch call admits at most 10 million
input rows.

#### `mavp` and `stochrsi`

`ta.mavp(values, periods, min_period=2, max_period=30, ma_type=0)` accepts two
equal-length Float64 columns. At each output row, TA-Lib clamps that row's
period to the inclusive bounds, truncates the result to an integer, and returns
the corresponding simple moving average of prices. Both bounds are integers
in 1 through 10,000, with `min_period <= max_period`. The warmup is
`max_period - 1` for any period column, including a constant one.

`ta.stochrsi(values, time_period=14, fast_k_period=5, fast_d_period=3,
fast_d_ma_type=0)` computes RSI, its stochastic position `fast_k`, and the
simple moving average of that position `fast_d`. Both result owners share the
warmup bitmap. The RSI period accepts 2 through 100,000, fast K accepts 1
through 100,000, and
fast D accepts 1 through 10,000. The warmup is
`time_period + fast_k_period + fast_d_period - 2`. For both functions, 0
selects simple moving averages. Use `.prepare(...)` to fix options and limits.

Both functions charge kernel scratch against `execution.max_allocation_bytes`
before allocating their result buffers. A call with no output past warmup
charges zero scratch. For `mavp` with `m` calculated rows, let `a` and `b`
be the smallest and largest effective periods at those rows. A single period
uses `4m` bytes. Mixed periods use `16m + 4(b - a + 2)` bytes. The worst-case
moving-average price visits are bounded by
`min(m, b - a + 1) * (b - 1 + 2m)`. For `stochrsi` over `n` input rows,
let `t = n - time_period` and `u = t - fast_k_period + 1`. Its two live
Float64 work vectors occupy `8(t + u)` bytes. Its worst-case min/max window
rescans visit at most `2 * fast_k_period * u` positions. A bound above
100 million visits rejects the call. Linear input validation, grouping, and
output construction are separate from those repeated-window bounds.

For example, with 1,024 rows and 64-bit shape entries, `mavp` at default settings
with effective periods spanning 2 through 29 uses 8,328 output bytes and 16,036
scratch bytes. An allocation budget of 24,364 bytes admits the call. Default
`stochrsi` needs 16,528 output bytes and 16,128 scratch bytes, for a total of
32,656 bytes. The pinned-kernel allocation tests measure four simultaneous
scratch allocations for this `mavp` case and two for `stochrsi`. These byte counts
exclude borrowed inputs and fixed object and allocator overhead.

### Prepared native array graphs

Use `Program.prepare_arrays(*, runtime, array_options=None)` to compile a
batch program with named native array outputs into a
`calc_flow.array.PreparedArrayGraph`.
Call `calc_flow.array.register_native(runtime)` before preparing the program.
Declare each input with native `array_input` and use it in at least one
output. The graph supports native array inputs, literals, TA-Lib indicators,
and supported elementwise `ArrayExpr` operations. See the
[operator reference](operators.md) for supported execution paths.

```python
import calc_flow as cf
import pyarrow as pa
from calc_flow import array as cfa

runtime = cf.Runtime()
cfa.register_native(runtime)
close = cf.array_input("close", dtype="float64", shape=(None,))
bands = cfa.ta.bbands(close, time_period=2)
indices = cfa.ta.minmaxindex(close, time_period=2)
program = (
    cf.Program("bands_and_indices", mode="batch")
    .with_input(close)
    .output("upper_band", bands.real_upper_band)
    .output("max_index", indices.max_idx)
)

plan = program.prepare_arrays(runtime=runtime)
prices = cfa.asarray(pa.array([9.0, 11.0, 10.0]), copy=False)
results = plan.run({"close": prices})
if results["max_index"].to_arrow().to_pylist() != [None, 1, 1]:
    raise ValueError("unexpected minmaxindex result")
```

The [runnable prepared graph example](../../examples/native_prepared_graph.py)
also checks buffer identity and reuses the plan with different inputs.

`PreparedArrayGraph.run(bindings, /)` accepts a mapping with exactly the
declared input names and `NativeArray` values. Missing or extra names raise
`ValueError`. A value of the wrong Python type raises `TypeError`. Every run
validates native dtypes, ranks and declared extents. It binds the owners once
and releases the GIL for native execution. A multi-output indicator executes
once if several of its ports are used. The returned dictionary follows
output declaration order and each value retains its dtype and validity.

Use the same graph with new owners. `Program.collect_arrays(inputs, /, *,
runtime, array_options=None)` prepares and runs the graph as one convenience
call and rejects a running event loop. Both methods require batch mode.
The runtime may reuse a compiled graph for the same program and limits.
Execution uses temporary storage scoped to the call.

Use `array.asarray(value, copy=False)` to borrow a compatible Arrow array
or immutable NumPy buffer before passing it to the plan. Export the results
with the existing [array buffer sharing](guide.md#share-array-buffers)
methods. At the last use of a private Float64 intermediate, eligible
arithmetic can write into the same values buffer. Borrowed inputs and
returned arrays retain their owners and contents across runs.

The prepared path supports the eight TA-Lib batch indicators above. Their
inputs retain the rank-one, finite, non-null Float64 contract. Warmup nulls
can be returned or passed to graph arithmetic, comparisons, and Boolean
operations supported by array expressions. Use an Int32 input or another
Int32 port for signed integer comparisons. Python numeric literals in array
arithmetic are Float64.

Use `array_options` on `prepare_arrays` or `collect_arrays` to bound result
sizes and participating storage. The element limit applies to each operation
and to all published results together. The byte limit applies to graph-owned
values, validity buffers, shape descriptors, and kernel scratch that can be
live at the same time. Input owners continue to hold their borrowed buffers.

Prepared programs use their own batch graph format. Table values, static
parameters, NumPy and JAX declarations, reductions, matrix operations and
stateful sequence operations are outside this graph. Use
[`collect_array`](#native-arrayexpr-declarations-and-collection) for eligible
single-result reductions or matrix operations, including those with table
sources. Use [array sessions](#native-array-sessions) for supported ordered
sequence operations.

### Native elementwise operations

The native eager elementwise functions accept explicit `NativeArray` operands:

- Floating arithmetic: `neg`, `abs`, `sqrt`, `log`, `exp`, `add`, `subtract`,
  `multiply`, `divide` and `pow`. Square root, natural log and exponentiation
  with `exp` return Float64 for both floating input dtypes.
- Comparisons `equal`, `not_equal`, `less`, `less_equal`, `greater` and
  `greater_equal` use the table ordering for floats, including valid NaNs.
  Positive and negative zero compare equal. Results use packed Boolean storage
  with independent validity.
- Boolean operations: `logical_not`, `logical_and`, `logical_or` and
  `logical_xor`. AND/OR use Kleene rules; XOR propagates nulls.
- Conditional selection `where(condition, if_true, if_false)` uses a Boolean
  condition. A false or null condition selects `if_false`, as in
  `row.where`. The result retains the selected branch's validity.
  `where_` aliases `where`.

Use a rank-0 native array for scalar broadcasting, for example
`cfa.add(values, cfa.from_arrow(pa.array([2.0]), shape=()))`. With only vector
operands, lengths must agree. When an operation has a matrix operand, align
axes from the right. Equal extents match and an extent of one broadcasts to
the other extent, including zero. For example, `(N, K)` accepts `(K,)`,
`(1, K)`, or `(N, 1)`. In `where`, the condition and both branches jointly
determine the output shape. Broadcasting does not allocate expanded copies of
the inputs.
Mixed float32/float64 arithmetic promotes to float64; Boolean operands do not
implicitly convert to floating values. `pow` requires a finite, non-null
scalar exponent with magnitude at most 64. IEEE NaN/Inf arithmetic and
null propagation follow the Rust kernels, without Python operator evaluation.

`matmul(left, right)` requires non-null floating matrices with shapes `(m,k)`
and `(k,n)`, where `n > 0`. Zero rows and zero inner width are supported;
zero inner width produces positive zeros. Mixed floating dtypes promote to
float64; two float32 operands retain float32 multiplication and accumulation.
Each dot uses increasing inner indices, a separate multiply and addition, and
positive-zero initialization. This deterministic baseline does not promise
NumPy/BLAS parity or a particular speedup.

`reshape(array, shape)` owns a new descriptor and shares values/masks; rank must
be at most two and the checked product must preserve `element_count`. It has no
inferred `-1` dimension or order argument. `transpose(array)` swaps matrix axes
into packed row-major order. Scalars/vectors and empty/size-one matrix axes
remain aliases; other transposes copy values and masks. Budgets charge new
buffers and descriptors, while aliases do not charge existing input buffers.

`sum`, `mean`, `min`, `max`, `var`, and `std` also accept `axis=None`
and `keepdims=False`. No axis means all positions. Otherwise choose a
nonnegative axis below rank.
Keepdims retains reduced dimensions at extent one. Scalar full reductions stay
scalar. Each lane applies the same validity, floating order and accumulation
rules as a full reduction. Empty and all-null lanes return null. EWMA and the
rolling sequence functions require rank-one input.

Run [`examples/native_matrices.py`](../../examples/native_matrices.py) for an Arrow-only
matrix product, axis mean and shape-transform example.

Each calculation accepts `execution=cfa.ArrayExecutionOptions(...)` with
`max_elements=10_000_000` and `max_allocation_bytes=256 * 1024 * 1024` defaults.
These frozen per-call limits cover result elements and native output/scratch
buffers, excluding borrowed inputs and conversion snapshots. Native calculations
release the GIL. This eager API does not require provider registration;
graph execution remains a separate registered capability.

Run [`examples/native_arrays.py`](../../examples/native_arrays.py) for an Arrow-only
moving-mean, conditional-selection and reduction example.


### Native sequence provider

The advanced stream identity `native:array_sequence@1` consumes one real native
float32 or float64 ingress and emits one aligned float64 array Batch per input,
including empty chunks. Its descriptor pins the input dtype. EWMA, rolling mean,
rolling standard deviation and RSI take vectors. ATR takes packed row-major
`[n, 3]` high, low, close rows.
Packed ATR has one dtype, no implicit zip or broadcasting, and accepts `[0, 3]`.
Scalars, Boolean values, other shapes, static inputs and second dynamic ingresses
are rejected. Ordered positions advance state in arrival order. Batch metadata sequence numbers
do not reset, reorder or deduplicate the sequence. Table entities and event-time
reordering continue to use table operators.

The strict options object requires `ir_version`, `input_dtype` and `kernel`.
IR1 accepts `{"function":"rolling_mean","window":20}` with optional
`min_periods`, or `{"function":"ewma","span":20}` with optional `min_periods`.
IR2 retains those kernels and adds
`{"function":"rsi","period":14}` and `{"function":"atr","period":14}` with
mandatory positive-u64 period. Missing/NaN resets and finite-domain errors use
the indicator contract above. `execution` holds output/allocation limits and `state`
holds `max_state_bytes`; both are optional and reject unknown keys. These options
use the sequence factory's schema, independently of array_expr IR1/IR2.
Compile it through `PipelineBuilder.external` with an explicitly registered
Runtime and run it through explicit native source/sink bindings. EWMA uses
checkpoint layout 1. Rolling mean uses layout 1 in IR1–IR3. RSI and ATR use
layout 2.
Layout-1 rolling-mean state stores the compensated sum, correction and finite
sample count and accepts only its compensated numeric marker; checkpoints
carrying earlier mean markers are rejected rather than migrated. IR3 additionally
accepts `{"function":"macd_components"}` with the five optional MACD parameters
and their 12/26/9/1/1 defaults. Input is one float32/float64 vector; its single
float64 output has shape `[n, 3]` in line/signal/histogram order. The element
limit counts all `3*n` positions. MACD uses layout 3 and retains its full 56-byte
numerical group even when a downstream consumer selects one component. IR4
accepts `{"function":"rolling_std","window":20}` with optional
`min_periods` and `ddof`. IR4 rolling mean and rolling standard deviation both
use layout 4 with separate kernel markers. Their checkpoints preserve the
window history and numerical repair cadence. Semantic state version 1 is
independent of layout, capability schema 5, project format 3, and managed
manifest version 4.

Independent sequence nodes own independent state. Each sequence runs in a
single ordered partition.

### Native ArrayExpr declarations and collection

`array_input(name, /, *, dtype, shape, backend="native")` declares a dynamic
native array. Shapes have zero, one or two dimensions. `None` denotes an unknown
extent. For a static native array, pass the name positionally and supply
concrete dimensions with
`parameter(name, kind="array", backend="native", dtype=..., shape=...)`.
Neither declaration captures values. `Program.with_input` accepts an ArrayExpr
only when it is an `array_input` declaration.

Native ArrayExpr supports arithmetic, comparisons and Boolean operators, plus
`reshape(shape)`, `transpose()`, and `sum/mean/min/max/var/std(axis=None,
keepdims=False, skip_nulls=True)`. `var` and `std` also take `ddof=1`.
Rank-one floating expressions support `rolling_mean`, `ewma`, and
`rolling_std` with the eager functions' kernel parameters. Rust infers dtype
and shape from descriptors. Analysis never allocates sample arrays or imports
NumPy/JAX. Python integer scalar operands must
have magnitude at most `2**53` before encoding; finite Python float literals
retain the full float64 range. Boolean literals remain Boolean.

```python
import pyarrow as pa
import calc_flow as cf
import calc_flow.array as cfa

runtime = cf.Runtime()
cfa.register_native(runtime)
values = cf.array_input("values", dtype="float32", shape=(None, 2))
data = cfa.from_arrow(pa.array([1.0, 3.0, 2.0, 4.0], type=pa.float32()), shape=(2, 2))
result = values.mean(axis=1).collect_array({"values": data}, runtime=runtime)
assert result.dtype == "float64"
assert result.shape == (2,)
assert result.to_arrow().to_pylist() == [2.0, 3.0]
```

`collect_array` returns one NativeArray and requires an explicitly registered
Runtime. Its mapping uses logical declaration names: table inputs accept the
usual Arrow tables/batches; native array inputs and static parameters accept a
NativeArray or a Batch containing an actual native payload. Input mappings are
copied and payloads remain read-only. Every call compiles a fresh plan from a
cached declaration template; payloads are never cached. `array_options` limits
each lowered native IR execution, rather than total memory for an arbitrary
graph, and its normalized limits participate in the template cache key.
The blocking method rejects a running event loop. Use a
[native array session](#native-array-sessions) for ordered pushes or the
[native sequence provider](#native-sequence-provider) for explicit streaming
graphs. `compute`, TableExpr collection and Program collection return tables.

`linalg.from_columns(table, columns=..., backend="native")` establishes a
semantic row origin. Use the same TableExpr node in `from_columns` and
`attach_columns`; reuse a filtered or projected table for both operations.
`linalg.matmul` accepts arbitrary static parameter names. Row-preserving
arithmetic and rank-two `axis=1` reductions can precede
`table.attach_columns`. Keep `keepdims=True` to broadcast the reduction back
over the original columns while preserving row correspondence. A native
vector attaches as one column. A bridge segment
admits at most one matmul with a direct static RHS. A direct attachment of a
two-matmul chain is unsupported. To use successive table matmuls, explicitly
attach the first result, call `from_columns` on that new TableExpr, multiply and
attach again, then project the desired final columns. The runtime does not
create hidden intermediate columns. Independent array collection may split
multiple matmuls into separate batch segments. SQL may precede or follow the
bridge, and attachment may be followed directly by projection or filtering.
Independent table outputs may share one static declaration; bindings reuse the
same captured Batch across physical ports and the runtime owns static placement.

A table-rooted ArrayExpr can also use `collect_array`. The existing table/SQL
segments feed a native array output, followed by standalone batch segments for
full or axis-zero reductions, transpose and other operations that lose row
correspondence. Rank-two transpose, full/axis-zero reduction and an unproved
reshape erase the row origin permanently; matching row counts or restoring the
old shape cannot make them attachable. An independent `array_input` has no table
origin. NativeArray values in TableExpr/Program stream input mappings bind
static array parameters; they do not enable dynamic array stream inputs.
NumPy/JAX declarations retain their existing admission contracts.

### Native array sessions

`ArrayExpr.session(*, runtime, options=None, array_options=None, config=None,
checkpoints=None, restore=...)` opens a synchronous `calc_flow.ArrayStreamSession`.
Declare one `rolling_mean`, `ewma`, or `rolling_std` directly on a native
`array_input` with dtype `"float32"` or `"float64"` and shape `(None,)`.
Register the native providers on the supplied `Runtime`. The same declaration
can collect the historical series with `collect_array`.

- `push(values)` accepts the declared floating vector as a `NativeArray` or
  native array `Batch`. Each push returns an aligned float64 `NativeArray`,
  including for an empty chunk. State advances in arrival order.
- `finish()` ends the session and returns an empty float64 vector. `close()`
  releases state without flushing and can be called repeatedly. Use
  `with expression.session(...) as session` to close it on context exit.
- `checkpoint()` writes managed state synchronously and returns its epoch.
  Supply `RunOptions(checkpoint_directory=path)` or a
  `ManagedCheckpointRuntime` through `checkpoints`. With the same
  declaration, limits and storage, pass `restore=True` to resume from the highest
  complete session epoch. The caller supplies the subsequent chunks.

Without managed storage the state lives in memory. `config` or `options.stream`
selects the runtime configuration. `array_options` controls output elements
and allocation limits. Construction, restoration and checkpointing reject a
running event loop. Push and finish execute on the caller's thread, including
inside a running event loop. See the
[array session example](guide.md#run-one-array-calculation-over-history-and-live-samples).

## NumPy and JAX

```python
import numpy as np

from calc_flow import Batch, PipelineBuilder, Runtime, register_numpy

runtime = Runtime()
register_numpy(runtime)
plan = (
    PipelineBuilder("numpy-array")
    .external(
        "center",
        "numpy",
        "expression",
        "1",
        {"expression": "x - mean(x)"},
    )
    .compile_batch(runtime)
)
batch = Batch.from_array(np.array([1.0, 2.0, 4.0, 6.0]), backend="numpy")
centered = plan.execute({"input": batch}).outputs["output"].array
```

Owned arrays are read-only. The bounded expression evaluator allows arithmetic,
reductions, transpose, and reshape; it rejects Python execution features and
backend changes. Operation results, including broadcast binary operations, are
capped at 10,000,000 elements so a single expression cannot allocate an
unbounded output. The input batch itself is exempt, so reductions over larger
inputs remain valid. `register_jax` provides the same explicit provider
boundary.
The full version is [`examples/06_numpy_array.py`](../../examples/06_numpy_array.py).

Both helpers also make `expression@1` available to stream compilation, but
only for a conservative row-axis-independent subset. The parsed expression
must reference `x` and may contain no function call or matrix multiplication;
for example, `x * 2 + 1` is eligible, while `sum(x)`, `transpose(x)`,
`reshape(x, ...)`, `x @ x`, and a constant-only expression fail compilation.
The broader bounded expression language remains available to batch plans.

For this stateless stream path, the provider callback receives
`(batch, provider_options)` exactly once for each accepted data micro-batch.
It runs on a blocking worker and receives no public cancellation token or
`ProviderContext`. A callback exception surfaces as a provider error and emits
nothing. Cancellation is checked before dispatch and again after a successful
callback, before output validation and emission. The running
`spawn_blocking` callback itself cannot be preempted, so cancellation waits for
it to return; once the post-callback check observes cancellation, the result is
discarded and no output is emitted.

### Table-array matrix multiplication

`pyarrow.Table` is the table input for table-array matrix multiplication. The
immutable builder method is:

```python
def table_matmul(
    self,
    node_id: str,
    *,
    backend: Literal["numpy", "jax"],
    columns: Sequence[str],
) -> PipelineBuilder: ...
```

It selects `columns` in the supplied order, accepts a rank-two `weights` array
with shape `(len(columns), output_width)`, and returns a same-backend array
batch named `output`. The direct `table_matmul@1` operator remains batch-only.
Streaming static-weight multiplication uses the separately registered
`symbolic_matrix@1` provider through the explicit symbolic compilation shape
described below; `table_matmul@1` itself does not acquire a stream lifecycle.

```python
import numpy as np
import pyarrow as pa

from calc_flow import Batch, PipelineBuilder, Runtime, register_numpy

runtime = Runtime()
register_numpy(runtime)
plan = (
    PipelineBuilder("table-matrix")
    .table_matmul("multiply", backend="numpy", columns=("quantity", "unit_price"))
    .compile_batch(runtime)
)
result = (
    plan.execute(
        {
            "table": Batch.from_pyarrow(
                pa.table({"quantity": [3.0, 1.0], "unit_price": [10.0, 12.0]})
            ),
            "weights": Batch.from_array(
                np.array([[2.0, 0.0], [0.0, 1.0]]), backend="numpy"
            ),
        }
    )
    .outputs["output"]
    .array
)

assert result.tolist() == [[6.0, 10.0], [2.0, 12.0]]
```

After input `Batch` construction, the operator makes no redundant execution
copies. NumPy allocates one dense table matrix and one result. JAX permits one
host staging buffer, one device table buffer, and one device result; it does
not promise a host-free transfer path. The construction of caller input
`Batch` values is outside these execution ceilings. JAX performs no result-to-host round trip during operator execution. The runnable NumPy and
optional JAX paths are in
[`examples/07_array_and_dataframe.py`](../../examples/07_array_and_dataframe.py).
