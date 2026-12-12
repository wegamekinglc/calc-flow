# Array engine Rust API

[Engine index](README.md) · [Operator reference](operators.md)

See [native array storage](#native-array-storage) for buffer ownership and
[TA-Lib batch indicators](#ta-lib-batch-indicators) for reusable individual
indicators. Use a [prepared native array graph](#prepared-native-array-graphs)
to execute a chain of finite operations or return several ports together.
For streaming work, see [owned native sequence state](#owned-native-sequence-state)
and [checkpointed sequences](#checkpointed-native-array-sequences).

## Native array storage

`calc_flow::array` stores Float32, Float64, Int32 and packed Boolean values.
`FloatView` borrows contiguous floating-point values and an optional Arrow
`NullBuffer` for synchronous work. `NativeArray` owns Arrow buffers and supports
scalar shape `[]`, vector shape `[length]`, or packed row-major matrix shape
`[rows, columns]`; a scalar has exactly one value. `len()` counts logical rows;
`element_count()` and `ArrayView::len()` count flat positions. `[3,0]` has three
rows and no positions. Arrow export is flat and retains shape separately.
`float_view()` rejects matrices; explicitly reshape a matrix to a vector before
sequence/rolling work.

```rust
use std::sync::Arc;
use calc_flow::{Batch, BatchMetadata, Result, array::NativeArray};

fn native_input() -> Result<Batch> {
    let array = NativeArray::from_f64(vec![1.0, 2.0], vec![2], None)?;
    Batch::external(Arc::new(array), BatchMetadata::default())
}
```

`from_f32`, `from_f64` and `from_i32` take ownership of their vectors.
`from_boolean` takes ownership of a `BooleanBuffer`. `from_arrow` shares
Arrow storage for all four types, preserving sliced values and validity.
`as_arrow` exports a read-only Arrow reference. Clones share Arrow buffers,
and debug output contains descriptors without element values. These objects need no Python process.
`view` borrows any supported dtype and preserves the scalar, vector or
matrix shape. `float_view` accepts floating scalars and vectors. It returns
an `input.shape` error for matrices and an `input.dtype` error for Int32 or
Boolean scalars and vectors.

`estimated_bytes` charges visible typed slots, the bitmap byte span and shape
entries. `retained_buffer_bytes` reports exposed backing-buffer capacities plus
shape entries, which can be larger for slices. Neither value measures process
RSS. The native payload uses the existing `BatchKind::Array` and reports its
logical row count through the batch. Static parameter snapshots retain their
separate freezing and digest contract.

## Native array reductions

`array::sum`, `mean`, `min`, and `max` synchronously reduce a `FloatView`
without modifying its values or validity. Default options return an owned scalar
`NativeArray` with shape `[]`; sum and mean produce float64, while min and max
preserve the input dtype.

```rust
use calc_flow::{Result, array::{self, ArrayExecutionOptions, FloatView, ReductionOptions}};

fn total() -> Result<array::NativeArray> {
    array::sum(
        FloatView::from_f64(&[1e308, 1.0, -1e308]),
        ReductionOptions::default(),
        &ArrayExecutionOptions::default(),
    )
}
```

Sum and mean accumulate finite values exactly and apply one final float64
round-to-nearest ties-to-even conversion. Mean divides the exact total before
conversion, preserving a finite average such as `mean([1e308, 1e308])`.
This numerical contract is separate from existing table rolling contracts.

`ReductionOptions::default()` skips nulls. Call `with_skip_nulls(false)` to
propagate any null within a lane. The versioned provider documents retain
their original default for an omitted `skip_nulls` field. Empty input and
input without accepted values yield null. Sum and mean return canonical NaN
for valid NaNs or mixed-sign infinities and preserve a single infinity sign.
Min and max use the table's total ordering and retain the selected value's
bits, including NaN signs and payloads. When both zero signs occur, min
returns negative zero and max returns positive zero.

Use `array::reduce(input.view(), Reduction::Variance { ddof }, options,
&execution)` or `Reduction::Stddev { ddof }` for floating-point variance and
standard deviation. Both return Float64 and accept `ddof` of 0 or 1. Each
lane must have more than `ddof` accepted samples or the result is null.
Valid NaN and infinity produce a valid NaN when the count is sufficient.
The finite calculation uses the mean from an exact sum and scaled,
compensated centered moments. These variants also work with the axis and
keepdims options.

`ArrayExecutionOptions` defaults to 10,000,000 output elements and 256 MiB of
combined output-buffer and kernel-scratch accounting. The limits can be
changed with `with_max_elements` and `with_max_allocation_bytes`; zero is
allowed to forbid a nonempty result or allocated output. A scalar reduction
requires one output element regardless of input length. Borrowed inputs,
allocator/object overhead, and process RSS are outside this execution charge.
Limits are checked before output allocation or scanning input values. Exact
sum/mean also reserve their bounded accumulator/finalization scratch.

## Native exponential averages

`array::ewma` computes a Float64 result from a borrowed float32 or float64
view. `EwmaOptions::new(span)` requires a positive span and defaults to
`min_periods=1`; `with_min_periods` accepts any positive warm-up count, including
one larger than the span. The smoothing factor is `2 / (span + 1)`.

The first valid sample seeds the state. Null and NaN inputs leave it unchanged;
once warm-up completes, those rows carry the last value. Infinity remains a
valid sample, so subsequent IEEE arithmetic may produce a valid NaN result.
Finite-input overflow follows the same recurrence as the table operator.
Output rows align with input positions, including leading nulls before warm-up.
This is the existing table EWMA contract, shared through one numeric transition.

```rust
use calc_flow::{Result, array::{ArrayExecutionOptions, EwmaOptions, FloatView, ewma}};

fn smooth(values: &[f64]) -> Result<calc_flow::array::NativeArray> {
    ewma(
        FloatView::from_f64(values),
        EwmaOptions::new(20)?.with_min_periods(3)?,
        &ArrayExecutionOptions::default(),
    )
}
```

Execution limits include the Float64 output, compact validity bitmap, shape,
and fixed recurrence state. Inputs stay read-only. This finite call starts a
fresh recurrence; managed streaming state continues to belong to its operator.

## Native rolling mean

`array::rolling_mean` computes one ordered sequence directly, without a graph,
DataFusion session or Python process. `RollingMeanOptions::new(window)` selects
one minimum valid sample. Use `with_min_periods` for a count between one and the
window.

```rust
use calc_flow::{Result, array::{ArrayExecutionOptions, FloatView, RollingMeanOptions, rolling_mean}};

fn rolling_prices(values: &[f64]) -> Result<calc_flow::array::NativeArray> {
    rolling_mean(
        FloatView::from_f64(values),
        RollingMeanOptions::new(20)?.with_min_periods(5)?,
        &ArrayExecutionOptions::default(),
    )
}
```

The Float64 output has one position per input, including for Float32 input.
Nulls and NaNs consume window positions but do not count as valid samples;
infinities remain valid. A missing current input still reads the surviving
window, and insufficient valid samples produce null. Array and table rolling
means share a compensated sliding sum over finite valid samples, divided only
at readout. A finite window whose sum overflows reads the corresponding
infinity for sum and mean; opposite extremes `{-1e308, +1e308}` read zero.
This contract does not adopt ordinary array mean's exact summation or the SQL
AVG rewrite's sticky NaN-value policy. Array and table execution share validity
classification, scheduled and family-local overflow rebuilds, and readout
arithmetic; the table retains its shared-history owner.

Execution limits cover output buffers, validity, shape, and bounded numeric
scratch/history. History has fixed storage for at most
`min(input_length, window + 1)` positions, evaluated without integer overflow;
`u64::MAX` windows remain usable with small inputs. Inputs are read-only, and
oversized results or scratch are rejected before allocating their buffers.

## Native rolling standard deviation

`array::rolling_std(input.view(), RollingStdOptions::new(window, min_periods,
ddof)?, &execution)` accepts a rank-one Float32 or Float64 array and returns
one Float64 value or null per position. The window counts positions including
nulls and valid NaNs. These samples do not count toward `min_periods` or the
divisor. Infinity counts as a sample and produces a valid NaN after warm-up.
The valid sample count must be at least `min_periods` and greater than `ddof`.

The rolling function uses shifted compensated moments with bounded window
history. `RollingStdState` uses the same transitions across pushes. For varying
finite samples, the readout rescales retained samples when squared offsets
are too small or too large for the sliding accumulator.

## Owned native sequence state

`RollingMeanState`, `EwmaState` and `RollingStdState` preserve an ordered
sequence across synchronous `process` calls. Construct them with the kernel
options and `ArrayStateOptions`, then pass rank-one `ArrayView` chunks and per-call
`ArrayExecutionOptions`. Float32 and Float64 chunks may alternate; both use the
same Float64 recurrence. Scalars, matrices and Boolean vectors are rejected,
including empty inputs with those descriptors.

```rust
use calc_flow::{Result, array::{ArrayExecutionOptions, ArrayStateOptions,
    ArrayView, FloatView, RollingMeanOptions, RollingMeanState}};

fn across_chunks() -> Result<calc_flow::array::NativeArray> {
    let mut state = RollingMeanState::new(
        RollingMeanOptions::new(2)?, ArrayStateOptions::default(),
    )?;
    let execution = ArrayExecutionOptions::default();
    state.process(ArrayView::from_float(FloatView::from_f64(&[1.0, 3.0])), &execution)?;
    state.process(ArrayView::from_float(FloatView::from_f32(&[5.0])), &execution)
}
```

Each result owns a Float64 vector with one output position per input position.
The eager functions' numerical contracts apply, including missing
positions, warm-up, infinities, operation order and compensated rebuilds.
Rolling-mean rebuild cadence counts all sequence positions across chunks. An
empty vector does not advance or rebuild state. Input buffers remain read-only;
output buffers outlive the input borrow, reset and state drop.

The default retained-state limit is 256 MiB. `state_bytes()` charges 64 bytes
plus 16 per allocated mean history slot, including spare capacity, or 24 bytes
for EWMA. Rolling standard deviation charges its state plus allocated history
capacity. Above 512 slots both kernels additionally charge four machine
words per 256-slot page, including the last partial page. The 64-bit charge
for a 513-slot mean is 8,368 bytes. Small pushes share unchanged pages while
admission reserves the full logical candidate. Checkpoint bytes retain the
same logical sample order. Allow for the page charge when restoring with
a tight state limit. Construction allocates no window-sized history, even for
`u64::MAX`. `reset()` releases history, resets counters and retains options and
limits.
These logical charges exclude allocator and object overhead and do not measure
RSS. Debug reports descriptors and charges without sample values.

For these state handles, `max_allocation_bytes` limits the total participating
old state, isolated candidate, owned output/mask/shape and numerical scratch.
Candidate capacity is also subject to `max_state_bytes`; `max_elements` counts
output positions. Empty calls still check output descriptors and limits.
Validation, allocation, count or numerical errors leave history, capacity and
recurrence bits intact so a rejected chunk can be retried. Retained and peak
violations use `state.max_state_bytes` and `state.peak_bytes`; output errors
retain their `outputs.output.*` fields. Existing eager functions keep their
output-and-scratch budget semantics and independent ephemeral states.

These types have no public cloning, serialization or checkpoint API. See the
standalone [owned-state example](../../crates/calc-flow/examples/native_array_state.rs).

## Checkpointed native array sequences

`NativeArraySequenceFactory` creates stream-only `native:array_sequence@1`
operators. Its closed data-only options lock `input_dtype` to `float32` or
`float64`. IR1 selects `rolling_mean` or `ewma` on rank-one inputs. IR2 also
accepts `{"function":"rsi","period":...}` on rank-one prices and
`{"function":"atr","period":...}` on packed row-major `[n,3]` inputs with
high, low and close in that order. ATR reads those rows directly without three
intermediate vectors. `[0,3]` is valid. IR3 adds packed MACD output.
IR4 adds rank-one `rolling_std` with `window` and optional `min_periods`
and `ddof`, which default to 1. Kernels return float64 arrays aligned to
the input rows.

Declare exactly one required Array port `input` and one required Array port
`output`, without Arrow schemas. Scalars, Boolean arrays, foreign payloads,
changed dtypes and per-kernel unsupported shapes are rejected even when empty.
ATR has no second ingress, implicit zip, flattening or matrix reinterpretation.

Each operator processes one sequence in accepted arrival order. Batch metadata
is preserved but does not reorder samples. It does not infer entities, event
time or multiple-input alignment. Its ingress must be dynamic; every static
input declaration is rejected regardless of the declared backend. A dynamic
source may emit equal or repeated immutable batches normally.

Accepted output commits an isolated numerical candidate. A rejected emission,
cancelled computation, count overflow or budget error leaves the committed
recurrence unchanged. Workers own pending candidates through cancellation and
abandoned waiters; a later operation must settle that work before reuse. Reset
cannot release credit still held by a running candidate.

The owned-state charges for EWMA, rolling mean, rolling standard deviation,
and RSI/ATR also apply here.
Output-element limits count ATR rows, rather than its three input operands.
The allocation limit includes
old state, candidate, output, numerical scratch and retained encoded captures.
Distinct immutable capture allocations are charged once until their final
owner drops. EWMA uses layout 1. Rolling mean uses layout 1 in IR1–IR3,
storing the compensated sum, correction and finite sample count under its
compensated numeric marker. IR4 rolling mean and rolling standard deviation
use layout 4 with separate kernel markers. This layout preserves the retained
history, compensated moments and repair cadence for continuation. RSI/ATR use
layout 2 with fixed 116/108-byte state segments, raw floating bits, complete
previous/seed/mean/counter state and an identity fingerprint including the shape
rule and normalized parameters. Even empty or missing-reset sequences retain
one state segment. Restoration validates reserved bytes, exact lengths,
parameters, dtype, flags, finite/nonnegative means, inactive positive-zero bits
and count invariants without reconstructing history. Capability schema 5
advertises layouts `[1,2,3,4]` with the vector and indicator shape rules.

Use `ManagedCheckpointRuntime` with stable graph/binding identities and an
exactly replayable source for durable restart. The current public managed
runtime uses local storage. Native recovery requires that certified bounded
reader; unsupported internal/custom reader routes fail closed for native
sequence nodes. Byte lengths and allocation limits are checked before reading
state into owned buffers. Ordinary and terminal-complete recovery perform the
same controlled SHA, codec and identity validation before any source or sink
opens. Invalid latest state fails closed; there is no numerical-state fallback.
Legacy external providers keep their existing recovery contract.

The executable [native sequence example](../../crates/calc-flow/examples/native_sequence_stream.rs)
processes chunks through a managed EWMA operator, then starts a fresh job from
its terminal checkpoint without reopening the source. Python callers can
also use [`ArrayExpr.session`](python-api.md#native-array-sessions) for direct
pushes and session checkpoints.

## Native elementwise arrays

`ArrayView` is a read-only, copyable operand descriptor. `from_float`,
`from_i32` and `from_boolean` borrow typed vectors with optional validity.
`scalar_f32`, `scalar_f64`, `scalar_i32` and `scalar_boolean` create
nullable inline scalars without allocating.
`NativeArray::view()` borrows existing storage without copying. Boolean values
and validity can have independent bit offsets; both visible spans and retained
buffer capacities participate in native payload accounting.

Every operation takes borrowed `ArrayView` operands and
`&ArrayExecutionOptions`, returning `Result<NativeArray>` with fresh owned
storage. All-scalar inputs produce shape `[]`. Scalar operands broadcast
and vector-only operands must have equal lengths. If any operand is rank two,
align axes from the right and treat a missing leading axis as one. Extents
must match or one extent must be one, in which case it broadcasts to the
other extent. This includes broadcasting from one to zero. Matrix operations
can combine shapes `[N,K]` and `[K]`, `[1,K]`, or `[N,1]` without allocating
expanded input copies.

| Functions                                                 | Accepted operands and results                                  |
|-----------------------------------------------------------|----------------------------------------------------------------|
| `neg`, `abs`                                              | Floating input, same output dtype                              |
| `sqrt`, `log`, `exp`                                      | Floating input, Float64 output                                 |
| `add`, `subtract`, `multiply`, `divide`, `pow`            | Floating operands; float32 together, otherwise float64         |
| `equal`, `not_equal`                                      | Floating, Int32 or Boolean pairs produce packed Boolean values |
| `less`, `less_equal`, `greater`, `greater_equal`          | Floating or Int32 pairs produce packed Boolean values          |
| `logical_not`, `logical_and`, `logical_or`, `logical_xor` | Boolean operands; packed Boolean output                        |
| `where_(condition, if_true, if_false, execution)`         | Boolean mask with floating, matching Int32 or Boolean branches |

`pow` requires a non-null finite scalar exponent whose absolute value is at
most 64; a one-element exponent vector is rejected. Boolean values never
implicitly convert to numbers. `where_` checks all three shapes and both branch
dtypes. A false or null condition selects the false branch and preserves its
validity, as in table `CASE WHEN`.

Arithmetic and comparisons propagate nulls without reading null payload slots.
Floating comparisons match the table's ordering, including distinct NaN signs
and payloads and equal positive and negative zeros. Division by zero and
floating domain errors produce valid IEEE infinities or NaNs. Transcendental
functions have no cross-platform bitwise guarantee. Boolean logic uses Kleene
semantics. False AND null is false, true OR null is true, XOR propagates either
null, and NOT null is null. Null output slots contain zero or false.

Output elements and the peak values/validity/shape allocation are checked before
output allocation. Packed Boolean outputs use exactly `ceil(length / 8)` value
bytes. Comparison and Boolean kernels charge a candidate validity bitmap when
an operand contains nulls. Selection charges it when either value branch
contains nulls. The bitmap may be discarded for all-valid results.
Limits exclude borrowed inputs, fixed scalar locals,
allocator/object overhead, and process RSS. Errors are `InvalidArgument` with
operand dtype/shape paths, `right.value` for an invalid scalar exponent, or
`outputs.output.elements`/`outputs.output.bytes` for exceeded limits. Messages
do not include element payloads.

Native expression providers apply the same broadcast rules.

## Packed matrices and axes

`matmul(left.view(), right.view(), &execution)` requires floating rank-2 shapes
`[m,k] @ [k,n]` with `n > 0` and no actual null values. All-valid validity buffers
remain legal. Zero rows and zero inner width are supported; zero inner width
produces positive zeros. Mixed float32/float64 promotes to float64, while two
float32 inputs retain float32 accumulation. Each dot visits increasing inner
indices with a separate multiply and addition, beginning at positive zero.
There is no BLAS/FMA/reassociation or NumPy parity claim.

`reshape(&input, shape, &execution)` owns a new rank-0/1/2 descriptor while sharing
read-only Arrow storage. It requires an unchanged checked element count and no
inferred dimensions. Its budget charges descriptor bytes and final elements.
`ArrayView::reshape(shape)` changes only the borrowed stack descriptor.
`transpose(&input, &execution)` swaps two matrix axes; scalars/vectors and
empty/size-one axes alias storage. Other matrices copy packed values and validity,
including sliced Boolean buffers and raw floating bits.

`reduce(view, reduction, options, &execution)` accepts
`ReductionOptions::with_axis(None)` or `with_axis(Some(axis))`, plus
`with_keepdims(bool)`.
Axis must be less than rank. Each lane uses its
[reduction contract](#native-array-reductions). Empty and all-null accepted lanes are null.
`[0,3]` reduced on axis 0 gives three nulls, and `[2,0]` on axis 1 gives two.
Keepdims retains reduced dimensions at extent one; scalar full reductions remain
scalar. The original FloatView functions remain available and interpret their
input as a vector. Their default results and budget contracts are unchanged.

Execution limits count flat output elements, new descriptors/buffers and peak
scratch. Controlled paths check cancellation before allocation, at least every
4096 positions (including dot-product inner loops), and before returning.
The executable [native matrix example](../../crates/calc-flow/examples/native_matrices.rs)
combines matrix multiplication, axis means and owned shape transforms.

## Native RSI and ATR

`rsi(view, RsiOptions::new(period)?, &execution)` and
`atr(high, low, close, AtrOptions::new(period)?, &execution)` require rank-one
float32/float64 inputs and a positive `u64` period. ATR operands have equal
lengths and may use mixed floating types. Each result is aligned float64 with an
explicit validity bitmap. Null slots contain positive zero; input buffers remain
read-only. The first complete row establishes the previous price/close, then
`period` differences/true ranges seed the first valid result.

Null and valid NaN reset the complete segment. Valid infinity is an error. ATR
checks every valid operand for infinity before missingness, and validates
`high >= low` plus finite `high - low` even when close is missing. Nonfinite
price differences, signed gaps or recurrence arithmetic are errors. Flat RSI is
50; all-gain and all-loss RSI are 100 and positive zero, respectively.

The seed uses `mean + (sample - mean) / count` in that operation order. Later
updates use the same operations with denominator `period`; period one replaces
the mean directly. No reassociation or fused multiply-add is used. Finite
underflow is allowed and can affect the ratio materially: RSI with period two
on `[0, 2^-1074, 0]` returns `[null, null, 100]`, rather than the exact-real
ratio's 50. `u64::MAX` is accepted without period-sized storage, but cannot
complete warm-up before the checked total-position counter is exhausted.

`RsiState` and `AtrState` accept the same options plus `ArrayStateOptions`.
Their fixed numerical charges are 48 and 40 bytes, including empty/reset
states. Chunk errors and cancellation preserve committed values and counters;
`reset` retains options/limits and clears recurrence and counters. These owners
have no public cloning or snapshot format. Calls charge committed state,
isolated candidate, output buffers/shape and any retained captures against the
execution limit; candidates must also fit the state limit. Eager calls charge
one fresh candidate plus output and have no independent state cap.
The standalone [indicator example](../../crates/calc-flow/examples/native_indicators.rs)
shows chunked RSI and aligned ATR output.

## Native MACD components

`macd_components(view, options, &execution)` computes one aligned float64 line,
signal and histogram from a rank-one float32/float64 input. `MacdOptions::default()`
uses spans 12/26/9 and both warm-up minima one. `MacdOptions::new(fast, slow, signal)`
requires positive `u64` spans and fast<slow; consuming `with_min_periods` and
`with_signal_min_periods` setters accept independent positive minima, including
values greater than their spans. Direct states may change float dtype between
calls. Scalars, matrices and Boolean inputs are rejected without reading values.

The computation literally composes the existing unadjusted EWMA transition:
fast minus slow is line; EWMA(line) is signal; line minus signal is histogram.
Null/NaN prices skip fast/slow updates and carry a ready line. That carried line
still updates signal, so its valid-sample count can exceed the price count.
A valid NaN line is missing only for the signal update; signal can carry an
already valid result. Infinity updates signal. Arithmetic-generated NaN remains
valid for line/signal/histogram. Finite overflow keeps the old EWMA/subtraction
IEEE behavior. This is Calc Flow's first-valid seed, rather than a TA-Lib lookback
or an adjusted/alternative profile.

`MacdOutputs::{line,signal,histogram}` borrow immutable NativeArray owners;
`into_arrays()` moves all three without copying their buffers. Outputs outlive
inputs/state and retain explicit validity, including empty arrays. Null slots
contain positive zero and valid floating bits follow the individual operation.

`MacdState::new(options, state_limits)` owns all three recurrences with a fixed
56-byte numerical charge, including empty/reset states. Every call prepares one
isolated candidate and all three outputs before committing; errors/cancellation
preserve committed counters and values. `reset` retains options/limits and clears
the complete recurrence. There is no public cloning, serialization or async CPU
alias. No history proportional to a span or minimum is retained.

The output element limit counts `3*n`, and allocation limits include three
independent value buffers, three bitmaps and three rank-one shape descriptors.
Eager calls charge one fresh candidate plus outputs; owned calls charge committed
state, candidate (zero for empty input), all output/scratch and retained captures.
Limits are checked before allocation and rechecked against actual capacities.
All inputs stay read-only. The three outputs always advance one shared state,
even when only line or histogram is consumed.

The ordered `native:array_sequence@1` provider accepts `ir_version: 3` and
`kernel: {"function":"macd_components"}` with the same five optional parameters.
Its floating input is `[n]`; its single output is row-major `[n,3]` with line,
signal and histogram in that order. It writes one packed value buffer, one
validity bitmap and one rank-two shape directly. Its element budget is `3*n`,
and its peak includes committed state, candidate, packed output and captures.
Empty inputs emit `[0,3]` without advancing counts. A declared input dtype stays
fixed across this provider's stream.

The fixed 156-byte layout 3 checkpoint preserves all three recurrence counts
and raw floating bits, including active infinities, NaNs and signed zero.
Ordinary and terminal managed recovery validate parameters, identity and state
invariants before any source opens. IR3 also accepts the IR1/IR2 kernels. EWMA,
RSI and ATR retain their checkpoint encodings; rolling mean follows the
compensated layout-1 contract above.
The standalone [MACD example](../../crates/calc-flow/examples/native_macd.rs)
shows carried-line updates and immutable component ownership.

## TA-Lib batch indicators

The types in `calc_flow::array::ta` fix the indicator parameters and an
`ArrayExecutionOptions` value at construction. Each call to `run` starts
an independent finite calculation over borrowed `&NativeArray` arguments.
Inputs must be rank-one Float64 arrays with finite values and no nulls.
Indicators taking several arrays require equal lengths. Constructors take
execution options as their final argument. `Bop` and `CdlEngulfing` take only
execution options. `Sma` and `MinMaxIndex` take the period, `Bbands` takes
the period and both deviation multipliers in upper/lower order, `Mavp` takes
minimum and maximum periods, `StochRsi` takes the RSI, fast K and fast D
periods, and `Supertrend` takes the period and multiplier. See the
[`Sma` source example](../../crates/calc-flow/src/array/ta.rs).

| Operator       | Type in `array::ta` | Arguments to `run`     | Results in port order                                              |
|----------------|---------------------|------------------------|--------------------------------------------------------------------|
| `bop`          | `Bop`               | Open, high, low, close | One Float64 array                                                  |
| `sma`          | `Sma`               | Values                 | One Float64 array                                                  |
| `bbands`       | `Bbands`            | Values                 | `real_upper_band`, `real_middle_band`, `real_lower_band` (Float64) |
| `mavp`         | `Mavp`              | Values, periods        | One Float64 array                                                  |
| `stochrsi`     | `StochRsi`          | Values                 | `fast_k`, `fast_d` (Float64)                                       |
| `minmaxindex`  | `MinMaxIndex`       | Values                 | `min_idx`, `max_idx` (Int32)                                       |
| `cdlengulfing` | `CdlEngulfing`      | Open, high, low, close | One Int32 array                                                    |
| `supertrend`   | `Supertrend`        | High, low, close       | `supertrend` (Float64), `trend` (Int32)                            |

Each result has the input length. Warm-up positions are null, and empty input
returns empty output. Multi-output indicators share one warm-up bitmap across
their outputs when present. The returned arrays own their buffers and can
outlive the inputs. The allocation limit counts output values, shape
descriptors, validity and kernel scratch. Several kernels also bound internal
rescans separately. For per-operator controls and resource formulas, see the
[Python indicator reference](python-api.md#ta-lib-batch-indicators).

## Prepared native array graphs

`array::prepared::PreparedPlan::from_json(graph, execution)` validates and
compiles one finite native array graph. The JSON document contains the ordered
lists `inputs`, `nodes` and `outputs`. Each input declares a unique nonempty
`name`, a `dtype` of `bool`, `float32`, `float64` or `int32`, and a
`shape` of rank zero to two. Use `null` for an extent supplied at execution.

Each node declares a lowercase `op`, an `inputs` list of references and any
parameters required by the operator. Each reference has zero-based
`node` and `port` indices. The first node indices address the declared
inputs, which have port 0. An operation can reference inputs and previously
declared operations. The output list can reference an input or an operation
port more than once. Every operation must contribute to a requested output.
The indicator port order appears in the table above.
The graph format supports literals, elementwise operations and the batch
indicators. A `literal` takes `dtype` and `value`. The `sma` and
`minmaxindex` nodes take `time_period`. The `bbands` node takes
`time_period`, `nb_dev_up` and `nb_dev_dn`. The `mavp` node takes
`min_period` and `max_period`. The `stochrsi` node takes `time_period`,
`fast_k_period` and `fast_d_period`. The `supertrend` node takes
`time_period` and `multiplier`. See the [operator reference](operators.md)
and [`PreparedPlan` source example](../../crates/calc-flow/src/array/prepared/mod.rs).

The JSON document is limited to 1 MiB, with at most 512 combined input
declarations and operation nodes and 1–512 output references.

`input_names()` returns the input names in the order expected by
`run(&[&NativeArray])`. Each run checks the input count, dtype, rank and
declared extents, evaluates each operation once, and returns a
`Vec<NativeArray>` in output declaration order. `output_count()` includes
repeated output references. A plan can be shared between threads because
each run has independent temporary storage.

The element limit applies to each operation and to all published results
together. The byte limit bounds simultaneously live graph-owned values,
validity, shapes and scratch. The graph releases unused intermediates after
their last use and can reuse private Float64 values buffers for eligible
arithmetic. Borrowed input buffers and returned arrays remain read-only and
can be shared outside the run.

## Native array batch provider

`array::register_native(&ProviderRegistry)` atomically registers
`native:array_expr@1` for batch processing, `native:table_array@1` for batch
and admitted stateless stream processing, and `native:array_sequence@1` for
checkpointed sequence streams. Any of the four lifecycle-key collisions leaves
all existing entries unchanged. The three factories share two worker slots.
`NativeArrayFactory::default()` also implements `BatchOperatorFactory` for
direct Rust integration; every factory validates its exact identity.

The factory's `capability_descriptor()` returns data describing its actual
batch behavior and a canonical `options_json_schema` string. Querying this
descriptor does not register a Runtime. Named, required Array ports come from
the options declarations; their sets must exactly match factory ports and each
invocation's inputs. Payloads must downcast to genuine `NativeArray` owners.
Other providers' payloads are rejected at `inputs.<name>.backend`.

The versioned data-only IR has `ir_version`, `inputs`, `nodes`, `outputs`, and
optional `execution`. Every object rejects unknown fields. Each input declares
`name`, `dtype` (`bool`, `float32`, or `float64`), and `shape`; each output also
declares the referenced `node`. Nodes have a unique `id` and one operation:

```json
{
  "ir_version": 1,
  "inputs": [{"name": "x", "dtype": "float64", "shape": [null]}],
  "nodes": [
    {"id": "x", "op": "input", "name": "x"},
    {"id": "average", "op": "reduce", "function": "mean", "input": "x"},
    {"id": "result", "op": "binary", "function": "subtract", "left": "x", "right": "average"}
  ],
  "outputs": [{"name": "output", "node": "result", "dtype": "float64", "shape": [null]}]
}
```

IR1 keeps rank zero/one and its original closed node fields. `input`, typed
`literal`, `unary`, `binary`, `where`, `reduce`, `rolling_mean`, and `ewma`
nodes reuse the eager kernels. Full reductions accept numeric scalars/vectors;
rolling nodes require numeric vectors, return float64, and
start fresh for each batch with the shared compensated rolling-mean contract.
Node order and port list order need not be topological or
identical. Missing references, cycles and unreachable nodes are rejected.

Shape `[]` is scalar; `[n]` is a vector, and `[null]` has an unknown vector
extent. `[1]` remains a vector. Known and unknown extents infer the known extent;
runtime rechecks actual equality. Output assertions must exactly match abstract
inference, including known versus unknown extents. Concrete descriptors are
re-inferred before numerical work. Literals contain finite numbers or bools.
Integer `serde_json::Number` representations retained as i64/u64 must lie within
±2^53; floating representations retain the full finite f64 range. Null literals
and inline arrays are rejected. Explicit float32 literals round once and must
remain finite. `pow` requires its right
reference to be a numeric literal of magnitude at most 64, checked before f32
conversion.

IR2 (`ir_version=2`) adds packed rank-two descriptors, `matmul` with `left`
and `right`, `reshape` with a concrete `shape`, and `transpose`. It admits at
most one matmul and reuses the same deterministic eager matrix kernel.
Pointwise nodes apply the native trailing-axis rules when any operand is a
matrix. Concrete extents are checked again before execution. A reshape
with an unknown input extent defers its element-count equality check until
execution. Inferred products use checked arithmetic even when combining two
independently valid declarations. Known zero dimensions remain ordinary values.

IR2 `reduce` adds optional `axis` (null, 0 or 1) and `keepdims` (false by
default). It accepts `function="var"` and `"std"` with optional `ddof` of 0
or 1, defaulting to 1. These functions use the eager axis, null and dtype
rules. IR2 also accepts `rolling_std` with `input`, `window` and optional
`min_periods` and `ddof`. The rolling operations and EWMA require vectors.
IR1 retains its closed operation and field set.

`NativeArrayFactory::infer_program(&JsonMap)` accepts descriptor-only IR1/IR2
queries: each requested output contains only `name` and `node`. It returns an
object containing `outputs` with canonical `name`, `node`, `dtype` and `shape`
descriptors. It does not require registration or read rows. Execution limits of
zero are valid for queries, since no numeric output or scratch is allocated.
Executable factory options still require exact dtype/shape assertions. The
capability's strict canonical schema exposes both versioned executable forms.

The factory receives an already parsed `JsonMap`, not original JSON tokens.
Upstream parsing can round integer tokens outside i64/u64 into f64, after which
their original spelling cannot be recovered. For example, a retained `u64::MAX`
integer is rejected, whereas `18446744073709551616` can become an accepted
finite f64, indistinguishable from an explicitly floating value with the same
bits. This boundary makes no raw-token precision guarantee. Frontends that
retain arbitrary-precision integer literals must validate them before JSON
conversion; native input array values are unaffected.

Options are bounded to 64 KiB of compact UTF-8 JSON before a typed copy, with
at most 128 nodes, 24 dependency levels, 32 inputs and 16 outputs. JSON nesting
also obeys the existing 32-level document bound. Identifiers use the existing
portable ASCII syntax with a 64-byte maximum. Duplicate names remain visible
in declaration lists; duplicate object keys discarded by an upstream JSON
parser cannot be reconstructed by this factory.

One execution budget covers all simultaneously retained computed buffers,
shape storage and each active kernel's scratch. Input aliases share existing
payload owners and add no array-buffer charge. Owned reshape and degenerate
transpose aliases charge each new shape descriptor while sharing one data-buffer
charge with their producer; general transpose also reserves an explicitly
present all-valid bitmap. Every computed intermediate
obeys the element ceiling, and all named output elements are summed separately,
including repeated aliases of one input. The full graph is admitted before
work, then each kernel receives the remaining byte allowance and actual
retained capacities are checked. A possible validity bitmap and reduction
accumulator are conservatively reserved during preflight even when actual
values later suppress a bitmap or trigger an early null reduction. Consequently
an ambiguous program can be refused even when a particular eager result fits.
Allocator/object overhead, borrowed inputs and process RSS remain outside the
buffer budget. No partial output map is published on failure.

A directly constructed factory shares two private worker slots across its operators. Computation
runs on Tokio's blocking pool; queued admission uses a 10 ms polling interval to observe cancellation and
deadlines while the runtime can schedule it. Kernels check
before allocation, every 4096 visited positions, inside rolling history refolds,
and before returning. Explicit cancellation waits for worker settlement. Dropping
or aborting a waiter requests local cancellation; an independent supervisor
keeps the blocking handle and the closure retains its permit and owned inputs
until it actually exits. During runtime teardown the guard requests local
cancellation and Tokio's ordinary `Runtime::drop` drains its blocking pool.
`shutdown_timeout` and `shutdown_background` explicitly stop waiting: their return
does not prove that a worker has ended, and closure-owned buffers and permits
remain retained until it does. The factory introduces no checkpoint or
cross-platform bitwise reproducibility promise.

## Native table/array bridge

`NativeTableArrayFactory` reuses IR2 kernels for one exact-schema table input,
zero or one static matrix RHS, and one array or attached-table output. Its
`capability_descriptor()` exposes a strict canonical wrapper schema, batch and
stream modes, stateless checkpoint support and row-axis-independent finality.
The array factory remains batch-only with unproven checkpoint support. Both
factories support declared finite native static inputs.

```json
{
  "ir_version": 2,
  "inputs": [
    {"name": "observations", "kind": "table", "columns": ["a", "b"]},
    {"name": "coefficients", "kind": "array", "binding": "static", "dtype": "float64", "shape": [2, 1]}
  ],
  "nodes": [
    {"id": "x", "op": "input", "name": "observations"},
    {"id": "w", "op": "input", "name": "coefficients"},
    {"id": "y", "op": "matmul", "left": "x", "right": "w"}
  ],
  "outputs": [{"name": "result", "kind": "table", "node": "y", "attach_to": "observations", "names": ["score"]}]
}
```

Selected columns are nonempty, unique and homogeneous bool/float32/float64.
Chunks and slices retain logical row order. Packing is charged and does not
require `combine_chunks`; invalid slots are never read. Table output preserves
original columns, Arrow metadata and Batch metadata, and appends conservatively
nullable inferred fields. Its declared schema, including schema metadata, must
match exactly. Array output instead declares `kind`, `name`, `node`, `dtype`
and `shape`, without `attach_to` or `names`; it retains rows and Batch metadata.

Admission proves the original table row lineage. Elementwise work, static-RHS
matmul, rank-two axis-1 reductions and a rank-one transpose can preserve it.
An axis-1 reduction with `keepdims=true` can broadcast across the columns of
its source matrix. A vector used as the trailing axis of a matrix broadcast
loses its table row origin. Full or axis-0 reductions, rank-two transpose,
rolling operations, EWMA and mismatched origins cannot be attached merely
because lengths match. Batch reshape requires unchanged row
mapping; stream rejects every concrete reshape because it can fix a microbatch
length. A matrix is permitted only as the direct RHS of the single matmul.
Every stream RHS must have an actual compiled static binding; direct Rust
builders receive the same startup check before any source opens.

When upgrading engines, start a new checkpoint lineage for stream graphs
with a `native:table_array@1` node that uses selection, comparison, `min`,
`max`, `sqrt`, `log`, or `exp`. These graphs include an operator semantics
revision in the execution fingerprint so recovery can distinguish older
checkpoints.

Provide declared values with the existing finite input mapping or
`StreamingRunner::with_static_inputs`. Native static names exactly match exposed
graph bindings: bare when the local port is unique, `node.port` when repeated.
Finite `data_sources` omits native static arrays and rejects dummy dynamic
sources for them; legacy Table/NumPy/JAX static declarations retain their source
coverage rules. Native project validation applies the same static declarations
and trusted-consumer checks as compilation and returns its matching fingerprint.
Only genuine native or engine-latched
native owners enter this preparation path. A wrapper delegating `as_any` does
not acquire trusted owner identity. One run/job freezes, canonically encodes and
places each shared owner once across nodes, including array/table consumers.
Separate owners sharing values or backing buffers remain separate. SHA-256 is
still computed per physical alias with unchanged name-sensitive digest-v1;
encoding once does not eliminate per-alias hashing. Public global
`static_input(name)` lookup keeps its existing meaning; private execution uses
exact node-port-to-physical projections.

Each consumer reserves retained source/frozen storage, packed placement and
identifiable native descriptor copies. Preparation adds a fixed 4 KiB encoding
chunk and one SHA state per alias. Every consumer must admit its own retained
reservation plus shared preparation workspace before allocation; numerical
packing/outputs/scratch receive the remaining byte allowance. Actual data and
instantiated descriptor capacities are checked separately, so future descriptor
reservation cannot subsidize a larger observed array allocation.

Managed descriptor admission takes the larger of the pre-installation phase
and active checkpoint phase. It counts native strings in preparation maps,
installed static keys, resident settings copies, checkpoint identity, the live
selected/current manifest and temporary native JSON maps. Preparation maps are
consumed before task contexts are created. Resident settings copies comprise one
root, each logical operator, each dynamic source binding, each named output
sink task and the optional benchmark context. Built-in SQL capture/restore uses
thin controls. A fresh job conservatively reserves a possible selected manifest
slot before recovery is known; loaded selected native capacities are rechecked.
Existing global frames/map overhead, whole-manifest serialization/I/O buffers,
historical retention maintenance and user-created external context clones are
outside this identifiable-storage budget, which is not an RSS cap.

Preparation checks actual run/job cancellation and deadlines in bounded workers.
A dropped startup waiter requests cancellation; owned cleanup waits for actual
work, permits and inputs to settle, including queued admission. All physical
recovery digests and observed native descriptor capacities pass before scope
installation and source open. Failure/cancellation publishes no reusable scope.
The existing NumPy/JAX preparation and checkpoint protocols retain their behavior.
