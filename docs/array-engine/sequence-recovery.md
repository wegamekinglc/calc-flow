# Array sequence recovery

[Engine index](README.md)

## Native array sequence recovery

The Rust `NativeArraySequenceFactory` provides a single ordered Array ingress
with one kernel. EWMA uses layout 1. Rolling mean uses layout 1 in IR1–IR3.
RSI vectors and packed ATR inputs use layout 2. Packed ATR has shape
`[rows, 3]` in high/low/close order. These two indicators return nullable
float64 vectors with complete-period warm-up and missing-segment resets.
IR3 adds MACD with layout-3 recovery. It consumes a native floating vector and
outputs packed `[rows, 3]` in line, signal, histogram order. IR4 rolling mean
and rolling standard deviation use layout 4 to preserve the window history
and the numerical repair cadence.

In a runner the factory uses normal bounded edges, barriers and EOF
checkpoints. Equal dynamic batches remain valid. For direct Python pushes
and explicit session checkpoints, use
[`ArrayExpr.session()`](python-api.md#native-array-sessions). See the
[Rust sequence contract](rust-api.md#checkpointed-native-array-sequences)
and [executable example](../../crates/calc-flow/examples/native_sequence_stream.rs).

Managed local recovery checks native encoded lengths and numerical-state
limits before allocating the input buffer, then validates SHA and the binary
codec in controlled workers. A terminal manifest receives the same validation
before returning success or opening a sink. Invalid native state fails closed
with its operator identity and original `state.*` field. Cancellation remains
cancellation; other providers retain their existing diagnostic redaction.
Python managed startup reports these failures as a frozen `StreamingRuntimeError`
with `category="checkpoint_mismatch"`, `component_kind="operator"`, the actual
`component_id` and the safe `state.*` field in `message`. Direct core errors
mapped through the generic Python boundary use `CheckpointError`; the managed
runner keeps its existing structured exception type.
Native state reads and checkpoint writes retain their transaction/publication
locks and payload owners until actual I/O settles after an abandoned waiter.
The public managed API uses local storage; a lower-level route without the
certified bounded reader cannot restore native sequence state.
