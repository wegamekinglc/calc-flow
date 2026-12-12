# JetStream checkpoint benchmark after the cancellation and pull-limit fixes

The optimized worker from `c931bd59a6bc61534799ef88f0a8d93fa2bb2a9e` ran on CPU 28,
with the NATS CLI 0.5.2 observer on CPU 30 and a NATS 2.15.3 broker.
The fixed plan ran one warmup and ten absolute timed samples. Each
sample checked 512 decoded rows and four ACK positions with zero broker
messages awaiting ACK. [Measurement plan](../../plan.json)

| Verified rows per sample | Samples | Median collect | p95 collect |
| ------------------------ | ------- | -------------- | ----------- |
|                      512 |      10 |      132.08 ms |   134.24 ms |

The runner elapsed time was 2.63 seconds of its 300-second
budget. The optimized rebuild and exact-head warm build took 291.99 seconds
and 0.42 seconds separately.

- [Raw worker and CPU samples](results.json)
- [Independent NATS consumer observations](broker-observations.json)
- [Expected row values](fixture.json)
- [Executable and source hashes](provenance.json)
- [Optimized rebuild](rebuild.log), [exact-head build](build.log),
  and [run output](run.log)
- [Cancelled open before the fix](cancel-red.log) and
  [after the fix](cancel-green.log)
- [Incompatible limits before the fix](pull-limits-red.log) and
  [real broker tests with the fix](broker-tests.log)

The CPython 3.13.18 wheel used `connector-jetstream` and the default file
connector. The installed Python Project held ACKs until the checkpoints
were durable, resumed the unacknowledged message after cancellation, and
wrote rows `[1, 2]` as committed Parquet parts with broker ACK floor 2.
[Wheel hash and live Python smoke](python-wheel.log)
