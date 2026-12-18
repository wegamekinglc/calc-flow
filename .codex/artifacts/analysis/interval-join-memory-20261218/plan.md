# Deferred interval Join output

Compare main `9c19cdc63872b4a6e59107a4678d79a4825161c7` with the fixed-width delivery
change on `feature/interval-join-memory`. Record both source IDs and binary
digests before sampling. Reuse the stream_join_perf operator, time bounds,
job and setup helpers with a non-null Int64 key, timestamp and Int64 value.
Preload 1024 left rows and time one 1024-row right push. Four keys produce
262144 ordered pairs. Check every value, timestamp, sequence, chunk size,
byte budget, match count and retained counts. The collector checks the first
output time, then consumes one chunk at a time. Completion includes the
per-row checks and any wait inside the collector.

- Fast drain, 4096 rows per chunk, tests single-run coordinates.
- Tight budget, 64 rows, tests storage of thousands of ranges.
- A yielding collector holds the previous two chunks with a 4096-row budget
  to check delivery under backpressure. Record wait separately. There is no
  task queue in this direct operator fixture.
- Two left runs, 4096 rows, exercises interleaving across retained batches.

Pin the current-thread runtime to CPU 20. Use isolated release binaries with
the normal allocator for time and an allocation counter for a separate push
per arm and round. Record peak and total allocations, RSS and high water.
Start fresh processes for each round, warm up one pair, then ten alternating
pairs, reversing the starting order for the second round. Each observation
averages 24 complete pushes with fresh operators. Use the repository paired
rule for first emission and completion. Report block p50, p95 and throughput
per case. Hold adverse timings or uncertain outcomes. Allow 600 seconds total
including preparation, correctness and process cleanup, excluding release
builds estimated at 3 to 10 minutes per revision. Stop on resource pressure.

Build from the repository root with `bash "$d/build.sh" base <main-sha>` and
`bash "$d/build.sh" candidate <candidate-sha>`, with `d` set to this directory.
Run `PYTHONPATH=. python "$d/measure.py"` with the benchmark dependencies.
