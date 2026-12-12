# Bounded MySQL transaction expansion

The Zstandard profile extends the [standalone raw binlog probe](bounded.md).
It expands one admitted MySQL 8.4 transaction payload. It validates that the
complete compressed input is one standard Zstandard frame before starting the
inflater. Skippable frames, truncation, a trailing byte, and concatenated
frames fail admission. [Zstandard frame format](https://www.rfc-editor.org/rfc/rfc8878.html#name-window-descriptor)

The probe caps the Zstandard decoder window at 2 MiB and caps the output at
64 KiB. It checks the frame's declared window before creating a decoder,
including for frames that include a content size. The library window limit
also applies during expansion. It allocates the admitted advertised length once, fills that buffer
and probes for one extra decoded byte. False large and false small length
claims both fail, including for frames without a content size in their own
header. The 256 KiB physical-packet limit from the raw profile remains in
force. These are decoder and output bounds. The separate process RSS
measurement includes the TLS and SQL fixture paths.

The [fixed plan](bounded-zstd-plan.json) records one warmup and ten absolute
replays of the 16-row transaction. An independent SQL lookup checks committed
row values. The pinned driver verifies the row images and XID, and its fixture
decoder supplies a SHA-256 oracle for the complete decoded payload. Each
sample verifies its byte count and digest against that oracle. The larger
128-row fixture exercises rejection before expansion. The same acquisition
also verifies full TLS authentication, cached fast authentication and idle
reader cancellation.

The timed expansion interval begins at Zstandard frame validation and ends
with exact-length output. A second metric includes TCP, verified TLS,
file-position replay, envelope validation, expansion and output hashing.
Both metrics use the same samples. The complete suite runs raw and expansion
profiles in separate MySQL service instances at 06:00 and 18:00 Asia/Shanghai.

The next decoder prerequisite is bounded parsing of the inner event
sequence, followed by a bounded table-map and row transaction state with a
commit-gated cursor. The probe does not register a production connector.

To reproduce, use the fixture setup and locked build from the
[raw profile](bounded.md) and add the expansion profile selector.

```bash
timeout 120s python -m scripts.benchmark_mysql_bounded_binlog \
  --binary target/mysql-binlog-benchmark/release/calc-flow-mysql-binlog-driver-probe \
  --cpu 16 --profile zstd --output target/benchmark-results/mysql-bounded-binlog/zstd
```

## Local release result

MySQL 8.4.13 ran on CPUs 14–15, the worker on CPU 16 and the observer on
CPU 21. Acquisition took 1.17 seconds and the incremental release build
took 3.03 seconds. Every timed replay matched the independent SHA-256
oracle for the same 18,790 decoded bytes, with 160 verified rows across
the ten samples. The 299-byte admitted event produced these bytes. The
732-byte oversized event advertised 542,822 decoded bytes and was
rejected before expansion.

| Measurement                       | Median   | p95      |
|-----------------------------------|---------:|---------:|
| Bounded frame expansion           | 11.23 µs | 22.01 µs |
| Verified TLS through output hash  |  5.84 ms |  7.94 ms |

The full worker, including SQL setup, the independent oracle and idle
cancellation, used 20 ms CPU and a peak RSS of 9.45 MiB.

[Raw samples](evidence/bounded-zstd/raw.json) · [Provenance](evidence/bounded-zstd/provenance.json) · [Summary](evidence/bounded-zstd/summary.json)

## Window admission rerun

The fixed profile on `939d41f6` again verified all ten 18,790-byte
expansions against the independent SHA-256 oracle. An additional test
constructed a valid known-size 4 KiB frame with a separately declared
2 MiB window and verified rejection under a 4 KiB cap. It also checked
a nonzero window mantissa at the configured exponent and an exact-limit
window.

The rerun measured a 20.52 µs median and 29.03 µs p95 for expansion, and a
4.85 ms median and 9.12 ms p95 through verified output hashing. Acquisition
took 1.32 seconds after a 3.03-second incremental build.

[Raw review samples](evidence/bounded-zstd-reviewed/raw.json) · [Provenance](evidence/bounded-zstd-reviewed/provenance.json) · [Summary](evidence/bounded-zstd-reviewed/summary.json)

The final validation at `b0642203` groups the exact-frame and declared-window
checks before the decoder is constructed. All ten MySQL samples matched the
independent hash and byte count again. Expansion measured a **9.34 µs**
median and **12.44 µs** p95. Verified TLS replay measured a **4.10 ms**
median and **4.93 ms** p95. Acquisition took 1.07 seconds after a 3.95-second
release build. This run used server CPUs 24–25, worker CPU 26, and observer
CPU 27. Results from the two host placements are absolute measurements.

[Final raw samples](evidence/bounded-zstd-final/raw.json) ·
[Final provenance](evidence/bounded-zstd-final/provenance.json) ·
[Final summary](evidence/bounded-zstd-final/summary.json)
