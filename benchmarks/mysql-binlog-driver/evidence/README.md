# MySQL 8.4.13 driver observations

The optimized probe at `0a2f75bbe3e28b950a940ab8529f172e4a0f59e0` ran on
x86-64 WSL2 against a disposable MySQL 8.4.13 instance. It verified all 768 row
changes per sample against SQL values and exercised the interrupted,
committed, and DDL boundary checks before measurement.

| Driver workload | Verified samples | Median latency | p95 latency |
| --------------- | ---------------- | -------------- | ----------- |
| Plain           |               10 |       4.593 ms |    5.381 ms |
| Compressed      |               10 |       3.590 ms |    4.018 ms |

The plain transaction occupied 57,108 binlog bytes. The compressed transaction
occupied 1,983 binlog bytes, including a 1,904-byte payload event advertising
56,977 decoded bytes. These measurements describe one local driver and fixture.
There is no shipped CDC connector baseline and the figures do not determine
the performance or memory bounds of a future source.

The recorded worker took 0.82 seconds, including fixture setup, proof checks,
warmups, measurement and cleanup. The recorded optimized rebuild took 2.46
seconds after dependency compilation.

[Raw driver output](raw.json) · [Summary](summary.json) ·
[Executable and source provenance](provenance.json) ·
[Build output](build.log) · [Run output](run.log)
