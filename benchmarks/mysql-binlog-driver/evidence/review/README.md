# MySQL 8.4.13 driver observations after review

The optimized probe at `7782cce01c840fee296fdce967a756fdeda77571`
repeated the fixed benchmark plan on x86-64 WSL2 against the isolated MySQL
8.4.13 fixture. The worker took 0.95 seconds. The optimized rebuild took 3.00
seconds with cached dependencies.

| Driver workload | Verified samples | Median latency | p95 latency |
| --------------- | ---------------- | -------------- | ----------- |
| Plain           |               10 |       3.638 ms |    3.993 ms |
| Compressed      |               10 |       3.337 ms |    3.981 ms |

Each sample verified 768 changes against independent SQL reads. The compressed
transaction's 1,904-byte payload frame advertised 56,977 decoded bytes. The
same run verified both restart cuts and rejection of the fixture DDL. These
results characterize the current driver in absolute terms. The
[earlier run](../README.md) is evidence for the original probe version.

[Raw driver output](raw.json) · [Summary](summary.json) ·
[Executable and source provenance](provenance.json) ·
[Build output](build.log) · [Run output](run.log)
