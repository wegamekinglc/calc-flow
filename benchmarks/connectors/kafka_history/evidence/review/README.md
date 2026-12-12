# Kafka history after cancellation and ownership review

The release worker from `4f994bd5b242223216b251c3c758edebc7ef8306` collected
from a new two-partition topic on the isolated Kafka 3.9.0 service. Both
cases used the existing fixed profile, with one warmup and ten measured
replays. The kcat-read fixture SHA-256 is
`9ac2ee33e9a7a459503beb4b15ca7f1db5186fc00cdea0bd3121e676ffd4644e`.
Each measured output matched its independently read rows.

| Workload       | Verified rows | Median collect | p95 collect |
| -------------- | ------------- | -------------- | ----------- |
| One partition  |         2,047 |      70.380 ms |  207.255 ms |
| Two partitions |         4,094 |     174.213 ms |  238.671 ms |

The runner completed in 6.40 seconds within its 300-second budget. The
separately recorded release build took 21.02 seconds. This is one absolute
profile. The [earlier profiles](../README.md) retain their original sample
and build identities.

[Raw sample values](results.json) · [Executable and source hashes](provenance.json) ·
[Build output](build.log) · [Run output](run.log)
