# Kafka 3.9.0 finite history measurements

Each row summarizes ten optimized native collections. The worker was pinned
to logical CPU 28 and the observer to CPU 30 on Linux x86-64 WSL2, with a
local dedicated Kafka 3.9.0 service. A fresh topic for each run held the
same deterministic values read independently through kcat 1.7.1. Both
fixture observations have SHA-256
`9ac2ee33e9a7a459503beb4b15ca7f1db5186fc00cdea0bd3121e676ffd4644e`.
Every sample agreed with its fixture and projected value digest.

| Workload       | Verified rows | Before median | Before p95  | Tuned median | Tuned p95 |
|----------------|---------------|---------------|-------------|--------------|-----------|
| One partition  |         2,047 |   1,213.06 ms | 1,315.38 ms |    147.79 ms | 154.46 ms |
| Two partitions |         4,094 |   2,357.05 ms | 2,897.77 ms |    218.99 ms | 323.61 ms |

These are two independently measured absolute profiles. The first used
`b73b46955f4190629958bb4c69e7f839158fbfe3`. The tuned build used
`47e5aa14eb31bab643618bd9bdb8b429178864c3` and imports the same locked driver.
The tuned source completes a dense range after delivering its final offset,
retaining the stable EOF check for sparse ranges. It sets the finite
receiver's queue backoff to 50 ms. Collection CPU time and maximum RSS
remain visible in each profile's raw samples.

The first runner completed in 43.37 seconds and the tuned runner completed in
7.65 seconds, within the 300-second measurement plan. The tuned optimized
build took 37.68 seconds outside that budget. A CPython 3.14 wheel compiled
from the tuned source also collected and verified 4,094 rows each through
the synchronous and asynchronous Python entry points. The unpacked native
extension SHA-256 is
`77c03d8158f3d864c9583f8e32163ad4ca53e5ebc28cd1b0b653d2253dcbe991`.

[First samples](before-tuning/results.json) ·
[First provenance](before-tuning/provenance.json) ·
[Tuned samples](tuned/results.json) · [Tuned provenance](tuned/provenance.json) ·
[Tuned build log](tuned/build.log) · [Tuned broker tests](tuned/kafka-history-green-tuned.log) ·
[Python wheel smoke check](tuned/kafka-history-wheel-live.log)
