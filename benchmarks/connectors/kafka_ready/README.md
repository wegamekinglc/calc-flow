# Kafka ready-message batching benchmark

This scheduled profile exercises the ready-only, fixed-partition Kafka source
from [PR #834](https://github.com/wegamekinglc/calc-flow/pull/834). A disposable
two-partition Kafka topic holds 1,024 JSON messages per partition. An
independent kcat consumer checks each partition using `read_committed` before
the timed runs. Both arms run the same native Calc Flow stream graph, emit CSV
through the same at-least-once benchmark sink, and return the same records in
partition-local order. The control admits up to two ready messages per batch and the candidate
admits up to 32. Both limits use the same ready-only offset initialization.
The comparison includes differences in sink invocation frequency.

The fixed workload includes one warmup per arm and two rounds of ten paired
workers, alternating arm order. The engine and observer use separate CPUs.
First visibility is observed as the first nonempty output. Verified drain
includes the complete stream job and independent exact comparison of both
ordered partitions. The collector also records source delivery batches,
worker CPU time, memory and artifact identities. The ten-minute acquisition
budget includes fixture and warmup; build and service startup are reported
separately. This is an end-to-end comparison on an uninterrupted bounded
fixture with at-least-once delivery.

The Complete benchmark suite runs all three profiles at 06:00 and 18:00
Asia/Shanghai and retains their raw observations and worker logs for 30 days.

## Local release result

Kafka 3.9.0 ran on CPUs 28–29, the optimized Rust workers on CPU 18 and the
observer on CPU 21. The final incremental release build took 8.66 s after
dependencies were available. Measurement completed in 7.86 s. Each of 40
timed workers independently verified the same 2,048 rows, or 81,920 rows
across the run.

| Median               | Ready cap 2 | Ready cap 32 |
|----------------------|-------------|--------------|
| First visible output | 50.90 ms    | 51.08 ms     |
| Verified drain       | 101.99 ms   | 79.54 ms     |
| Delivered batches    | 1,024       | 64           |
| Worker CPU           | 30 ms       | 10 ms        |
| Peak worker RSS      | 53.74 MiB   | 52.79 MiB    |

Paired median changes for verified drain were −18.94% and +13.29%.
The intervals were [−62.11%, −8.02%] and [−60.55%, +95.06%].
The paired latency result was inconclusive.

[Raw measurements and artifact identities](evidence/kafka-3.9-release.json)

## Ordinary multi-partition delivery

The ordinary profile uses the same fixture and independent reader with the
default one-message cap. It exercises initialization of every partition cursor
before data is emitted. The profile records absolute latency with one warmup
and ten workers. Every timed worker independently verified 2,048 rows, for
20,480 verified rows across the run. Each worker delivered 2,048 batches.
First visibility and verified drain had medians of 51.59 ms and 112.56 ms.
The run records the revision and source hashes of the optimized worker.

[Raw ordinary measurements and artifact identities](evidence/kafka-ordinary-3.9-release.json)

## Saved-cursor follow-up

A timed follow-up measures the startup path after adding explicit stale-cursor
rejection and timeout recovery. Both absolute profiles use the same independent
consumer with ten workers each. The single-partition fixture has 1,024 rows
per process and the two-partition fixture has 2,048. All 30,720 rows across
the two profiles matched exactly. Different partition assignments are separate
workloads.

| Median               | One partition | Two partitions |
|----------------------|--------------:|---------------:|
| First visible output |     542.22 ms |       51.33 ms |
| Verified drain       |     699.57 ms |      121.93 ms |
| Delivered batches    |         1,024 |          2,048 |

[Raw single-partition measurements](evidence/kafka-single-3.9-release.json) ·
[Raw two-partition follow-up measurements](evidence/kafka-ordinary-safety-3.9-release.json)
