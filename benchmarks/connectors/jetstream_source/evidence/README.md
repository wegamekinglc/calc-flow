# Managed JetStream observations on NATS 2.15.3

The release worker from `61c0722eca8ff1643db9524efb6017bcf961dc7e` ran on
x86-64 WSL2. The native worker used CPU 28 and the CLI observer used CPU 30.
The fixture held four messages with 128 JSON rows each. NATS CLI 0.5.2
confirmed the exact stored values before measurement and all four ACKs
with zero pending messages after each sample.

| Verified rows per sample | Samples | Median collect | p95 collect |
| ------------------------ | ------- | -------------- | ----------- |
|                      512 |      10 |      131.30 ms |   138.05 ms |

The complete runner took 2.63 seconds within its 300-second budget. The
cold optimized build took 5 minutes and 56 seconds separately. The final
warm build took 10.46 seconds. The parent has no equivalent JetStream source
profile, so these are absolute measurements.

- [Raw worker and CPU samples](results.json)
- [Independent NATS consumer observations](broker-observations.json)
- [Expected row values](fixture.json)
- [Use-case tests on the real broker](broker-tests.log)
- [Executable and source hashes](provenance.json)
- [Exact release build](build.log) and [run output](run.log)

[Current observations after the review fixes](review/README.md) use the same fixed measurement plan.
