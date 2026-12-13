# calc-flow-connectors

This crate provides transport implementations and format codecs for Calc
Flow batch and stream projects. The trusted `calc_flow::ConnectorRegistry`
resolves source and sink factories for each lifecycle. A finite source
feeds a `BatchConnectorPlan`. Streaming jobs use `StreamSource`, `StreamSink`,
or `TransactionalStreamSink`.

## Feature gates

Each transport compiles behind its own feature; lightweight pure-Rust
format codecs (CSV, newline JSON) are always compiled. The default
feature set is `file`.

| Feature      | Surface                                                                   |
|--------------|---------------------------------------------------------------------------|
| `file`       | CSV, NDJSON and Parquet reads, batch Arrow IPC reads and Parquet writes   |
| `s3`         | Pinned Parquet reads and transactional stream writes (enables `file`)     |
| `kafka`      | Finite history, streaming source and transactional sink                   |
| `jetstream`  | Durable pull consumer with acknowledgment after checkpoint publication    |
| `postgresql` | Batch and stream snapshots, polling, CDC and transactional writes         |
| `mysql`      | Batch and stream snapshots, polling, append/upsert and epoch-ledger sinks |
| `mysql-cdc`  | Managed snapshot and binlog change capture (enables `mysql`)              |
| `clickhouse` | Batch and stream snapshots, polling and deduplicating writes              |
| `http`       | Polling source with conditional-request validators                        |
| `websocket`  | Inferred or fixed-schema input and a Linux NDJSON stdout sink             |

With `s3` enabled, `register_file_connectors` registers S3 alongside local
files. See the [connector guides](../../docs/table-engine/connectors/README.md)
for identities, supported directions, and options. Check the running
process's capabilities for the registrations available in a given build.

## TLS dependencies

WebSocket connections use the Mozilla trust anchors from `webpki-roots` 1.0.10
directly through a custom Rustls connector. Certificate and hostname validation
remain enabled by default; only the existing explicit `insecure` option bypasses
verification. Plain `ws://` connections remain supported.

PostgreSQL retains its existing TLS negotiation and verification modes. Until
`pgwire-replication` publishes a release using roots v1, a library-only copy of
its registry 0.4.0 release replaces only that dependency requirement. Its Rust
executable sources are unchanged; the original registry checksum, per-file
hashes and whitespace normalization are recorded in
[the backport provenance](../../vendor/pgwire-replication/provenance.json), with
maintenance instructions in [the backport note](../../vendor/pgwire-replication/README.calc-flow.md).
No Git/alternate registry source, audit ignore or deny-policy exception is added.
