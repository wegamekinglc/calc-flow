These local fixtures were generated with PyArrow 24.0.0, independently
of the Rust zstd upgrade. Both files contain 128 rows: non-nullable int64
`value = 0..127`, and nullable UTF-8 `tag = "snapshot"` except null when
`value % 7 == 0`. IPC uses two 64-row batches; Parquet uses two 64-row groups
without dictionary encoding. Both use Zstandard compression.

The IPC test reads the fixture and round-trips two newly compressed batches.
With Parquet's optional `zstd` feature enabled, the Parquet test reads its
fixture and round-trips two new row groups. With the codec disabled, it checks
the decoder's feature-disabled error.
