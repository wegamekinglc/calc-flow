This is the complete, checksum-verified crates.io `arrow-ipc` 59.2.0 release.
`provenance.json` records the archive checksum and SHA-256 of every unchanged
Rust source file. Apache license and notice files are retained.

The sole adaptation is the normal `zstd` dependency minimum, raised from
0.13 to 0.14.3. This backports the dependency-only Arrow upgrade in
https://github.com/apache/arrow-rs/commit/2e3a24304ce22ac20947b8e956b55af1049dc2bd
and requires the published security fixes in zstd 0.14.3, zstd-safe 8.2.0 and
zstd-sys 2.1.2. No codec feature, Arrow type, format version, or executable
source is removed or changed.

The workspace resolves this crate from crates.io at 60.2.0. The retained
59.2.0 source and its provenance describe the earlier backport. See the
[workspace manifest](../../Cargo.toml) and [lockfile](../../Cargo.lock).
