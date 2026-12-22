# Rust crate release

Publish only `calc-flow` to crates.io. The Python binding remains unpublished as
a Rust crate; PyPI releases retain their existing workflow and tag namespace.
The package keeps the workspace's calendar version, currently `2026.12.23`, and
MSRV `1.95.0`. Do not independently bump the Rust version: workspace crates,
Python metadata, and exact binding dependencies must stay aligned.

[Freeze the release at request time](release-snapshot.md). The Rust and
Python packages use the same candidate, excluding all later merges.

## Rehearse

Reuse the PR packaging and audit results. For an optional local rehearsal
from a clean checkout of the frozen candidate, run these commands.

```bash
python scripts/verify_rust_release.py --version-only
python -m unittest scripts.test_verify_rust_release
cargo package -p calc-flow --locked
cargo publish -p calc-flow --locked --dry-run
python scripts/verify_rust_release.py --consumer
version=$(python scripts/verify_rust_release.py --version-only)
cargo check --manifest-path "target/package/calc-flow-${version}/Cargo.toml" --target-dir target --locked --all-features
cargo audit --file "target/package/calc-flow-${version}/Cargo.lock" \
  --ignore RUSTSEC-2026-0235
```

Cargo creates `target/package/calc-flow-<version>.crate` and verifies its extracted
library. The inspector checks the normalized crates.io manifest, license,
README, sources, examples, and benches, while excluding repository integration
tests. The consumer runs the packaged README quickstart in its own
workspace under `target/`, using the extracted distribution and registry
dependencies. Its `[workspace]` boundary prevents it from inheriting repository
patches. No Python process or local connector crate is needed at runtime.

`cargo publish --dry-run` verifies packaging without uploading or proving
ownership of a crates.io name. PRs and manual runs of `release-rust.yml` perform
the rehearsal and audit. The standard CI retains full regression, coverage,
cross-platform, and workspace supply-chain checks.

## Registry dependencies and availability

The crate uses registry Arrow IPC and Parquet 60 with the zstd 0.14 dependency
chain. Audit the packaged registry lockfile during release rehearsal. Consumers
should audit their own resolved lockfiles as well.

Check that the exact version is available for publication on
[crates.io](https://crates.io/crates/calc-flow) immediately before pushing the
release tag. A dry-run does not verify registry ownership or credentials.

## Publish after review

The release coordinator verifies required CI checks and the registry audit are
green and checks out the reviewed candidate recorded for this request. Configure
the GitHub `crates-io` environment with required reviewers and a crates.io API
token in its `CARGO_REGISTRY_TOKEN` secret. The token must have publish permission
for `calc-flow`; first publication also requires permission to create the name.
Never put tokens in source, logs, command arguments, or issue comments.

An authorized coordinator creates and pushes an annotated core release tag:

```bash
git fetch --no-tags origin main
python scripts/verify_release_snapshot.py || exit 1
version=$(python scripts/verify_rust_release.py --version-only)
git tag -a "calc-flow-v${version}" -m "Release calc-flow ${version}"
git push origin "calc-flow-v${version}"
```

The workflow validates the namespace, shared version, annotated tag, and
frozen candidate. It packages the crate, runs the external consumer, and
audits the registry lockfile. Only a tag push can reach the environment-gated upload job.
Manual dispatch and PR runs never publish. After upload, confirm the crates.io
version and docs.rs build, then run the quickstart in a fresh Cargo application
with a registry `calc-flow` dependency. Crates.io versions are immutable: use a
new aligned version for a replacement release.
