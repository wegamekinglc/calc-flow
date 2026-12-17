#!/usr/bin/env bash
set -euo pipefail
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_TARGET_DIR="$PWD/target/prod"
probe_dir=$(cd "$(dirname "$0")" && pwd)
name=$1
ref=$2
dir=$PWD/target/$name
case "$name" in base|candidate) ;; *) exit 2 ;; esac
mkdir -p target
mkdir "$dir"
git archive "$ref" Cargo.toml Cargo.lock crates vendor | tar -x -C "$dir"
git rev-parse "$ref" > "$dir/source"
cd "$dir"
source_dir=crates/calc-flow/src
cat >>"$source_dir/operator/snapshot_sql/mod.rs" <<'RUST'

impl SnapshotSqlOperator {
    pub fn probe_config(&mut self, d: bool) {
        self.set_stream_resources(DataFusionConfig { collect_diagnostics:d, ..DataFusionConfig::default() }, UdfRegistrySnapshot::default(),Vec::new());
    }
    pub fn probe_bytes(&mut self) -> (usize,usize,usize) {
        self.runtime.runtime().unwrap().probe_bytes()
    }
}
RUST
cat >>"$source_dir/datafusion.rs" <<'RUST'

impl DataFusionRuntime {
    pub(crate) fn probe_bytes(&self) -> (usize,usize,usize) {
        let metrics = self.metrics.lock();
        (metrics.len(), metrics.capacity()*size_of::<DataFusionQueryMetric>(),
        metrics.iter().map(|m|m.logical_plan.capacity()+m.physical_plan.capacity()).sum())
    }
}
RUST

cat >>"$source_dir/operator/sql.rs" <<'RUST'

impl SqlOperator {
    pub fn probe_bytes(&mut self) -> (usize,usize,usize) {
        self.stream_state.runtime().unwrap().probe_bytes()
    }
}
RUST
mkdir -p "$source_dir/bin"
cp "$probe_dir/probe.rs" "$source_dir/bin/stream_memory_probe.rs"
# Extracted commit timestamps can be older than another revision's rlib.
# Require Cargo to compile this library even with a shared dependency cache.
touch "$source_dir/lib.rs"
date -Is
cargo build --locked --offline --release -p calc-flow --features benchmark-internals --bin stream_memory_probe
grep -qF "$dir/crates/calc-flow/src/lib.rs" "$CARGO_TARGET_DIR/release/stream_memory_probe.d"
cp "$CARGO_TARGET_DIR/release/stream_memory_probe" ./probe
sha256sum probe
date -Is
