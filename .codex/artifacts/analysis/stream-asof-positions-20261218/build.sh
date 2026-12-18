#!/usr/bin/env bash
set -euo pipefail
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}/prod"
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
bench=crates/calc-flow/benches/stream_asof_perf.rs
# Reuse the ASOF workload, operator, event progress and checked output collector.
sed -i '/^fn main() {$/a\    if std::env::var_os("ASOF_POSITIONS").is_some() { return positions(); }' "$bench"
cat "$probe_dir/probe.rs" >> "$bench"
touch crates/calc-flow/src/lib.rs
date -Is
cargo build --locked --offline --release -p calc-flow --features benchmark-internals \
    --bench stream_asof_perf --message-format=json > build.json
python3 - <<'PY'
import json
import pathlib
import shutil

root = pathlib.Path.cwd()
seen = set()
for item in map(json.loads, pathlib.Path("build.json").read_text().splitlines()):
    if item["reason"] != "compiler-artifact":
        continue
    target = item["target"]
    if target["name"] in ("calc_flow", "stream_asof_perf"):
        assert not item["fresh"] and pathlib.Path(target["src_path"]).is_relative_to(root)
        seen.add(target["name"])
        if target["name"] == "stream_asof_perf":
            shutil.copy2(item["executable"], "probe")
assert seen == {"calc_flow", "stream_asof_perf"}
PY
sha256sum probe
date -Is
