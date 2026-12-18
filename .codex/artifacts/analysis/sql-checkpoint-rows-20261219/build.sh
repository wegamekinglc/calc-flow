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
bench=crates/calc-flow/benches/stream_sql_aggregate.rs
timed=crates/calc-flow/benches/sql_checkpoint_timing.rs
sed -i '/^struct Aggregate {/i #[derive(Clone)]' "$bench"
sed -i '/^fn main()/,$d' "$bench"
cat "$probe_dir/probe.rs" >> "$bench"
cp "$bench" "$timed"
cat >> "$bench" <<'RUST'
fn main() {
    checkpoint_block(|push| {
        let info = allocation_counter::measure(push);
        (info.bytes_max, info.bytes_total)
    });
}
RUST
cat >> "$timed" <<'RUST'
fn main() {
    checkpoint_block(|_| panic!("memory requests require the counted executable"));
}
RUST
cat >> crates/calc-flow/Cargo.toml <<'TOML'

[[bench]]
name = "sql_checkpoint_timing"
harness = false
required-features = ["benchmark-internals"]
TOML
touch crates/calc-flow/src/lib.rs
date -Is
cargo build --locked --offline --release -p calc-flow --features benchmark-internals \
    --bench stream_sql_aggregate --bench sql_checkpoint_timing --message-format=json > build.json
python3 - <<'PY'
import json
import pathlib
import shutil
import subprocess

root = pathlib.Path.cwd()
outputs = {"stream_sql_aggregate": "counted", "sql_checkpoint_timing": "probe"}
seen = set()
for item in map(json.loads, pathlib.Path("build.json").read_text().splitlines()):
    if item["reason"] != "compiler-artifact":
        continue
    target = item["target"]
    name = target["name"]
    if name in outputs or name == "calc_flow":
        assert not item["fresh"] and pathlib.Path(target["src_path"]).is_relative_to(root)
        seen.add(name)
        if name in outputs:
            dest = outputs[name]
            shutil.copy2(item["executable"], dest)
            symbols = subprocess.check_output(["nm", "-C", dest])
            assert (b"allocation_counter::" in symbols) == (dest == "counted")
assert seen == {"calc_flow", *outputs}
PY
sha256sum probe counted
date -Is
