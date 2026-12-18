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
# Compile the maintained operator fixture with two allocator configurations.
bench=crates/calc-flow/benches/stream_join_perf.rs
timed=crates/calc-flow/benches/stream_join_timing.rs
sed -n -i '/^const SECOND:/,/^const BASE_TS:/p; /^const ROW_LIMIT:/,/^const AFTER:/p;
    /^fn spec(/,/^}/p; /^fn new_operator(/,/^}/p; /^fn job(/,/^}/p;
    /^fn plain_ctx(/,/^}/p; /^async fn feed(/,/^}/p' "$bench"
cat "$probe_dir/probe.rs" >> "$bench"
cp "$bench" "$timed"
cat >> "$bench" <<'RUST'
fn main() {
    fanout(|push| {
        let info = allocation_counter::measure(push);
        (info.bytes_max, info.bytes_total)
    });
}
RUST
cat >> "$timed" <<'RUST'
fn main() {
    fanout(|_| panic!("memory requests require the counted executable"));
}
RUST
cat >> crates/calc-flow/Cargo.toml <<'TOML'

[[bench]]
name = "stream_join_timing"
harness = false
required-features = ["benchmark-internals"]
TOML
touch crates/calc-flow/src/lib.rs
date -Is
cargo build --locked --offline --release -p calc-flow --features benchmark-internals \
    --bench stream_join_perf --bench stream_join_timing --message-format=json > build.json
python3 - <<'PY'
import json
import pathlib
import shutil
import subprocess

root = pathlib.Path.cwd()
outputs = {"stream_join_perf": "counted", "stream_join_timing": "probe"}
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
