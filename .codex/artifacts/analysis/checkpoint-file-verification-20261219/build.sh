#!/usr/bin/env bash
set -euo pipefail
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}/prod"
d=$(cd "$(dirname "$0")" && pwd)
dir=$PWD/target/$1
mkdir "$dir"
git archive "$2" Cargo.toml Cargo.lock crates vendor | tar -x -C "$dir"
git rev-parse "$2" >"$dir/source"
cd "$dir"
bench=crates/calc-flow/benches/m4_state_window.rs
sed -i '/^fn state_backend_io/,$d' "$bench"
cat "$d/probe.rs" >> "$bench"
touch crates/calc-flow/src/lib.rs
date -Is
cargo build --release --locked --offline -p calc-flow --features benchmark-internals \
    --bench m4_state_window --message-format=json >build.json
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
    name = target["name"]
    if name in ("calc_flow", "m4_state_window"):
        assert not item["fresh"] and pathlib.Path(target["src_path"]).is_relative_to(root)
        seen.add(name)
        if name == "m4_state_window":
            shutil.copy2(item["executable"], "probe")
assert seen == {"calc_flow", "m4_state_window"}
PY
sha256sum probe
date -Is
