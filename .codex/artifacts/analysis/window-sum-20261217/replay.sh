#!/usr/bin/env bash
# Run from the repository root with Python benchmark dependencies installed.
set -eo pipefail
A="$PWD/.codex/artifacts/analysis/window-sum-20261217"
mkdir -p target
U=$(mktemp -d "$PWD/target/window-replay.XXXXXXXX")
export U
printf 'Output directory %s\n' "$U"
mkdir "$U/"{base,candidate}
export PYO3_PYTHON
PYO3_PYTHON=$(command -v python3)
export CARGO_TARGET_DIR="$U/build" CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
build_arm() {
    local arm="$1" commit="$2"
    mkdir "$U/$arm-src"
    git archive "$commit" | tar -xf - -C "$U/$arm-src"
    (
        cd "$U/$arm-src"
        cargo build --release --locked -p calc-flow-python -p calc-flow --features calc-flow/benchmark-internals --lib
        grep -F "$PWD/crates/calc-flow/src/lib.rs" "$CARGO_TARGET_DIR/release/libcalc_flow_python.d" >/dev/null
        cp -r python/calc_flow "$U/$arm/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$U/$arm/calc_flow/_native.so"
    )
}
build_arm base e7e5af6572ac3aaab55c40f2b6ab0e6e97ada382
build_arm candidate HEAD
cd "$U/candidate-src"
cargo test --locked -p calc-flow --lib --features benchmark-internals -- operator::window:: continuous::window_sharding_tests::
timeout -k 5 590 bash "$A/measure.sh" 2>&1 | tee "$U/measurement.txt"
