#!/usr/bin/env bash
set -euo pipefail
work=target/supertrend-evidence
release=target/supertrend-build/release
core=$(find "$release/deps" -maxdepth 1 -name 'libcalc_flow-*.rlib' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)
native=()
for folder in "$release"/build/*/out; do native+=(-L "native=$folder"); done
rustc --edition=2024 -O "$work/batch-allocations.rs" \
    -L "dependency=$release/deps" "${native[@]}" \
    --extern "calc_flow=$core" \
    --extern "allocation_counter=$release/deps/liballocation_counter-7639d3557a223e7a.rlib" \
    -o "$work/batch-allocations"
"$work/batch-allocations" \
    /home/wegamekinglc/dev/github/my-claude/workspace/calc-flow/target/ta-lib-array-research/catalog/inputs
sha256sum "$core"
