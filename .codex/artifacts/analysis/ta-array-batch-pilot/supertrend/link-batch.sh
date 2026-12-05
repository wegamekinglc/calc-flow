#!/usr/bin/env bash
set -euo pipefail

artifact=$(cd "$(dirname "$0")" && pwd)
release=${1:?pass the compiled Cargo release directory}
core=${2:?pass the measured calc_flow rlib}
counter=${3:?pass the release allocation_counter rlib}
inputs=${4:?pass the TA-Lib catalog inputs directory}
work=target/supertrend-evidence
mkdir -p "$work"
native=()
for folder in "$release"/build/*/out; do native+=(-L "native=$folder"); done
rustc --edition=2024 -O "$artifact/batch-allocations.rs" \
    -L "dependency=$release/deps" "${native[@]}" \
    --extern "calc_flow=$core" --extern "allocation_counter=$counter" \
    -o "$work/batch-allocations"
"$work/batch-allocations" "$inputs"
sha256sum "$core"
