#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p target/slices
cp "$root/sql-arrow-detachment-20261219/probe.rs" target/slices/
cp "$root/sql-checkpoint-rows-20261219/build.sh" target/slices/
bash target/slices/build.sh "$@"
