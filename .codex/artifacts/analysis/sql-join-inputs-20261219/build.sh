#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p target/fragmented
cp "$root/sql-join-inputs-20261219/probe.rs" target/fragmented/
cp "$root/sql-checkpoint-rows-20261219/build.sh" target/fragmented/
bash target/fragmented/build.sh "$@"
