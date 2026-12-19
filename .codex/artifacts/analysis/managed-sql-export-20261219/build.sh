#!/usr/bin/env bash
set -euo pipefail
# Keep the existing isolated release builds, including symbol and source checks.
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p target/keyed-probe
cp "$root/managed-sql-export-20261219/probe.rs" target/keyed-probe/
sed 's/(info.bytes_max, info.bytes_total)/(info.bytes_max, info.bytes_total, info.bytes_current)/' \
    "$root/sql-checkpoint-rows-20261219/build.sh" > target/keyed-probe/build.sh
bash target/keyed-probe/build.sh "$@"
