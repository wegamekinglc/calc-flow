#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p target/strings
cp "$root/grouped-string-keys-20261219/probe.rs" target/strings/
cp "$root/sql-checkpoint-rows-20261219/build.sh" target/strings/
bash target/strings/build.sh "$@"
