#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p target/queue
cp "$root/stream-queue-footprint-20261219/probe.rs" target/queue/
cp "$root/sql-checkpoint-rows-20261219/build.sh" target/queue/
bash target/queue/build.sh "$@"
