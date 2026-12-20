#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
mkdir -p target/paired
cp "$d/probe.rs" target/paired/case.rs
echo 'use calc_flow::checkpoint_block;' >target/paired/probe.rs
cat >target/paired/instrument <<'INJECT'
printf '\n' >> crates/calc-flow/src/datafusion_rolling/sql_sum_range.rs
cat "$probe_dir/case.rs" >> crates/calc-flow/src/datafusion_rolling/sql_sum_range.rs
echo 'pub use sql_sum_range::checkpoint_block;' >> crates/calc-flow/src/datafusion_rolling.rs
echo 'pub use datafusion_rolling::checkpoint_block;' >> crates/calc-flow/src/lib.rs
INJECT
sed '/^cd "$dir"$/r target/paired/instrument' \
    "$d/../sql-checkpoint-rows-20261219/build.sh" >target/paired/build.sh
bash target/paired/build.sh "$@"
