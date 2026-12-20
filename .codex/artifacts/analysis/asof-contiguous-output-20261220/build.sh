#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
mkdir -p target/paired
cp "$d/probe.rs" target/paired/case.rs
echo 'use calc_flow::checkpoint_block;' >target/paired/probe.rs
cat >target/paired/instrument <<'INJECT'
printf '\n' >> crates/calc-flow/src/datafusion_join/execution.rs
cat "$probe_dir/case.rs" >> crates/calc-flow/src/datafusion_join/execution.rs
echo 'pub use execution::checkpoint_block;' >> crates/calc-flow/src/datafusion_join.rs
echo 'pub use datafusion_join::checkpoint_block;' >> crates/calc-flow/src/datafusion.rs
echo 'pub use datafusion::checkpoint_block;' >> crates/calc-flow/src/lib.rs
INJECT
sed '/^cd "$dir"$/r target/paired/instrument' \
    "$d/../sql-checkpoint-rows-20261219/build.sh" >target/paired/build.sh
bash target/paired/build.sh "$@"
