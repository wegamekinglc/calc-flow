#!/usr/bin/env bash
# Use a fresh export for each arm. Never apply either patch to the checkout.
set -euo pipefail
results=$(cd "$(dirname "$0")" && pwd)
repo=$(git rev-parse --show-toplevel)
cd "$repo"
arms=(base candidate)
threads=4
window_checks=(test_managed_window_)
if [ "$#" = 1 ] && [ "$1" = --two ]; then
    arms=(base original candidate)
    threads=2
    window_checks=(operator::window::partitioned::tests::test_managed_window_ test_window_sharding_pilot_keeps_one_worker_serial)
elif [ "$#" != 0 ]; then
    echo "Usage: bash replay.sh [--two]" >&2
    exit 2
fi
base=b7168b4f032af4302ac62fa90b62b00b3ac46371
mkdir -p "$repo/target"
run=$(mktemp -d "$repo/target/stream-scale-poc.XXXXXXXX")
echo "Replay in $run"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
export PYO3_PYTHON="$(command -v python3)"
export BASE_SITE="$run/base/site" CANDIDATE_SITE="$run/candidate/site"
export ORIGINAL_SITE="$run/original/site"
for arm in "${arms[@]}"; do
    root="$run/$arm"
    mkdir -p "$root/src" "$root/site"
    git archive "$base" | tar -xf - -C "$root/src"
    (
        cd "$root/src"
        export CARGO_TARGET_DIR="$root/cargo"
        if [ "$arm" != base ]; then
            patch --batch -p1 -i "$results/experiment.patch"
        fi
        if [ "$arm" = candidate ] && [ "$threads" = 2 ]; then
            patch --batch --fuzz=0 -p1 -i "$results/two-workers/two-lanes.patch"
        fi
        cargo build --release --locked -p calc-flow-python -p calc-flow --features calc-flow/benchmark-internals --lib
        cp -r python/calc_flow "$root/site/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$root/site/calc_flow/_native.so"
        sha256sum "$root/site/calc_flow/_native.so"
    )
done
export PYTHONPATH="$run/base/src${PYTHONPATH:+:$PYTHONPATH}"
export POC_OUT="$run/observations"
mkdir "$POC_OUT"
TOKIO_WORKER_THREADS="$threads" PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" taskset -c 20,22,24,26 python3 -P "$results/check_paths.py" "$@"
timeout --kill-after=5s 600s taskset -c 20,22,24,26 python3 -P "$results/measure.py" "$@"
PYTHONPATH="$BASE_SITE:$PYTHONPATH" python3 -P "$results/summarize.py" "$POC_OUT/samples.csv" > "$POC_OUT/summary.csv"
(
    cd "$run/candidate/src"
    export CARGO_TARGET_DIR="$run/candidate/cargo"
    if [ "$threads" = 2 ]; then
        patch --batch --fuzz=0 -p1 -i "$results/two-workers/recorder-test.patch"
    fi
    sed "s/worker_threads = 4/worker_threads = $threads/" "$results/rollback-test.patch" | patch --batch -p1
    cargo test --locked -p calc-flow --lib --features benchmark-internals -- \
        test_poc_complete_cycle test_recurrent_tick_error test_checkpointed_full_ticks \
        numeric_tick_tail test_numeric_slab_reuses repeated_numeric_tick_matches \
        test_later_morsel_sequence packed_output_checks_only test_match_limit_rejects \
        test_probe_compacts "${window_checks[@]}" test_window_sharding_failed_close
)
