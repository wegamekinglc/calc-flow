#!/usr/bin/env bash
# Run from the repository root under a 590 s timeout. Supply three
# installation directories and an empty destination through the environment.
set -euo pipefail
D="${CS_RESULTS:?}"
scripts="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}"
release="${CS_RELEASE:?}"
main="${CS_MAIN:?}"
fixed="${CS_CANDIDATE:?}"
mkdir -p "$D"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 JAX_PLATFORMS=cpu
unset PYTHONOPTIMIZE CALC_FLOW_BENCHMARK_WINDOW_PARTITIONS CALC_FLOW_BENCHMARK_WINDOW_SHARDING_PILOT
test -z "${LD_PRELOAD:-}"
date -Is
sha256sum "$release/calc_flow/_native.so" "$main/calc_flow/_native.so" "$fixed/calc_flow/_native.so"
python -P -c 'import sys,numpy,pyarrow;print(sys.version,numpy.__version__,pyarrow.__version__)'
check_compilers() {
    if ps -eo comm=,stat= | awk '$1 ~ /^(cargo|cc1plus|cc1|clang|clang\+\+|rustc|rust-lld|clippy-driver|ld.lld|collect2|gmake|ninja|cmake)$/ && $2 !~ /^[TZ]/ {n++} END {exit !n}'; then
        echo "compile during measurement"
        return 1
    fi
    echo "$(date -Is),$(head -1 /proc/pressure/cpu)" >> "$D/load.csv"
}
for i in 1 2 3 4 5; do
    check_compilers
    if (( i < 5 )); then sleep 4; fi
done

measure_case() {
    export CASE="$1" BASE_SITE="$2" CANDIDATE_SITE="$3" CASE_OUT="$D/$1"
    mkdir "$CASE_OUT"
    taskset -c 20,22,24,26 python -P "$scripts/measure.py" &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if ! check_compilers; then
            kill -TERM "$pid" || true
            wait "$pid" || true
            exit 4
        fi
        sleep 2
    done
    wait "$pid"
    python -P "$scripts/summarize.py" "$CASE_OUT" | tee "$CASE_OUT/summary.json"
    date -Is
}

measure_case main "$main" "$fixed"
measure_case release "$release" "$fixed"
measure_case rank "$main" "$fixed"
measure_case disordered "$main" "$fixed"
measure_case canonical "$main" "$fixed"
