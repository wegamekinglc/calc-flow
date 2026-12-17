#!/usr/bin/env bash
# Run from the repository root with a new output path under target/.
set -euo pipefail
root="${CS_RESULTS:?}"
scripts="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$scripts/../operators:$scripts/..:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export BASE_SITE="${CS_MAIN:?}" CANDIDATE_SITE="${CS_CANDIDATE:?}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 JAX_PLATFORMS=cpu
unset PYTHONOPTIMIZE CALC_FLOW_BENCHMARK_WINDOW_PARTITIONS CALC_FLOW_BENCHMARK_WINDOW_SHARDING_PILOT
test -z "${LD_PRELOAD:-}"
mkdir "$root"
date -Is
check_install() {
    actual=$(sha256sum "$1/calc_flow/_native.so" | cut -d' ' -f1)
    echo "$2 $actual"
    test "$actual" = "$3"
}
check_install "$BASE_SITE" base "${BASE_SHA:?}"
check_install "$CANDIDATE_SITE" candidate "${HEAD_SHA:?}"
echo "profile=$TRACE"
python -P -c 'import sys,numpy,pyarrow;print(sys.version,numpy.__version__,pyarrow.__version__)'
check_compilers() {
    if ps -eo comm=,stat= | awk '$1 ~ /^(cargo|cc1plus|cc1|clang|clang\+\+|rustc|rust-lld|clippy-driver|ld.lld|collect2|gmake|ninja|cmake)$/ && $2 !~ /^[TZ]/ {n++} END {exit !n}'; then
        echo "compile during measurement"
        return 1
    fi
    echo "$(date -Is),$(head -1 /proc/pressure/cpu)" >> "$root/load.csv"
}
for i in 1 2 3 4 5; do
    check_compilers
    if (( i < 5 )); then sleep 4; fi
done
taskset -c 20,22,24,26 python -P "$scripts/profile_stream.py" &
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
date -Is
