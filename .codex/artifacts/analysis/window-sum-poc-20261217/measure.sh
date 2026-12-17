#!/usr/bin/env bash
set -eo pipefail
A=$(cd "$(dirname "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$A:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 JAX_PLATFORMS=cpu
export BASE_SITE="$U/base" CANDIDATE_SITE="$U/candidate" ROLLING_OUT="$U/results"
unset CALC_FLOW_BENCHMARK_WINDOW_PARTITIONS CALC_FLOW_BENCHMARK_WINDOW_SHARDING_PILOT CALC_FLOW_POC_WINDOW CALC_FLOW_POC_TRACE
date -Is
mkdir "$ROLLING_OUT"
test -z "${LD_PRELOAD:-}"
for cpu in 20 22 24 26; do cat "/sys/devices/system/cpu/cpu$cpu/topology/core_id";done | sort -u | awk 'END{exit (NR!=4)}'
sha256sum "$U/"{base,candidate}/calc_flow/_native.so |cut -d' ' -f1
quiet(){
  if ps -eo comm=,stat= | awk '$1 ~ /^(cargo|cc1plus|cc1|clang|clang\+\+|rustc|rust-lld|clippy-driver|ld.lld|collect2|gmake|ninja|cmake)$/ && $2 !~ /^[TZ]/ {n++} END {exit !n}';then echo "compile during measurement";return 1;fi
  echo "$(date -Is),$(head -1 /proc/pressure/cpu)" >> "$ROLLING_OUT/load.csv"
}
for i in 1 2 3 4 5;do quiet; if (( i < 5 ));then sleep 4;fi; done
for arm in base candidate;do
    site="${arm^^}_SITE"
    export CALC_FLOW_POC_TRACE=1
    PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=2 taskset -c 20,22 python3 -P "$A/recovery.py" "$arm" >> "$ROLLING_OUT/recovery.jsonl"
    for name in both group; do
        quiet
        printf 'sample\nstop\n' | PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=1 taskset -c 20 \
            python3 -P "$A/measure.py" "$arm" "$name" 1 | sed '/^ready$/d' >> "$ROLLING_OUT/control.jsonl"
    done
    unset CALC_FLOW_POC_TRACE
done
quiet
taskset -c 20,22,24,26 python3 -P "$A/measure.py" &
pid=$!
while kill -0 "$pid" 2>/dev/null;do
    quiet || { kill -TERM "$pid" || true;wait "$pid" || true;exit 4; }
    sleep 2
done
wait "$pid"
python3 -P "$A/summarize.py" "$ROLLING_OUT" |tee "$ROLLING_OUT/summary.csv"
date -Is
