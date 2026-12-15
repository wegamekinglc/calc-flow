set -eo pipefail
date -Is
python3 -P - <<'PY'
import os
from pathlib import Path
cpus = {20, 22, 24, 26}
assert cpus <= os.sched_getaffinity(0)
cores = {Path(f"/sys/devices/system/cpu/cpu{i}/topology/core_id").read_text() for i in cpus}
assert len(cores) == 4
print("4 separate cores in affinity mask")
PY
test ! -f "$ROLLING_OUT/samples.csv"
builds() {
    ps -eo comm=,stat= | awk '$1 ~ /^(cargo|cc1plus|cc1|clang|clang\+\+|rustc|rust-lld|clippy-driver|ld.lld|collect2|gmake|ninja|cmake)$/ && $2 !~ /^[TZ]/ {n++} END {print n+0}'
}
quiet=0
until [ "$quiet" -ge 5 ]; do
    active=$(builds)
    echo "preflight $(date -Is) compilers $active"
    if [ "$active" -gt 0 ]; then quiet=0;else quiet=$((quiet+1));fi
    if [ "$SECONDS" -gt 490 ]; then echo "no isolated window";exit 3;fi
    if [ "$quiet" -lt 5 ];then sleep 4;fi
done
cat /proc/pressure/cpu
date -Is
taskset -c 20,22,24,26 python3 -P "$harness/measure.py" &
measure=$!
while kill -0 "$measure" 2>/dev/null;do
    active=$(builds)
    echo "$(date -Is),$active,$(head -1 /proc/pressure/cpu)" >> "$ROLLING_OUT/load.log"
    if [ "$active" -ne 0 ];then kill -TERM "$measure" || true; wait "$measure" || true;echo "compiler interference";exit 4;fi
    sleep 2
done
wait "$measure"
date -Is
python3 -P "$harness/summarize.py" "$ROLLING_OUT/samples.csv" > "$ROLLING_OUT/summary.csv"
cut -d, -f1-8 "$ROLLING_OUT/summary.csv"
PYTHONPATH="$harness:$PYTHONPATH" python3 -P "$report/phases.py" "$ROLLING_OUT/samples.csv" > "$ROLLING_OUT/phases.csv"
date -Is
