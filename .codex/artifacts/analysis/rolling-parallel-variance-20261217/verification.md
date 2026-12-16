# 复现正式验证

在仓库根目录，使用 Linux x86-64、Rust 1.95.0、CPython 3.13.18 以及仓库 benchmark 依赖。脚本要求 Bash 和可用的 CPU 20、22、24、26。以下代码块在同一会话内执行。所有实验产物写入 target。工作区不需要切换分支。

## 复算 CSV

[采样程序](../rolling-slab-lanes-20261214/measure.py)和[汇总程序](../rolling-slab-lanes-20261214/summarize.py)使用[上轮补丁](../rolling-family-20261216/harness.patch)和[POC 计时补丁](https://github.com/wegamekinglc/calc-flow/blob/9eef1bdc106f607e302dcf0def72758f7935fbf0/.codex/artifacts/analysis/stream-poc-20261217/threads.patch)。单线程限一个核，沿用仓库对串行进程 CPU 的 2.0 上限。增加对数值阶段与 Arrow 输出计时的采集，使用同一份 [POC 输入与参考](https://github.com/wegamekinglc/calc-flow/blob/9eef1bdc106f607e302dcf0def72758f7935fbf0/.codex/artifacts/analysis/stream-poc-20261217/cases.py)，只筛选下面的场景。

```bash
set -eo pipefail
poc=9eef1bdc106f607e302dcf0def72758f7935fbf0
if ! git cat-file -e "$poc^{commit}" 2>/dev/null; then
    git fetch origin refs/pull/979/head
fi
mkdir -p target
U=$(mktemp -d "$PWD/target/replay.XXXXXX")
export U
A="$PWD/.codex/artifacts/analysis/rolling-parallel-variance-20261217"
poc_path=.codex/artifacts/analysis/stream-poc-20261217
root="$PWD/.codex/artifacts/analysis"
export PREV="$root/rolling-family-20261216"
export harness="$U/replay" ROLLING_OUT="$U/run"
mkdir -p "$harness" "$ROLLING_OUT" "$U/arms"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -d "$harness" -p1 < "$PREV/harness.patch"
git show "$poc:$poc_path/threads.patch" | patch -d "$harness" -p1
for file in cases.py recovery.py; do
    git show "$poc:$poc_path/$file" | sed -E '/^ +"(rank20|quantile20|correlation20|covariance20|multi)-/d' > "$harness/$file"
done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 JAX_PLATFORMS=cpu
export PYTHONPATH="$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$A/samples.csv" | diff -u "$A/summary.csv" -
```

以下命令额外核对 220 条记录的输出指纹和交付批数，按正式样本复算水位线配对区间及两项分阶段中位耗时。计算时单位为毫秒。

```bash
python3 -P - "$A" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path
from scripts.benchmark_suite.report import paired_round, _paired_verdict

path = Path(sys.argv[1])
controls = {
    item["case"]: item
    for item in map(json.loads, (path / "control.jsonl").read_text().splitlines())
}
with (path / "samples.csv").open() as stream:
    samples = list(csv.DictReader(stream))
assert len(samples) == 220 and len(controls) == 5
for name, expected in controls.items():
    group = [item for item in samples if item["case"] == name]
    assert len(group) == 44
    assert {item["digest"] for item in group} == {expected["digest"]}
    assert {int(item["batches"]) for item in group} == {expected["batches"]}
    rows = [item for item in group if int(item["pair"])]
    arms = ["base", "candidate"]
    intervals = [
        paired_round(*[
            [int(v["wm_us"]) / 1000 for v in rows if v["arm"] == arm and int(v["round"]) == rnd]
            for arm in arms
        ])
        for rnd in [1, 2]
    ]
    print(name, _paired_verdict(intervals), intervals)
    for field, scale in [("wm_us", 1000), ("numeric_ns", 1e6), ("arrow_ns", 1e6)]:
        print(field, [
            statistics.median(int(v[field]) / scale for v in rows if v["arm"] == arm)
            for arm in arms
        ])
PY
```

## 基线和实验版

在本 PR 的最终提交上执行。构建使用相同依赖和设置，系统分配器保持不变。

```bash
for arm in base candidate; do
    mkdir "$U/$arm-src"
    sha=34dd5558cedb4935454285ad1129e7bc148824a5
    if [[ $arm == candidate ]]; then sha=$(git rev-parse HEAD); fi
    git archive "$sha" | tar -x -C "$U/$arm-src"
done
export CARGO_BUILD_JOBS=8 CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_TARGET_DIR="$U/build"
export CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0
for arm in base candidate; do
    mkdir "$U/$arm"
    (
        cd "$U/$arm-src"
        touch crates/calc-flow/src/lib.rs crates/calc-flow-python/src/lib.rs
        cargo build --locked --release -p calc-flow-python -p calc-flow --features calc-flow/benchmark-internals --lib
        grep -F "$PWD/crates/calc-flow/src/lib.rs" "$CARGO_TARGET_DIR/release/libcalc_flow_python.d" >/dev/null
        cp -r python/calc_flow "$U/$arm/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$U/$arm/calc_flow/_native.so"
    )
done
cp -r --reflink=never "$U/base" "$U/candidate" "$U/arms/"
export BASE_SITE="$U/arms/base" CANDIDATE_SITE="$U/arms/candidate"
```

## 正确性

[先行失败记录](red.txt)摘自 [POC 测试](https://github.com/wegamekinglc/calc-flow/blob/9eef1bdc106f607e302dcf0def72758f7935fbf0/.codex/artifacts/analysis/stream-poc-20261217/red.txt)。此后主干的 Rust 源码未变。以下为本分支的定向命令。

```bash
(
    cd "$U/candidate-src"
    cargo test -p calc-flow --locked --lib --features benchmark-internals -- \
    kernel::slab:: state::table::core::periodic:: accumulate::tests:: \
    kernel::entity_parallel_tests::capabilities:: rolling::tests::execution_diagnostics:: \
    rolling::tests::capability_parallel:: rolling::tests::incremental_history:: \
    native_rolling_checkpoint_restores operator::rolling::ordered_stream::tests::
    cargo fmt --all --check
    cargo clippy --locked -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
)
( export PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" TOKIO_WORKER_THREADS=2
python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py python/tests/test_rolling_numeric_contract.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_stream_session.py::test_session_restores_indicator_with_unretained_required_column \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch \
  python/tests/test_symbolic_rolling_acceptance.py::test_aggregate_stream_matches_batch_across_segmentation \
  python/tests/test_symbolic_rolling_acceptance.py::test_aggregate_inf_stream_matches_batch_across_segmentation
)
for arm in base candidate; do
    site="${arm^^}_SITE"
    PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=1 \
        taskset -c 20 python3 -P "$PREV/control.py" "$arm" > "$U/$arm-control.jsonl"
    PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=2 \
        taskset -c 20,22 python3 -P "$harness/recovery.py" "$arm" > "$U/$arm-recovery.jsonl"
done
diff -u "$U/base-control.jsonl" "$U/candidate-control.jsonl"
python3 -P - "$U" <<'PY'
from pathlib import Path
import json
import sys

def results(arm):
    records = Path(sys.argv[1], f"{arm}-recovery.jsonl").read_text().splitlines()
    fields = ("case", "rows", "digest", "max_error", "lanes_per_batch")
    return [tuple(item[key] for key in fields) for item in map(json.loads, records)]

assert results("base") == results("candidate") and len(results("base")) == 3
PY
```

## 配对计时

[计时入口](../rolling-family-20261216/measure.sh)检查五次编译负载后启动子进程，每两秒再次检查。单个用例每轮预热一对，正式采集十对。每轮交替两侧顺序，第二轮反转。整个过程有预算限制，避免采样受其他构建影响。

```bash
timeout -k 5 230 bash "$PREV/measure.sh" > "$ROLLING_OUT/measurement.txt" 2>&1
cat "$ROLLING_OUT/summary.csv"
```
