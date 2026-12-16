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
A="$PWD/.codex/artifacts/analysis/rolling-row-kernels-20261217"
poc_path=.codex/artifacts/analysis/stream-poc-20261217
root="$PWD/.codex/artifacts/analysis"
export PREV="$root/rolling-family-20261216"
export harness="$U/replay" ROLLING_OUT="$U/run"
mkdir -p "$harness" "$ROLLING_OUT" "$U/arms"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -d "$harness" -p1 < "$PREV/harness.patch"
git show "$poc:$poc_path/threads.patch" | patch -d "$harness" -p1
for file in cases.py recovery.py; do
    git show "$poc:$poc_path/$file" | sed -E '/^ +"(variance20|ma20|multi)-/d' > "$harness/$file"
done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 JAX_PLATFORMS=cpu
export PYTHONPATH="$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$A/samples.csv" | diff -u "$A/summary.csv" -
```

以下命令额外核对 352 条记录的输出指纹和交付批数，按正式样本复算水位线配对区间及两项分阶段中位耗时。计算时单位为毫秒。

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
assert len(samples) == 352 and len(controls) == 8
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
    typed_rank_quantile_match_general_with_ties_and_invalid_rows typed_numeric_scans_preserve_exact_integer_ordering \
    kernel::pair_rows_tests:: kernel::rank_rows_tests:: kernel::extrema_rows_tests:: \
    accumulate::tests:: kernel::tests::batch_update_preserves kernel::tests::cloned_batch \
    kernel::tests::stream_update_copies kernel::entity_parallel_tests::capabilities:: \
    rolling::tests::execution_diagnostics:: rolling::tests::incremental_history:: \
    ordered_rolling_history_budget_failure_restores ordered_rolling_budget_failure_restores \
    rolling_history_budget_failure_restores native_rolling_checkpoint_restores rolling_scan_retains_history
    cargo fmt --all --check
    cargo clippy --locked -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
)
( export PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" TOKIO_WORKER_THREADS=2
python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py python/tests/test_rolling_numeric_contract.py \
  python/tests/test_symbolic_rolling_acceptance.py::test_duration_frames_execute_and_correlation_compiles_stream \
  python/tests/test_symbolic_rolling_acceptance.py::test_min_max_covariance_and_correlation_execute_with_reference_values \
  python/tests/test_symbolic_rolling_acceptance.py::test_aggregate_stream_matches_batch_across_segmentation \
  python/tests/test_symbolic_rolling_acceptance.py::test_aggregate_inf_stream_matches_batch_across_segmentation \
  python/tests/test_symbolic_finance_reference.py::test_rolling_order_unique_and_decay_match_reference \
  python/tests/test_symbolic_finance_reference.py::test_rolling_order_treats_signed_zeros_as_equal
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

assert results("base") == results("candidate") and len(results("base")) == 4
PY
```

## 配对计时

[计时入口](../rolling-family-20261216/measure.sh)检查五次编译负载后启动子进程，每两秒再次检查。单个用例每轮预热一对，正式采集十对。每轮交替两侧顺序，第二轮反转。整个过程有预算限制，避免采样受其他构建影响。

```bash
timeout -k 5 230 bash "$PREV/measure.sh" > "$ROLLING_OUT/measurement.txt" 2>&1
cat "$ROLLING_OUT/summary.csv"
```

## 内存分解

按[前次内存诊断](../rolling-coverage-20261216/rss.py)采集每个进程的映射。以下代码在前述会话中执行。结果位于 target 下本次实验目录的 mem/rss.csv。Linux 内核的高水位和映射统计来自不同接口。

```bash
export A root TOKIO_WORKER_THREADS=2
timeout -k 3 45 bash <<'MEMORY'
set -eo pipefail
export TOKIO_WORKER_THREADS=2
mkdir "$U/mem"
sed 's/all_true20-2/correlation20-2/' "$root/rolling-coverage-20261216/rss.py" > "$U/mem/rss.py"
for i in 1 2 3 4; do
    if (( i % 2 )); then arms='base candidate'; else arms='candidate base'; fi
    for arm in $arms; do
        site="${arm^^}_SITE"
        PYTHONPATH="${!site}:$PYTHONPATH" taskset -c 20,22 python3 -P "$U/mem/rss.py" \
            "$arm" "$i" "$U/mem/$i-$arm.csv" > "$U/mem/$i-$arm.jsonl"
    done
done
python3 -P - "$U/mem" "$A/control.jsonl" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path
from cases import verify_dispatch

path = Path(sys.argv[1])
case = "correlation20-2"
ref = next(x for x in map(json.loads, Path(sys.argv[2]).read_text().splitlines()) if x["case"] == case)
stages = ["imports", "fixture", "warmup", "end"]
rows = []
for i in range(1, 5):
    for arm in ["base", "candidate"]:
        requests = path / f"{i}-{arm}.jsonl"
        samples = list(map(json.loads, requests.read_text().splitlines()))
        assert len(samples) == 11
        for x in samples:
            verify_dispatch(case, arm, x)
            assert x["passed"] and x["digest"] == ref["digest"]
        with (path / f"{i}-{arm}.csv").open() as stream:
            records = list(csv.DictReader(stream))
            assert [r["stage"] for r in records] == stages
            rows.extend(records)
with (path / "rss.csv").open("w") as stream:
    writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
for stage in stages:
    for arm in ["base", "candidate"]:
        data = [r for r in rows if r["stage"] == stage and r["arm"] == arm]
        print(stage, arm, {k: round(statistics.median(int(r[k]) for r in data) / 1024, 3)
                           for k in data[0] if k not in ("stage", "arm", "pair")})
PY
MEMORY
```
