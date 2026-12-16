# 复现 POC

在仓库根目录，使用 Linux x86-64、Rust 1.95.0、CPython 3.13.18 以及仓库 benchmark 依赖。脚本要求 Bash 和可用的 CPU 20、22、24、26。以下代码块在同一会话内执行。所有实验产物写入 target。工作区不需要切换分支。

## 复算 CSV

[采样程序](../rolling-slab-lanes-20261214/measure.py)和[汇总程序](../rolling-slab-lanes-20261214/summarize.py)使用[上轮补丁](../rolling-family-20261216/harness.patch)和[本次计时补丁](threads.patch)。单线程限一个核，沿用仓库对串行进程 CPU 的 2.0 上限。增加对数值阶段与 Arrow 输出计时的采集，两侧共用[输入与参考](cases.py)。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
A="$root/stream-poc-20261217"
PREV="$root/rolling-family-20261216"
mkdir -p target
U=$(mktemp -d "$PWD/target/stream-poc.XXXXXX")
export harness="$U/replay" ROLLING_OUT="$U/run"
mkdir "$harness" "$ROLLING_OUT"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -d "$harness" -p1 < "$PREV/harness.patch"
patch -d "$harness" -p1 < "$A/threads.patch"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=4 JAX_PLATFORMS=cpu
export PYTHONPATH="$A:$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$A/samples.csv" | diff -u "$A/summary.csv" -
```

以下命令额外核对 704 条记录的输出指纹和交付批数，按正式样本复算水位线配对区间及两项分阶段中位耗时。计算时单位为毫秒。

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
assert len(samples) == 704 and len(controls) == 16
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

在固定的主干提交上分别应用[失败测试](tests.patch)和[完整实验实现](candidate.patch)。两份补丁独立应用，后者已经包括测试。失败记录保存在 [red.txt](red.txt)，其中排序测试的第一次失败来自两侧不同的预分配状态。修正夹具后仍保留计费断言，失败点是每个算子的 800 次通用分派。

```bash
sha=7e66cd67a2dcc288b10f3bffda5d16bd73486392
for arm in base red candidate; do
    mkdir "$U/$arm-src"
    git archive "$sha" | tar -x -C "$U/$arm-src"
done
patch -d "$U/red-src" -p1 < "$A/tests.patch"
patch -d "$U/candidate-src" -p1 < "$A/candidate.patch"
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
mkdir "$U/arms"
cp -r --reflink=never "$U/base" "$U/candidate" "$U/arms/"
export BASE_SITE="$U/arms/base" CANDIDATE_SITE="$U/arms/candidate"
```

## 正确性

基线加失败测试补丁的针对性运行预期四项断言失败。最终补丁的对应运行预期全部通过。Cargo 本地缓存完整时可以使用离线模式。

```bash
(
    cd "$U/red-src"
    if cargo test -p calc-flow --locked --lib --features benchmark-internals -- \
        kernel::pair_rows_tests::pair_rows_skip_generic_dispatch \
        kernel::rank_rows_tests::rank_and_quantile_reuse_sorted_windows_across_ticks \
        kernel::slab::periodic::tests::parallel_ > "$U/red.log" 2>&1; then
        exit 1
    fi
    grep -F '0 passed; 4 failed' "$U/red.log"
)
(
    cd "$U/candidate-src"
    cargo test -p calc-flow --locked --lib --features benchmark-internals -- \
        typed_rank_quantile_match_general_with_ties_and_invalid_rows typed_numeric_scans_preserve_exact_integer_ordering \
        kernel::pair_rows_tests:: kernel::rank_rows_tests:: kernel::extrema_rows_tests:: \
        kernel::slab:: state::table::core::periodic:: accumulate::tests:: \
        kernel::tests::batch_update_preserves kernel::tests::cloned_batch \
        kernel::tests::stream_update_copies kernel::entity_parallel_tests::capabilities:: \
        rolling::tests::execution_diagnostics:: rolling::tests::capability_parallel:: \
        rolling::tests::incremental_history:: ordered_rolling_history_budget_failure_restores \
        ordered_rolling_budget_failure_restores rolling_history_budget_failure_restores \
        native_rolling_checkpoint_restores rolling_scan_retains_history \
        operator::rolling::ordered_stream::tests::
    cargo fmt --all --check
    cargo clippy --locked -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
)
( export PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" TOKIO_WORKER_THREADS=2
python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py python/tests/test_rolling_numeric_contract.py \
  python/tests/test_symbolic_rolling_acceptance.py::test_duration_frames_execute_and_correlation_compiles_stream \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_stream_session.py::test_session_restores_indicator_with_unretained_required_column \
  python/tests/test_symbolic_rolling_acceptance.py::test_min_max_covariance_and_correlation_execute_with_reference_values \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch \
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
        taskset -c 20,22 python3 -P "$A/recovery.py" "$arm" > "$U/$arm-recovery.jsonl"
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

assert results("base") == results("candidate") and len(results("base")) == 8
PY
```

## 配对计时

[计时入口](../rolling-family-20261216/measure.sh)检查五次编译负载后启动子进程，每两秒再次检查。单个用例每轮预热一对，正式采集十对。每轮交替两侧顺序，第二轮反转。整个过程有预算限制，避免采样受其他构建影响。

```bash
timeout -k 10 450 bash "$PREV/measure.sh" > "$ROLLING_OUT/measurement.txt" 2>&1
cat "$ROLLING_OUT/summary.csv"
```

## Kafka 安装包中断

[本地夹具](check_download.py)读取仓库安装函数，以环回 HTTP 服务替代下载源，将每次连接限制改为 250 毫秒。使用含 9 KiB 伪随机数据的 gzip 压缩归档。预期基线安装失败，补丁通过中断恢复、服务器忽略 Range、摘要错误和正常下载。安装包不包含 Kafka 本身。

```bash
installer=benchmarks/connectors/install-scheduled-tools.sh
if python3 -P "$A/check_download.py" "$installer" > "$U/download-red.log" 2>&1; then
    exit 1
fi
grep -F 'offsets [0, 0, 0, 0] published False' "$U/download-red.log"
patch -d "$U/candidate-src" -p1 < "$A/download.patch"
python3 -P "$A/check_download.py" "$U/candidate-src/$installer"
```
