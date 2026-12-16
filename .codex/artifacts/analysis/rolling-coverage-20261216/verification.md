# 复现步骤

Linux x86-64，Intel Core i9-13900HX，Rust 1.95.0，CPython 3.13.18。以下各段依次在同一个 Bash 会话中执行。

## 复算报告

在含本报告的仓库根目录用装有 benchmark 依赖的 Python 执行。复用已有的 [Rolling 采样脚本](../rolling-slab-lanes-20261214/measure.py)、[汇总脚本](../rolling-slab-lanes-20261214/summarize.py)及[上轮补丁](../rolling-family-20261216/harness.patch)，本轮的[用例定义](cases.py)同时约束两侧派发。单独复算原始记录无需构建扩展。

```bash
set -eo pipefail
root="$PWD/.codex/artifacts/analysis"
family="$root/rolling-family-20261216"
report="$root/rolling-coverage-20261216"
mkdir -p target
work=$(mktemp -d "$PWD/target/rolling-coverage.XXXXXX")
export harness="$work/replay" ROLLING_OUT="$work/results"
mkdir "$harness" "$ROLLING_OUT"
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -d "$harness" -p1 < "$family/harness.patch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu
export PYTHONPATH="$report:$harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
for name in main initial/main release-main release-new initial/release-new final/main final/release-new; do
    result="$report/$name"
    release=0
    if [[ "$name" == *release-* ]]; then release=1; fi
    ROLLING_COMPARE_RELEASE=$release python3 -P "$harness/summarize.py" "$result/samples.csv" | diff -u "$result/summary.csv" -
done
python3 -P - "$report" <<'PY'
import csv
import json
import statistics
import sys
from itertools import groupby
from pathlib import Path

from scripts.benchmark_suite.report import _paired_verdict, paired_round

root = Path(sys.argv[1])
control = {x["case"]: x for x in map(json.loads, (root / "control.jsonl").read_text().splitlines())}
for name in ["main", "release-main", "release-new", "initial/main", "initial/release-new", "final/main", "final/release-new"]:
    with (root / name / "samples.csv").open() as f:
        for case, group in groupby(csv.DictReader(f), key=lambda x: x["case"]):
            data = list(group)
            assert {x["digest"] for x in data} == {control[case]["digest"]}
            arms = [[x for x in data if x["arm"] == arm and int(x["pair"])] for arm in ("base", "candidate")]
            medians = [statistics.median(int(x["wm_us"]) for x in arm) / 1000 for arm in arms]
            intervals = [
                paired_round(*[[int(x["wm_us"]) / 1000 for x in arm if x["round"] == r] for arm in arms])
                for r in ("1", "2")
            ]
            print(name, case, medians, intervals, _paired_verdict(intervals))

for name in ["recovery.jsonl", "initial/recovery.jsonl", "final/recovery.jsonl"]:
    data = list(map(json.loads, (root / name).read_text().splitlines()))
    fields = ("case", "rows", "lanes_per_batch", "digest", "max_error")
    base, candidate = [
        [tuple(x[k] for k in fields) for x in data if x["arm"] == arm]
        for arm in ("base", "candidate")
    ]
    assert base == candidate and len(base) == 10
PY
```

## 构建两侧扩展

```bash
export CARGO_TARGET_DIR="$work/build"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8
export BASE_SITE="$work/base" CANDIDATE_SITE="$work/candidate"
build_rolling_extension() {
    local site="$1" sha="$2"
    mkdir "$site" "$site-src"
    git archive "$sha" | tar -x -C "$site-src"
    (
        cd "$site-src"
        touch crates/calc-flow/src/lib.rs crates/calc-flow-python/src/lib.rs
        cargo build --locked --release -p calc-flow-python -p calc-flow \
            --features calc-flow/benchmark-internals --lib
        grep -F "$PWD/crates/calc-flow/src/lib.rs" "$CARGO_TARGET_DIR/release/libcalc_flow_python.d" >/dev/null
        cp -r python/calc_flow "$site/"
        cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$site/calc_flow/_native.so"
    )
}
build_rolling_extension "$work/release" e407f74fb936afa341a5737b931a22090e313d32
build_rolling_extension "$BASE_SITE" 4a0104a6221a2e1b9211e045dc009c493f0cd32e
build_rolling_extension "$CANDIDATE_SITE" 99ac529a8a4aa0ea091e3a61b31c4508e94d1924
```

三次测量使用独立复制的扩展。复现首版、第二版时分别用 816e0979f8d214775a81547b70ecade4907c0591、f8b984a61fa0311bd7318c69ed80439fe07d425b 替换上面的最终候选。实际 A 为同树的 #975 扩展。构建目录和工具链等会影响二进制摘要。

## 定向验证

[首版红灯记录](red.txt)和[第二版红灯记录](red2.txt)分别记录修改前的通用分派次数和可以避免的历史写入、逐行访问。[通过记录](tests.txt)包含定向测试和 Clippy。[最终修订](final/tests.txt)沿用同样的命令。离线缓存不全的环境可去掉 Cargo 的离线参数。

```bash
cargo test -p calc-flow --locked --offline --lib --features benchmark-internals -- \
    kernel::extrema_rows_tests:: kernel::signed_rows_tests:: kernel::slab:: \
    state::table::core::periodic:: state::table::page_tests:: accumulate::tests:: \
    kernel::tests::batch_update_preserves kernel::tests::cloned_batch \
    kernel::tests::stream_update_copies kernel::entity_parallel_tests::capabilities:: \
    rolling::tests::execution_diagnostics:: rolling::tests::capability_parallel:: \
    rolling::tests::incremental_history:: ordered_rolling_history_budget_failure_restores \
    ordered_rolling_budget_failure_restores rolling_history_budget_failure_restores \
    native_rolling_checkpoint_restores rolling_scan_retains_history \
    operator::rolling::ordered_stream::tests:: rolling::kernel::tests::extrema
cargo clippy --locked --offline -p calc-flow --lib --profile test --features benchmark-internals -- -D warnings
PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" TOKIO_WORKER_THREADS=2 python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py python/tests/test_rolling_numeric_contract.py \
  python/tests/test_native_table_indicators.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_stream_session.py::test_session_restores_indicator_with_unretained_required_column \
  python/tests/test_symbolic_rolling_acceptance.py::test_min_max_covariance_and_correlation_execute_with_reference_values \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch \
  python/tests/test_symbolic_rolling_acceptance.py::test_aggregate_stream_matches_batch_across_segmentation \
  python/tests/test_symbolic_rolling_acceptance.py::test_aggregate_inf_stream_matches_batch_across_segmentation \
  python/tests/test_symbolic_finance_reference.py::test_rolling_order_unique_and_decay_match_reference \
  python/tests/test_symbolic_finance_reference.py::test_rolling_order_treats_signed_zeros_as_equal
```

[单线程对照](../rolling-family-20261216/control.py)和[两线程恢复](recovery.py)均使用本轮用例。恢复的非终止检查点编号可变。比较两侧的行数、结果指纹、通道数和数值误差。

```bash
for arm in base candidate; do
    site="${arm^^}_SITE"
    PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=1 \
        taskset -c 20 python3 -P "$family/control.py" "$arm" > "$work/$arm.jsonl"
    PYTHONPATH="${!site}:$PYTHONPATH" TOKIO_WORKER_THREADS=2 \
        taskset -c 20,22 python3 -P "$report/recovery.py" "$arm" > "$work/$arm-recovery.jsonl"
done
diff -u "$work/base.jsonl" "$work/candidate.jsonl"
```

## 计时

复用[配对入口](../rolling-family-20261216/measure.sh)。机器需要 Linux 和四个可用的独立物理核心 20、22、24、26。预检连续五次无编译，再每两秒检查一次。复现首版时将循环清单写成 `main release-main release-new`。首版已执行共用的 release-main 对照，第二版及最终修订仅需 main 和 release-new。前两版本的两种超时分别为 260 秒和 110 秒。

```bash
mkdir "$work/arms"
cp -r --reflink=never "$BASE_SITE" "$work/arms/main"
cp -r --reflink=never "$CANDIDATE_SITE" "$work/arms/new"
cp -r --reflink=never "$work/release" "$work/arms/release"
export BASE_SITE="$work/arms/main" CANDIDATE_SITE="$work/arms/new"
for comparison in main release-new;do
    export ROLLING_OUT="$work/run/$comparison"
    mkdir -p "$ROLLING_OUT"
    seconds=180
    if [ "$comparison" != main ];then
        export ROLLING_COMPARE_RELEASE=1 BASE_SITE="$work/arms/release" CANDIDATE_SITE="$work/arms/${comparison#release-}"
        seconds=70
    fi
    timeout -k 10 "$seconds" bash "$family/measure.sh" >"$ROLLING_OUT/measurement.txt" 2>&1 || { tail -26 "$ROLLING_OUT/measurement.txt";exit 1; }
    tail -14 "$ROLLING_OUT/measurement.txt"
done
```

## #975 进程内存诊断

另建两个安装目录，分别使用 847f6f2dfc5671222fa1adcac8793aa0537f0bc1 和 4a0104a6221a2e1b9211e045dc009c493f0cd32e。按本次[内存分析](memory.md)单独记录，输出为每个阶段各一条。原文件组交替顺序运行四对，保留原始二进制。缓存对照仅操作临时目录中的私有副本。

```bash
build_rolling_extension "$work/before" 847f6f2dfc5671222fa1adcac8793aa0537f0bc1
export U="$work" A="$report" U8="$work/before-parent" U9="$work/after-parent"
mkdir "$U8" "$U9" "$U/mem"
ln -s "$work/before" "$U8/base"
ln -s "$work/base" "$U9/site"
export A9="$root/rolling-boolean-20261216"
export BASE_SITE="$U8/base" CANDIDATE_SITE="$U9/site"
export PYTHONPATH="$A9:$harness:$PWD:$PYTHONPATH" TOKIO_WORKER_THREADS=2 ROLLING_OUT="$U/mem"
sha256sum "$BASE_SITE/calc_flow/_native.so" "$CANDIDATE_SITE/calc_flow/_native.so" |cut -d' ' -f1
for i in 1 2 3 4;do
  if ((i%2));then arms='base candidate';else arms='candidate base';fi
  for arm in $arms;do
    site="${arm^^}_SITE"
    PYTHONPATH="${!site}:$PYTHONPATH" taskset -c 20,22 python3 -P "$A/rss.py" "$arm" "$i" "$U/mem/$i-$arm.csv" > "$U/mem/$i-$arm.jsonl"
  done
done
for arm in base candidate; do
  if test "$arm" = base;then src="$U8/base";else src="$U9/site";fi
  for i in 1 2;do
    if [ "$i" = 1 ];then modes="cached cold";else modes="cold cached";fi
    for mode in $modes;do
      site=$(mktemp -d "$U/mem/variant.XXXXXX")
      cp -r --reflink=never "$src/calc_flow" "$site/"
      python3 -P - "$site/calc_flow/_native.so" "$mode" <<'PY'
import hashlib, os, sys
with open(sys.argv[1], 'rb') as f:
    print(sys.argv[2],hashlib.file_digest(f,'sha256').hexdigest())
    os.fsync(f.fileno())
    if sys.argv[2] == 'cold':
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
PY
      BASE_SITE="$site" CANDIDATE_SITE="$site" PYTHONPATH="$site:$PYTHONPATH" taskset -c 20,22 python3 -P "$A/rss.py" "$arm" "$i" "$U/mem/$i-$arm-$mode.csv" > "$U/mem/$i-$arm-$mode.jsonl"
      rm -r -- "$site/calc_flow"; rmdir "$site"
    done
  done
done
```

## 第二版及最终候选的内存分解

在各自的工作目录中复用计时副本和 #975 的双线程 `all_true20` 工作负载。仅采集内存，不重复计时判定。

```bash
export BASE_SITE="$work/arms/main" CANDIDATE_SITE="$work/arms/new"
export ROLLING_OUT="$work/mem2"
mkdir "$ROLLING_OUT"
sha256sum "$BASE_SITE/calc_flow/_native.so" "$CANDIDATE_SITE/calc_flow/_native.so" |cut -d' ' -f1
for i in 1 2 3 4;do
  if ((i%2));then arms='base candidate';else arms='candidate base';fi
  for arm in $arms;do
    site="${arm^^}_SITE"
    PYTHONPATH="${!site}:$PYTHONPATH" taskset -c 20,22 python3 -P "$A/rss.py" "$arm" "$i" "$U/mem2/$i-$arm.csv" > "$U/mem2/$i-$arm.jsonl"
  done
done
```
