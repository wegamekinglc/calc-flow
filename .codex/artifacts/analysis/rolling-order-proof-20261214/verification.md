# 验证与复现

基线为 38e21e136c7a4a1d85d4fa34da6b292fa964bea2，沿用 3b11c63c3038e9ab3deae6a962f5f998f9b90eb1 的原生库。两个提交的 crates、python、Cargo.lock、Cargo.toml、benchmarks 和 scripts 均相同。候选为 aa3977c9423104da61b5e6429e0d1388b9e86cd1。后续 4ed01d6a 只补充测试。release 构建耗时 177 秒，使用与[前一阶段](../rolling-mean-buffers-20261214/verification.md)相同的编译设置、机器和 Python 环境。原生扩展 SHA-256 如下。

```text
3b11c63c    4867153ae11cbfe76a63b332cffcef437a762e855bee89c07c8ddb175466cff2
aa3977c9    fef103be3ef7d09c4135e5dc8beb1b9f433b6f145ed25c0a0f4d5b24ca2efa66
```

## 重算计时和资源

在仓库根目录的基准环境执行以下命令。使用[原测量入口](../rolling-slab-lanes-20261214/measure.py)和[既有分派断言补丁](../rolling-mean-buffers-20261214/dispatch.patch)。如需重采，先在两个版本上分别构建扩展，再按前一阶段的重新采集步骤运行，替换 BASE_SITE 和 CANDIDATE_SITE 为相应目录。计时、分派和正确性规则均保持不变。

```bash
old="$PWD/.codex/artifacts/analysis/rolling-slab-lanes-20261214"
report="$PWD/.codex/artifacts/analysis/rolling-order-proof-20261214"
mkdir -p target
harness=$(mktemp -d "$PWD/target/order-harness.XXXXXX")
cp "$old/measure.py" "$old/summarize.py" "$harness/"
patch -s -d "$harness" -p1 < "$report/../rolling-mean-buffers-20261214/dispatch.patch"
export PYTHONPATH="$PWD:$harness${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
```

以下只重算数据回调的事后诊断。按原样本顺序在每轮内配对。

```bash
python3 -P - "$report/samples.csv" <<'PY'
import csv
import itertools
import statistics
import sys
from scripts.benchmark_suite.report import paired_round

with open(sys.argv[1]) as f:
    samples = list(csv.DictReader(f))
for case, group in itertools.groupby(samples, lambda r: (r["case"], r["threads"])):
    rows = [r for r in group if int(r["pair"])]
    arms = [
        [int(r["operator_us"]) - int(r["wm_us"]) for r in rows if r["arm"] == arm]
        for arm in ("base", "candidate")
    ]
    left, right = arms
    print(case, statistics.median(left), statistics.median(right))
    for start in (0, 10):
        print(paired_round(left[start:start+10], right[start:start+10]))
PY
```

## 定向验证

以下 Rust 测试通过 62 项，涵盖与 Arrow 行编码的对照、对齐和非对齐输入、跨批边界、状态恢复和分派。

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  operator::rolling::kernel::tests:: operator::rolling::kernel::slab::tests::mean_lanes:: \
  operator::rolling::ordered_stream:: checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary
cargo clippy --locked --offline -p calc-flow --lib --profile test \
  --features benchmark-internals -- -D warnings
TOKIO_WORKER_THREADS=2 PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" \
  python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_default_ordered_watermark_keeps_latest_timestamp_open
```

Python 测试通过 6 项。检查点恢复与回退对照独立执行。

4ed01d6a 补充了键周期本身含重复或降序键的情况。单独复验 periodic_stream_order_preserves_first_violation_and_ties 通过。定向 Clippy、Rust 格式、Schema 漂移和空白检查均通过。
