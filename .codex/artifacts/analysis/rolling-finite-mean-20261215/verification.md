# 验证与复现

主干 c77ce7c24bc9972e4dee80c44cd770d6da20f92c 和候选 13c6b19fde34c8c0d6f5e4161b0e9eb76fdf1265 共用同一 Cargo.lock。按[安装与恢复验证步骤](../rolling-slab-lanes-20261214/verification.md#复现测量)构建原生扩展，执行 recovery.py 和 fallback.py。原始 measure.py 和 summarize.py 需要另行应用两份补丁。

## 配对复算

按[脚本准备步骤](../rolling-order-proof-20261214/lag-checks/verification.md)建立临时目录并应用 dispatch.patch 和 residency.patch。保留其中两份补丁的原始路径。复测时 BASE_INSTALL 和 PR_INSTALL 对应本阶段的主干与候选。复算已提交样本时，在应用两份补丁并导出 PYTHONPATH 后运行下列命令。

```bash
report="$PWD/.codex/artifacts/analysis/rolling-finite-mean-20261215"
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
python3 -P - "$report/samples.csv" <<'PY'
import csv
import itertools
import statistics
import sys

from scripts.benchmark_suite.report import paired_round

with open(sys.argv[1]) as source:
    samples = list(csv.DictReader(source))
for case, group in itertools.groupby(samples, lambda row: (row["case"], row["threads"])):
    measured = [row for row in group if int(row["pair"])]
    base, candidate = [
        [int(row["wm_us"]) for row in measured if row["arm"] == arm]
        for arm in ["base", "candidate"]
    ]
    print(case, statistics.median(base), statistics.median(candidate))
    for i in (0, 10):
        print(paired_round(base[i:i + 10], candidate[i:i + 10]))
PY
```

## 定向验证

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  accumulate::tests:: state::table::core::mean::tests:: \
  operator::rolling::kernel::slab::tests::mean_lanes:: operator::rolling::ordered_stream:: \
  checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary
cargo clippy --locked --offline -p calc-flow --lib --profile test \
  --features benchmark-internals -- -D warnings
```

Python 用[上阶段的六项定向测试](../rolling-order-proof-20261214/verification.md#定向验证)，将 CANDIDATE_SITE 设为本阶段候选路径。

## 构建标识

候选 release 构建用时 255 秒，与本地定向 Rust 测试和 Clippy 编译并行。正式采样时这些编译都已结束。Clippy 指出测试中的 FromIterator 调用风格问题，后续 d3eaaf6c 只修改该测试的收集写法。用于测量的原生库 SHA-256 如下。

```text
ae9f84dc    b66e989fdffdf57e4bc5e86306a4bb308d675456c4c791ee653a926670b1d2fb
13c6b19f    4b0f6d44bbafbd5fd5b3e26cd18308493b4c91d4fef7c747216ecbc6d91b0b36
```

CPU 配对区间沿用水位线重算命令，将 int(row["wm_us"]) 替换为 float(row["cpu_seconds"]) * 1_000_000。两轮 4T 端到端中位数可将该表达式替换为 float(row["seconds"]) * 1000，再分别取 base 和 candidate 的前后十项中位数。

定向 Rust 测试通过 27 项，Python 测试通过 6 项。Clippy 修正后再次检查通过，并单独复验 finite_mean_lanes_skip_generic_updates_between_rebuilds。最终文档补充了快速更新成功时已完成该行处理的约定。格式、Schema 漂移、报告链接与空白检查通过。
