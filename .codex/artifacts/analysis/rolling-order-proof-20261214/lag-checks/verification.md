# 排序验证修正版复现

在 38e21e136c7a4a1d85d4fa34da6b292fa964bea2 和修正后的实现上使用[与首版相同的环境](../verification.md)。基线沿用 3b11c63c 的原生扩展，已核对两个提交的 crates、python、Cargo.toml、Cargo.lock、scripts、benchmarks 完全相同。候选和基线分别按[构建方法](../../rolling-slab-lanes-20261214/verification.md#复现测量)构建。安装目录应各自含有 calc_flow/_native.so。

以下重算端到端统计。两份补丁分别是前一阶段沿用的分派校验和本轮增加的内存观测。前者要求基线与候选的实际并行行数和通道数都符合计划，后者只在计时外读取 Linux 进程状态。

```bash
old="$PWD/.codex/artifacts/analysis/rolling-slab-lanes-20261214"
report="$PWD/.codex/artifacts/analysis/rolling-order-proof-20261214/lag-checks"
mkdir -p target
harness=$(mktemp -d "$PWD/target/lag-harness.XXXXXX")
cp "$old/measure.py" "$old/summarize.py" "$harness/"
patch -s -d "$harness" -p1 < "$report/../../rolling-mean-buffers-20261214/dispatch.patch"
patch -s -d "$harness" -p1 < "$report/residency.patch"
export PYTHONPATH="$PWD:$harness${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
```

按[首版的回调重算命令](../verification.md)在以上同一 shell 中运行可得到数据回调区间。以下为独立重采的命令。设置 BASE_INSTALL 和 PR_INSTALL 指向两版的安装目录。需使用相同 CPU 编号与拓扑，CPU 20、22、24、26 分属四个核，限两核时只使用前两个。

```bash
export BASE_SITE="$harness/lag-a" CANDIDATE_SITE="$harness/lag-b"
cp -r --reflink=never "$BASE_INSTALL" "$BASE_SITE"
cp -r --reflink=never "$PR_INSTALL" "$CANDIDATE_SITE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu ROLLING_OUT="$harness"
timeout --kill-after=10s 600s taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
python3 -P "$harness/summarize.py" "$harness/samples.csv"
```

本轮实现为 9a1bf4c2b4c293473fdcdcc1dee4393bbc2721a9。先前布尔位运算写法未通过 Clippy，已改为固定数组比较。原生库构建用时 204 秒。两份 SHA-256 如下。

```text
3b11c63c    4867153ae11cbfe76a63b332cffcef437a762e855bee89c07c8ddb175466cff2
9a1bf4c2    b25ae2175374dfdc5788d458992f01c0fad5298afd2d55eba9fd0b88dd354413
```

[首版记录](../verification.md)所列定向命令通过 64 项 Rust 测试和 6 项 Python 测试。热键回退、双均线差与取消后恢复的 JSON 结果均与主干逐字节相同。Clippy、格式、Schema 漂移和空白检查通过。
