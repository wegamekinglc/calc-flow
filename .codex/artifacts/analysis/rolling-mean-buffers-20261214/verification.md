# 复核与重放

主干 21f1aa49a8fb939c10ad04c957c6d8ee8eae78cd 和 2cf7e25bc0c89605ced985b50418dd34f38bb929 的 Git 树均为 ec06274f972443247d45980db41fb740b8cdab94。基线复用后者的 release 扩展。候选为 00e8b973eb131d746e93ad89d9bc1d19919c5359。按[原测试记录](../rolling-slab-lanes-20261214/verification.md#复现测量)在各自检出目录构建，使用相同 Cargo.lock、Rust 1.95.0、CPython 3.13.18、PyArrow 24.0.0 和 NumPy 2.5.5。测试机为 WSL2 Linux 和 Intel Core i9-13900HX，CPU 20、22、24、26 对应四个不同的核。

在候选检出根目录使用原报告的 measure.py 和 summarize.py。[补丁](dispatch.patch)仅更改两处并行断言，让基线和候选接受相同检查。使用以下命令可从已保存的样本重算所有统计量。

```bash
old="$PWD/.codex/artifacts/analysis/rolling-slab-lanes-20261214"
report="$PWD/.codex/artifacts/analysis/rolling-mean-buffers-20261214"
mkdir -p target
harness=$(mktemp -d "$PWD/target/mean-harness.XXXXXX")
cp "$old/measure.py" "$old/summarize.py" "$harness/"
patch -s -d "$harness" -p1 < "$report/dispatch.patch"
export PYTHONPATH="$PWD:$harness${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
```

如需重新采集，在同一 shell 中设置 BASE_SITE 和 CANDIDATE_SITE 指向构建好的两个扩展目录，并确认机器的 CPU 编号和拓扑与本次设置相符。重放会创建新的独立数据。检查点恢复和回退校验独立于性能计时。

```bash
export BASE_SITE CANDIDATE_SITE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu ROLLING_OUT="$harness"
for arm in BASE_SITE CANDIDATE_SITE; do
  for check in recovery fallback; do
    TOKIO_WORKER_THREADS=2 PYTHONPATH="${!arm}:$PYTHONPATH" \
      taskset -c 20,22 python3 -P "$old/$check.py" > "$harness/$arm-$check.json"
  done
done
timeout --kill-after=10s 600s taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
python3 -P "$harness/summarize.py" "$harness/samples.csv"
```

## 定向测试

```bash
cargo test --locked --offline -p calc-flow --lib --features benchmark-internals -- \
  operator::rolling::kernel::slab:: state::table::page_tests:: \
  checkpointed_single_mean_dispatches_at_the_finalized_batch_boundary \
  operator::rolling::tests::ordered_sma20 --show-output
cargo clippy --locked --offline -p calc-flow --lib --profile test \
  --features benchmark-internals -- -D warnings
TOKIO_WORKER_THREADS=2 PYTHONPATH="$CANDIDATE_SITE:$PYTHONPATH" \
  python3 -P -m pytest -q --override-ini='pythonpath=' \
  python/tests/test_rolling_metrics.py \
  python/tests/test_symbolic_high_cardinality.py::test_high_cardinality_rolling_checkpoint_recovery_matches_batch \
  python/tests/test_stream_session.py::test_durable_session_checkpoint_restore \
  python/tests/test_symbolic_rolling_acceptance.py::test_multi_stage_symbolic_checkpoint_recovery_matches_batch
```

## 构建与结果

release 构建用时 186 秒，基线复用已有二进制。以下为 SHA-256。

```text
Cargo.lock  00fd245596861588b357563ea3b0b9a3d470ca360de281b32235c5fcdcedadc7
2cf7e25b    d5508e7f5c3a9aadcb28b5e67cbd79a5090394860d628353392dcb603b152114
00e8b973    1d5c07f3598a29fec009f3ac64f8e237566522697d70ff914c642f754418d654
```

定向 Rust 测试 35 项、使用 release 扩展的 Python 测试 5 项通过。首次 Clippy 报告新增测试中直接比较浮点数和调用 from_iter 两处问题。8420d298 将测试改为比较浮点位模式和使用 collect，运行时代码与 00e8b973 相同。修正后的两项测试和 Clippy 复验通过。Rust 格式、Ruff、项目 Schema 与差异空白检查通过。

[恢复验证](recovery.json)覆盖两批各 262,144 行，检查点完成后取消并从同一轮恢复，前后均分派两路，每批并行处理 262,080 行。[回退验证](fallback.json)覆盖热键和两个窗口均值之差，各 262,144 行，分别启动零路和两路。热键用例交替输入两类周期，一类有 63 行使用相同的键，另一类有 64 个不同键，热键共占全部行的一半。两份 JSON 均与基线逐字节相同。
