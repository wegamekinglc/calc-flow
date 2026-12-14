# 并行均线输入读取复现

使用[相同的编译方式与定向验证](../verification.md)。基线 c77ce7c24bc9972e4dee80c44cd770d6da20f92c 和 ae9f84dc 的原生扩展源码相同。候选 fcdc9170363d9cd8d408fb9509d6e462d68cb7fc。使用同一个锁文件和相同的 release 配置。两个版本均使用新的原生库副本。测量前检查 CPU 亲和性，并等本次构建结束。另有其他任务共享宿主机，详见[测试条件](README.md#测试条件)。

## 复算与测量

在仓库根目录运行以下命令。前两份补丁分别增加实际分派检查和计时外内存采集。第三份补丁在计时外读取四个已有的水位线计数器。统计脚本检查样本顺序、参考值、结果摘要、批数、CPU 使用量和每侧的实际分派。

```bash
root="$PWD/.codex/artifacts/analysis"
report="$root/rolling-finite-mean-20261215/dense-input"
mkdir -p target
harness=$(mktemp -d "$PWD/target/mean-input.XXXXXX")
cp "$root/rolling-slab-lanes-20261214/"{measure,summarize}.py "$harness/"
patch -s -d "$harness" -p1 < "$root/rolling-mean-buffers-20261214/dispatch.patch"
patch -s -d "$harness" -p1 < "$root/rolling-order-proof-20261214/lag-checks/residency.patch"
patch -s -d "$harness" -p1 < "$report/stages.patch"
export PYTHONPATH="$PWD:$harness${PYTHONPATH:+:$PYTHONPATH}"
python3 -P "$harness/summarize.py" "$report/samples.csv" | diff -u "$report/summary.csv" -
python3 -P - "$report/samples.csv" <<'PY'
import csv
import itertools
import statistics
import sys

with open(sys.argv[1]) as source:
    samples = list(csv.DictReader(source))
for case, group in itertools.groupby(samples, lambda r: (r["case"], r["threads"])):
    rows = [r for r in group if int(r["pair"])]
    for field in ["numeric_ns", "arrow_ns", "entity_ns", "send_ns"]:
        print(case, field, [
            statistics.median(int(r[field]) / 1000 for r in rows if r["arm"] == arm)
            for arm in ("base", "candidate")
        ])
PY
```

复测需要把 BASE_INSTALL 和 PR_INSTALL 分别设为主干和候选安装目录。在相同 CPU 拓扑上执行下列命令。进程限双核时脚本会自动限制到 CPU 20 和 22。

```bash
export BASE_SITE="$harness/dense-a" CANDIDATE_SITE="$harness/dense-b"
cp -r --reflink=never "$BASE_INSTALL" "$BASE_SITE"
cp -r --reflink=never "$PR_INSTALL" "$CANDIDATE_SITE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=4
export JAX_PLATFORMS=cpu ROLLING_OUT="$harness"
timeout --kill-after=10s 600s taskset -c 20,22,24,26 python3 -P "$harness/measure.py"
python3 -P "$harness/summarize.py" "$harness/samples.csv"
```

## 构建与分支验证

候选构建耗时 8 分 57 秒。两侧原生扩展 SHA-256 如下。

```text
ae9f84dc    b66e989fdffdf57e4bc5e86306a4bb308d675456c4c791ee653a926670b1d2fb
fcdc9170    1f0bd550b134444773cfbc3a3bb23073734201045e6e9abb054781cbee5c3423
```

候选的 MeanLane::run 中没有对 rows_cadence 和 loses_dispersion 的调用。在本次二进制中，0x513283d 处的分支使无空值输入跳过 0x5132875 处的 Array::is_null，带空值的输入仍保留该检查。重新编译后需要按符号区间调整地址。

```bash
nm -SC "$LIB" | grep 'OrderedMorsel .*::MeanLane>::run'
objdump -Cd --start-address=0x5132690 --stop-address=0x51334fd "$LIB" | grep -E '513283d|call.*(is_null|rows_cadence|loses_dispersion)'
```

定向 Rust 测试通过 29 项，Python 测试通过 6 项。定向 Clippy、格式、Schema 漂移和空白检查通过。按[初版重算方法](../verification.md)将 report 指向此目录可复算水位线与 CPU 时间的配对区间。
