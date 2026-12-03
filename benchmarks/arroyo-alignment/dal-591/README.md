# Arroyo 与 calc-flow 的小批流式延迟

生产实现提供显式启用的固定 schema WebSocket 源和 Linux NDJSON stdout sink。
[生产对照](#生产连接器对照)量化了单独替换两端与通过项目启动的收益。

Arroyo 和 calc-flow 都使用 Rust、Arrow 和 DataFusion。小批差距首先出现在
**数据进入和离开计算图的路径**。calc-flow 的 Python 流接口每批进入 Python 源回调，
输出再经过 Python sink 回调。WebSocket 对照还包含 JSON 解码、Arrow 转 Python 行对象、
JSON 编码和输出线程调度。POC 让 Rust 负责两端的 WebSocket/NDJSON 处理，中间继续使用
calc-flow 已有的持续 runner 和同形状的过滤投影。

## 架构如何影响延迟和吞吐

| 边界         | Arroyo v0.15.0                                      | calc-flow 2026.12.1                                      |
| ------------ | --------------------------------------------------- | -------------------------------------------------------- |
| 生命周期     | SQL 生成流式 DAG，常驻 worker 持有执行计划和状态。    | Python 声明编译为流式计划，`StreamingRunner` 持有 job；嵌入式另有 `StreamSession`。 |
| 执行单位     | source 批量解码为 Arrow RecordBatch，无状态执行器为每批绑定输入并执行预构建的物理计划。 | Arrow `Batch` 封装一个或多个 RecordBatch。已知 schema 的合格表达式可在启动时准备同步执行器。 |
| 调度与并行   | 合格的同并行度单入单出 `Forward` 边可串成同一任务。其他边用有界队列，按图分区或 shuffle，支持跨 worker。 | 本地 runner 有有界边和两种已有内联机制。合格单源无检查点计划可在 source task 内执行，其他图按证明合并局部算子或使用独立任务。 |
| 进度与恢复   | 事件时间 watermark 推进窗口，控制器发起检查点，worker 保存状态。跨 worker 的 shuffle、恢复和 sink 提交语义属于持续作业。 | 每边 FIFO 传递 Data、Watermark、Idle、Barrier 和 EOF。检查点与恢复由 runner 协调，支持持久的 v4 manifest。 |
| 数据边界     | WebSocket 解码、批形成和 stdout 序列化在 Rust。     | 可绑定 Rust connector；`TableExpr.stream` 的 Python iterable/结果队列路径会经过 PyO3 与 asyncio。 |

Arroyo 的执行器启动时还原物理计划，热路径替换批次并执行。列式批减少逐行调度和格式转换，
同任务串联减少唤醒和进出队列，分区并行让独立数据能够同时处理。其 chaining 优化器对 source、
sink、分支汇合和 shuffle 保留执行边界。calc-flow 已有模板缓存、Expression/Projection 快路径、
部分链式执行和有界背压。两者都受算子 I/O、状态规模、分区倾斜和消费端速度影响。
[Arroyo 架构](https://www.arroyo.dev/docs/architecture/) ·
[固定版本的物理执行](https://github.com/ArroyoSystems/arroyo/blob/4ef15f6336a596651f10cf27c1ee29c29bf81577/crates/arroyo-worker/src/arrow/mod.rs#L310-L347) ·
[串联准入](https://github.com/ArroyoSystems/arroyo/blob/4ef15f6336a596651f10cf27c1ee29c29bf81577/crates/arroyo-datastream/src/optimizers.rs#L40-L79) ·
[队列和分区](https://github.com/ArroyoSystems/arroyo/blob/4ef15f6336a596651f10cf27c1ee29c29bf81577/crates/arroyo-worker/src/engine.rs#L285-L346) ·
[calc-flow 消息与执行契约](../../../docs/runtime-envelope.md) ·
[calc-flow 表达式准备](../../../crates/calc-flow/src/operator/expression.rs) ·
[calc-flow 内联准入](../../../crates/calc-flow/src/runtime/streaming/runner.rs)

Arroyo 的吞吐依赖攒批摊薄固定成本。v0.15.0 的 WebSocket source 收到帧后按行数或
linger 判断是否 flush，空闲时另有 50 ms 的检查 tick。文档记录默认上限 512 行和
100 ms linger。对于到达稀疏、达不到行数阈值的输入，等待 flush 自身会主导延迟，
实际时刻还受 connector 的 tick 和调度影响。WebSocket 本身没有 source 分区能力；
分布式扩展适用于有分区能力的 connector 与可并行的下游图。
[配置文档](https://www.arroyo.dev/docs/configuration/#pipeline) ·
[v0.15.0 flush 条件](https://github.com/ArroyoSystems/arroyo/blob/4ef15f6336a596651f10cf27c1ee29c29bf81577/crates/arroyo-formats/src/lib.rs#L12-L16) ·
[v0.15.0 WebSocket 事件循环](https://github.com/ArroyoSystems/arroyo/blob/4ef15f6336a596651f10cf27c1ee29c29bf81577/crates/arroyo-connectors/src/websocket/operator.rs#L212-L264)

## calc-flow 小批差距的证据

- 历史 32,768 行、每帧 512 行的 WebSocket 对照中，无状态突发的输出 P95 为
  calc-flow **106.63 ms**、Arroyo **37.81 ms**；按 5 ms 节流时仍是 **4.33 / 1.55 ms**。
  窗口突发是 **73.76 / 12.26 ms**，节流后为 **15.14 / 13.89 ms**。这些数据描述已建
  pipeline 内每帧及排队延迟。窗口时钟含等待推进该窗口的输入，另外应报告
  watermark 到窗口输出的引擎时钟。同一次无状态突发的连接就绪时间中位数是
  calc-flow **293 ms**、Arroyo **785 ms**，启动与小批热路径应独立计量。
  [2026-11-21 原始摘要](../p1-current-20261121/summary.json)
- 历史分段剖析中，已有 Arrow 小批经过 Python streaming 的算子累计计算约 **3.17 ms**，
  64 次 PyArrow 双向包装约 **0.68 ms**，source 和 sink 回调排队到 dispatch 各累计约
  **8 ms**。在线突发还观察到 stateless 的 Arrow 行对象化及 JSON 编码累计约 **71 ms**。
  这些阶段可能彼此重叠，无法直接从总墙钟扣除。热路径中 `_native_next`、
  `_native_write` 和 `_QueueSink` 确实连接 Tokio、PyO3 和 Python 事件循环。
  [历史剖析](../../../.codex/artifacts/arroyo-attribution/REPORT.md) ·
  [Python 流实现](../../../python/calc_flow/stream.py) ·
  [Rust/Python 回调实现](../../../crates/calc-flow-python/src/continuous.rs)
- 去掉外部 JSON/网络后，历史 Arrow 邻近对照仍观测到 512 行小批的 Arroyo/calc-flow
  成对吞吐中位数 **8.82×**，整表为 **1.36×**。两边仍有不同的运行时、绑定和执行计划。
  这说明外部 JSON 只是差距的一部分。有限 `collect_async` 每帧重入还增加图准备和
  DataFusion 的 run-scoped 开销，属于另一条路径。当前持续表达式已具备启动时准备和模板
  复用，应先测实际命中和回退。
  [Arrow 邻近对照](../../../.codex/artifacts/arrow-ipc-audit/ARROYO-RESULTS.md) ·
  [calc-flow DataFusion 热路径](../../../crates/calc-flow/src/datafusion.rs)

## 建议的调整顺序

1. **先把持续服务的热路径留在 Rust。** Python 负责声明、启动和控制；固定 schema 的
   native connector 直接给现有 runner 送 Arrow，native sink 按批写出。使用 Arrow 的消费端
   可以直接接 Arrow，已有 JSON 业务可以保留 NDJSON 协议。现有 WebSocket connector
   解码会按批推断 schema，而且本身不产生 watermark。集成时应让固定 schema 在
   open 时绑定，保留现有动态 schema 路径及连接/错误语义。
   [当前 WebSocket connector](../../../crates/calc-flow-connectors/src/websocket.rs) ·
   [JSON codec](../../../crates/calc-flow-connectors/src/json_lines.rs)
2. **在有背压的 native ingress 做可配置批形成。** 在线低延迟配置尽早提交首批，
   吞吐配置在明确的最大等待、行数和字节数内合并。只合并不依赖每批输出边界的
   workload。进入 watermark、barrier 或 EOF 前冲刷先前数据，慢消费沿现有容量预算
   施加背压。窗口迁移需验证时间列、watermark 顺序、迟到和 idle 语义。有限重放、
   恢复、事务 sink 和 exactly-once 都以当前 runner 的能力与配置为准。
3. **再按剖析拓展算子边界。** 单进程调用方已有直接推入且同步可用的场景可走
   `StreamSession`；持续 I/O 使用常驻 runner。优先对照源接收、Arrow 就绪、算子、
   sink 可见的各段时钟，独立切换源和 sink 测量各自贡献。若余下延迟集中在算子间，
   再扩展现有安全内联准入。扩展前用慢 sink、控制 FIFO、异常取消和 checkpoint/restore
   验证正确性，并测定持续负载下的延迟与吞吐曲线。

## POC 与复现

[Rust worker](../../../crates/calc-flow-connectors/examples/native_ndjson_poc.rs)
使用固定 schema、一帧一个有界 batch、同一个生产
`StreamingRunner`、原生 Arrow JSON 编码和等候实际写完的 sink。
[测量脚本](measure.py) 驱动 Python 路径、原生 POC 和真实 Arroyo v0.15.0，
收到全部逐行精确结果以后才关闭数据源。[测量协议](protocol.md)

### 实测结果

| 场景       | 执行路径         | 首输出 ms | P50 ms | P95 ms | P99 ms | 突发输入行/秒 |
| ---------- | ---------------- | --------- | ------ | ------ | ------ | ------------- |
| 单行稀疏   | calc-flow Python |     1.867 |  1.037 |  1.396 |  1.867 |             — |
| 单行稀疏   | calc-flow 原生   |     0.318 |  0.334 |  0.462 |  0.690 |             — |
| 单行稀疏   | Arroyo           |     0.334 |  0.322 |  0.485 |  0.562 |             — |
| 512 行突发 | calc-flow Python |     3.704 | 31.440 | 49.776 | 50.634 |       317,783 |
| 512 行突发 | calc-flow 原生   |     0.686 |  3.649 |  8.099 |  8.628 |       835,111 |
| 512 行突发 | Arroyo           |     0.687 |  9.721 | 14.720 | 15.150 |       832,364 |

表中各指标取六轮中位数。相对 calc-flow Python，原生路径的单行 P95 成对比值为
**2.95×**，突发 P95 为 **6.39×**，突发吞吐为 **2.62×**。两项预定性能目标均通过。
Arroyo 在同场测量得到相近的单行 P95 和突发吞吐，单行逐轮尾延迟有重叠。
这支持将 Python 调度与 codec 一起移出服务热路径。POC 同时切换了两端适配器，
还需单独切换两端才能量出各自贡献。[逐轮记录及二进制 SHA-256](results.json)

36 次正式运行共核对 **149,220** 条计时区间内的输出，另核对全部预热输出。
数据采集共 **43.48 s**。以 i9-13900HX/WSL2 同机运行，controller 绑定 CPU 0–1，
worker 绑定 CPU 4–7，Tokio worker 数为 4，Arroyo DAG 并行度为 1。calc-flow 的源码
基线为 `ae7640adc4c67bda89b55607bc0ad1366b33b868`，Rust 1.94.0，两条路径均用
优化 release profile、关闭 LTO 并设置 16 个 codegen unit。正式结果使用移动到 crate
标准 `examples/` 目录后重建的原生 worker，重建前的采集约 43 s，额外冒烟约 7 s。
构建和采集分别计时，Python 与连接器库的首次构建约 6m20s。

范围为单机短时、无状态、三个整数列的固定 schema，时钟从已预热的发送端到 NDJSON
可观察输出。测试覆盖正常完成、值及顺序，生产集成仍需验证窗口、慢 sink、恢复、
其他 schema 和持续负载下的资源占用。

### 复现命令

从仓库根目录运行。使用包含 `numpy==2.5.1`、`pyarrow==24.0.0` 和 `websockets==15.0.1`
的 Python 3.13 环境，并把 Arroyo v0.15.0 的 Linux x86-64 可执行文件放到
`target/dal-591/arroyo/arroyo-linux-x86_64/arroyo`。[Arroyo v0.15.0 下载](https://github.com/ArroyoSystems/arroyo/releases/tag/v0.15.0)

```sh
export PYO3_PYTHON="$(command -v python)"
export CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --release --locked -p calc-flow-python -p calc-flow-connectors \
  --features calc-flow-connectors/websocket --lib
cargo build --release --locked -p calc-flow-connectors --features websocket \
  --example native_ndjson_poc
mkdir -p target/dal-591/python
cp -a python/calc_flow target/dal-591/python/
ln -sfn ../../../release/libcalc_flow_python.so target/dal-591/python/calc_flow/_native.so
PYTHONPATH=target/dal-591/python taskset -c 0-1 python \
  benchmarks/arroyo-alignment/dal-591/measure.py \
  --worker-cpus 4-7 --native target/release/examples/native_ndjson_poc \
  --arroyo target/dal-591/arroyo/arroyo-linux-x86_64/arroyo \
  --output target/dal-591/results.json
```

将 CPU 编号替换为本机可用的核，或去掉 `taskset` 和 `--worker-cpus`。
加 `--smoke` 可跑每场景一轮，复现时使用不同的输出文件名留存样本。

## 生产连接器对照

同一版本的 calc-flow 用相同输入、图和 sink 可见时钟做四组对照。四组均关闭检查点与
linger。第五组用现有 Python 公共 API 启动原生项目，检查点开启且周期为 1 小时。
每个场景五轮，表中是各指标的轮次中位数。采集前进程已经过同形状的预热帧。

| 执行路径                 | 稀疏 P95 ms | 稀疏 P99 ms | 突发 P95 ms | 突发行/秒 | 突发峰值 RSS MiB |
| ------------------------ | ----------: | ----------: | ----------: | ---------: | ---------------: |
| Python 源和 sink          |       1.181 |       1.795 |      41.648 |    373,345 |            202.5 |
| 仅原生源                 |       0.768 |       0.873 |      29.610 |    506,904 |            199.9 |
| 仅原生 sink              |       1.012 |       1.313 |      32.740 |    474,515 |            163.1 |
| 原生源和 sink            |       0.754 |       0.883 |       7.603 |    786,791 |            154.2 |
| Python 公共项目入口      |       0.696 |       0.804 |      13.788 |    804,776 |            153.3 |

同配置下，原生源和 sink 的稀疏 P95 成对比值为 **1.71×**，突发吞吐为 **2.12×**，
达到 30% P95 与 50% 吞吐改进门槛。稀疏时仅替换源的 P95 成对比值为 1.60×，
仅替换 sink 为 1.23×。突发吞吐分别为 1.35× 和 1.47×。阶段可能重叠，单点收益
无法相加推导组合收益。公共项目入口结果包含现有项目运行模式的成本。

50 次正式运行逐值验收 **207,250** 条输出，含启动与退出的采集耗时 46.72 秒。
这里的 RSS 是输出可见后读取的 Linux `VmHWM`，含启动阶段，测量覆盖单机短时
固定整数列的无状态过滤投影。窗口 watermark、行/字节限额、慢管道与取消通过
独立的集成或单元测试验证。真实业务负载的长期内存、断线缺口和灰度数据由部署时验证。
[逐轮记录](production-results.json) · [部署与回滚](../../../docs/connectors/native-websocket-ndjson.md)

从仓库根目录在包含 PyArrow 和 websockets 的 Python 3.13 环境复现。基准功能只用于
实验，它提供对项目端点的受控替换。可发布的连接器 wheel 只需要 `connector-websocket`。

```sh
export CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
maturin develop --release --locked --features connector-websocket,benchmark-internals
taskset -c 0-1 python benchmarks/arroyo-alignment/dal-591/measure.py \
  --production --worker-cpus 4-7 --output target/dal-591/production-results.json
```
