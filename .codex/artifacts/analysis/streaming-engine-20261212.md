# Calc Flow 流式引擎的性能瓶颈与优化建议

2026-12-12 · 源码 `506694c0` · 定时测量 `671626aa` · Python 发布基线 `2026.12.5`

> 本文记录实施前的分析。源码定位固定在分析时的提交。实施后的测量、回归检查与适用条件见[实施后的性能与回归报告](streaming-engine-results-20261213/README.md)。

## 先做哪一项

- **持续运行的宽表 Join 优先控内存。** 每块约 20 MiB，首次发送时已持有约十块结果。大扇出遇到慢消费者时，先限制算子内部同时持有的物化结果，再调队列容量。
- **金融指标优先查 RSI 的输入类型。** 64,000 行的 RSI20 用时 539.77 ms，另 59 个流式算子中最慢的也只有 17.69 ms。未参与计算的布尔列会改变执行路径。三组不计时实验已验证物理状态布局差异，耗时贡献仍待测量。
- **在线小批优先减少跨语言往返。** 百万行历史后，追加 1、64、640 行的 SMA20 均在约半毫秒。64 行样本中，sink 内的 Arrow 转换占约一成时间。先看 source、进度通知和结果交付。
- **大批吞吐优先窗口聚合。** 千万行固定时间窗 SUM 用时约 930 ms，单线程与四线程接近。优先验证现有的按键分片，同时单测高输出基数下的排序、状态更新和窗口关闭。

这些优先级分别针对内存、指标计算、响应时间和吞吐。缺少生产流量占比，无法据此推算整体服务的加速比。

## 证据范围

采用 [12 月 12 日已完成的定时任务](https://github.com/wegamekinglc/calc-flow/actions/runs/48884885285) 的 [合并报表](https://github.com/wegamekinglc/calc-flow/actions/runs/48884885285/artifacts/16596113003)。下载 ZIP 的 SHA-256 与 GitHub 元数据相符，值为 `82963ab027b02cb2e85aed6832aa280e5b49f82cab2ca88ac5a4f908ad38c6d1`。全部 1,503 行中，筛选 `family ∈ {engines, warm}` 且 `backend ∈ {calc-flow-stream, calc-flow-stream-1t}` 得 306 行。相对发布版，35 项确认改善，74 项无确认回退，197 项不确定，0 项确认回退。另一个 60 算子分片里的流式结果有 36 项无确认回退、24 项不确定。

- 版本比较沿用[两轮配对规则](../../../docs/benchmark-suite.md#revision-comparisons-and-regression-gate)，每轮十对，两轮区间下界均高于 +5% 才确认回退。跨库和线程数之间的比值仅描述该负载。不同规模可能在不同主机运行。
- Rust 子项基线为第一父提交 `7487d672`。下文 Join、ASOF 和 SQL 的 Rust p50、p95 各基于两轮共 40 次候选采样。合并 JSON 中这些用例的 `metadata.observations` 逐个匹配候选第二轮的 20 次用时，内存、阻塞和分段时间取这 20 次的中位数。
- [测量提交到当前源码的变化](https://github.com/wegamekinglc/calc-flow/compare/671626aa...506694c0) 包括连接器、任务生命周期、数值稳定性和 SQL 表达式。Join、ASOF、Window、RSI 准入和相应对照脚本保持一致。本文没有在当前 HEAD 重跑计时。

4T 静态 Join 在千万行时相对发布版从 564.86 降至 286.02 ms，区间 Join 在每侧百万行时从 386.43 降至 237.60 ms，均确认改善。这与下文高扇出宽表的内存问题可以同时存在，两个夹具的输出列宽和匹配次数不同。

## 一批数据经过哪些步骤

1. [Python 声明和计划](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/python/calc_flow/symbolic/lower/planners.py#L184) 决定算子输入 schema、排序键和输出。编译后的图交给 Rust 运行。显式 runner 的 Python 自定义源和 sink 仍分别通过 [PyO3 源回调](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow-python/src/continuous.rs#L586) 和 [写回调](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow-python/src/continuous.rs#L689)。原生连接器、直接 Arrow 结果和同步 session 走不同入口。
2. [Runner](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/runtime/streaming/runner.rs#L4108) 按拓扑和持久化需求选择执行方式。符合条件的单源 Rolling、Expression、原生数组链在无检查点和恢复时可内联。托管模式的[表达式链](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/runtime/streaming/runner/expression_chain.rs#L91)还要求 3–8 个合格节点、[单 worker、源声明每批至多 64 行和逐批生成水位](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/runtime/streaming/runner.rs#L4870)等条件。默认跨库用例由源提供水位，并启用托管运行时。直接套用融合路径的收益会高估改进。
3. [算子任务](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/runtime/streaming/operator_task.rs#L2251) 在有界边上按序处理数据和控制消息。水位会触发 Rolling、Window、ASOF 输出。慢 sink 可能使上游等待发送。[状态指标](../../../docs/table-engine/streaming-engine.md#bound-work-and-read-status)中 `processing_duration_micros` 含发送等待，水位时间是其中的子集。排查时先比较两侧水位，再看队列峰值、阻塞时间、输出字节和计算阶段。
4. [Barrier 对齐](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/runtime/streaming/operator_task.rs#L1830) 后才进入相应的检查点捕获。吞吐用例的周期为 24 小时，启动和 EOF 在计时外。保留脏状态跟踪开销，但常规计时没有覆盖周期持久化。恢复变体还含约定的 100 ms 等待、确认、取消、恢复和重启，不能把整段当成落盘时间。

## 跨库对照

下表为毫秒 p50，越低越好。除区间 Join 外均为 1,000 万行，ASOF 和区间 Join 的行数按每侧计算。静态 Join 的维表为 64 行。缺少同语义比较的单元格留作 `-`。CF 指 Calc Flow 已启动的 StreamingRunner，DF 指 Python DataFusion 55。表头的 1T、4T 对应 CF 的 Tokio worker 数、Polars 线程数或 DF 目标分区数。

| Scenario           | CF 1T  | CF 4T  | Polars 4T | DF 4T     | TA-Lib | Finance-Python |
|--------------------|--------|--------|-----------|-----------|--------|----------------|
| projection         | 24.50  | 55.73  | 11.17     | 19.14     | -      | -              |
| filter             | 43.93  | 41.75  | 11.81     | 117.08    | -      | -              |
| group_by           | 329.08 | 326.06 | 60.52     | 47.48     | -      | -              |
| window_sum         | 911.58 | 929.92 | 206.05    | 175.30    | -      | -              |
| join               | 247.65 | 286.02 | 78.83     | 88.83     | -      | -              |
| asof_join          | 523.06 | 634.44 | 495.52    | 7,745.20  | -      | -              |
| interval_join (1M) | 213.55 | 237.60 | 657.71    | 459.00    | -      | -              |
| sma20              | 470.31 | 456.31 | 548.45    | 3,039.19  | 128.01 | 9,157.16       |
| dual_sma           | 494.39 | 511.18 | 646.94    | 3,945.33  | 156.47 | 13,948.48      |
| average            | 181.43 | 196.03 | 486.74    | 1,771.39  | -      | 8,579.02       |
| argmax64           | 408.33 | 408.71 | 2,194.08  | 15,225.98 | -      | 12,329.44      |
| argmax256          | 432.54 | 411.03 | 2,252.29  | 38,945.57 | -      | 14,883.43      |
| unique64           | 857.89 | 864.74 | 3,737.54  | 2,651.52  | -      | 12,360.99      |
| cs_mean            | 152.45 | 171.62 | 126.18    | 353.89    | -      | 10,457.22      |

[计时边界](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/engine_stream.py#L568)从已准备好的源入队到 sink 收齐并合并 Arrow 表，包含进度和任务调度。静态维表在计时前预装。常规大批上限为 1,000,000 行。[外部适配器](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/engine_comparison.py#L401)各自执行等价结果查询，成本构成有差异。

- **Polars 2.2.0** 使用 [streaming collect](https://docs.pola.rs/api/python/stable/reference/lazyframe/api/polars.LazyFrame.collect.html) 消费有限输入，转成 Arrow。[分组实现](https://github.com/pola-rs/polars/blob/py-2.2.0/crates/polars-stream/src/nodes/group_by/mod.rs#L1-L9)用每条流水线的小表预聚合高频键，其余行可分区、溢写和独立归并。可借鉴批内紧凑存储。CF 还需处理迟到、跨批状态、确定性顺序和水位闭合。
- **DataFusion** 的[分组执行](https://github.com/apache/datafusion/blob/55.0.0/datafusion/physical-plan/src/aggregates/grouped_hash_stream.rs#L877-L930)将分组值映射成整数索引，按列批量更新累加器。Python 参考计时还包括创建上下文、注册输入和规划 SQL。CF 内置版本为 56。两列的差值不能解释为 Python 绑定开销。
- **TA-Lib 0.7.1 Python 包**只在两个 SMA 场景有参考值。[适配器](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/rolling_indicator_comparison.py#L109)按实体复制连续数组、调用[滚动和内核](https://github.com/TA-Lib/ta-lib/blob/main/src/ta_func/ta_SMA.c)并恢复原顺序。CF 的 SMA20 用时是该路径的 3.56 倍，同时维护跨批实体状态和进度。**Finance-Python 0.9.10** 在独立进程中计时准备好的 pandas 输入到 NumPy 结果。RSI 的预热和平滑不同，[已排除](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/report_operator_cases.py#L93)。
- **算法差异影响排序。** [Polars argmax](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/engine_comparison.py#L424)用滚动最大值和前向 ASOF 处理最早并列值，[DataFusion SQL](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/engine_comparison.py#L220)用窗口数组定位。CF 的 argmax256 比这一 Polars 查询少用约 82% 时间。区间 Join 在 CF 中直接使用时间界限，参考查询展开 11 个秒偏移，百万行每侧产生 10,998,080 对。ASOF 采用相同输入和零容差，SQL 使用等值匹配，这组结果不能预测一般的向后查找。

### 两个持续运行系统的单独对照

- [Arroyo v0.15.0](https://github.com/ArroyoSystems/arroyo/blob/v0.15.0/crates/arroyo-worker/src/engine.rs#L291-L337)按任务并行度建立有界通道。[同机 WebSocket → NDJSON 实验](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/arroyo-alignment/dal-591/README.md)中，单行稀疏输入的 p95 分别为 CF Python 1.396 ms、CF 原生原型 0.462 ms、Arroyo 0.485 ms。另一组生产连接器消融中，Python 两端换成原生两端，突发吞吐从 373,345 提至 786,791 行/秒。仅覆盖固定 schema 的短时无状态过滤投影，切换同时改变编解码和调度。
- [RisingWave v3.1.0](https://github.com/risingwavelabs/risingwave/blob/v3.1.0/src/stream/src/executor/aggregate/hash_agg.rs#L123-L155)维护脏组和流式物化结果。[历史实验](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/risingwave/README.md)中，640 行累计分组的 p50 为 CF 0.933 ms、RisingWave 63.680 ms。CF 当时关闭了检查点，后者包含 pgwire 写入、FLUSH、本地持久化和物化视图读取，FLUSH 占样本总时间 68.9%。可借鉴脏组维护与结果可见性分开计量，不能换算内核速度比。

## 瓶颈一　宽表 Join 在背压生效前已构造多块结果

[原生测试](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/benches/stream_join_materialization.rs#L189)预载左侧，右侧输入 1,000 行。窄、宽两侧的字符串列每行分别为 128、1,024 字节，f100 表示每行匹配 100 行。边预算为 10,000 行、64 MiB，慢消费者每块等待 10 ms。下表 Max 是最大块，Alloc 是分配计数器记录的峰值，RSS0 和 RSS1 是处理前与首次 emit 时的进程驻留内存。

| Case             | p50 ms | p95 ms | Chunks | Max MiB | Alloc MiB | RSS0 MiB | RSS1 MiB | Blocked ms |
|------------------|--------|--------|--------|---------|-----------|----------|----------|------------|
| narrow_f100_fast | 22.33  | 24.02  | 10     | 2.98    | 30.02     | 8.75     | 38.42    | 0.025      |
| wide_f10_fast    | 7.48   | 7.90   | 1      | 20.07   | 20.32     | 10.48    | 29.89    | 0.000      |
| wide_f100_fast   | 101.18 | 104.56 | 10     | 20.07   | 200.92    | 12.36    | 211.24   | 0.045      |
| wide_f100_slow   | 213.67 | 218.22 | 10     | 20.07   | 200.92    | 12.48    | 211.34   | 88.688     |

宽表 f100 快、慢两组各有 20 个附带资源记录的样本，每次首次 emit 时 RSS 都已经等于记录峰值。快组阻塞仅 0.045 ms，仍有 200.92 MiB 的分配峰值。慢组等待 88.69 ms，计算与等待应分别优化。边预算限制单个输出块及在队消息的行数和字节数，发送前已物化的全部结果并不受这一总量限制。算子工作区和进程内存另计。

[生产入口](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/join.rs#L6748)先调用 [prepare_batch](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/join/runs.rs#L1496)。[materialize_outputs](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/join/runs.rs#L1579) 把多个批次放进 `Vec<Vec<Batch>>`，之后 [emit_prepared](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/join/production.rs#L876) 才逐块等待，最后[提交状态](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/join/production.rs#L592)。源码与内存观测相互印证。

**建议先改这一段。** 先完成匹配上限、状态预算、序号和可预判错误的检查，仅保留紧凑匹配区间及分块计划。按下游可接受的节奏物化、发送、释放一块，再继续下一块。对无法预判错误的类型保留原路径。用第二块拒收、中途取消、恢复重放测试保护已交付前缀、失败原子性和顺序。验收看首次输出延迟、峰值分配、RSS、阻塞和全量匹配值。不能承诺整个进程降到单块大小。

## 瓶颈二　RSI20 的内核选择受无关列影响

[60 算子横向对照](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/report_operator_comparison.py#L201)固定 64 个实体、64,000 行，流式输入分十批。RSI20 流式 p50/p95 为 539.77/568.61 ms，有限批处理 p50 也达到 403.99 ms。流式 MA20、EMA20、decay20 分别为 6.14、4.53、17.69 ms。不同指标的计算量不等，这个离群值适合优先排查。相对发布版 RSI20 流式仅变化 +0.70%，无确认回退。

1. [输入夹具](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/report_operator_comparison.py#L70)包含十列，RSI 只读取 `x`，但 `flag` 是布尔列。[Python lowering](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/python/calc_flow/symbolic/lower/segments.py#L675)保留上游字段，[Rust 构造器](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/config.rs#L1920)接收完整输入 schema。
2. [initial_state](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/rolling/indicators.rs#L36)要求所有列都有固定原始宽度或属于列出的字符串、二进制类型。[Arrow 60.2.0](https://github.com/apache/arrow-rs/blob/60.2.0/arrow-schema/src/datatype.rs#L721-L726) 对位打包 Boolean 返回 `None`。因此即使 [slab 支持 RSI](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/rolling/kernel/slab/indicator.rs#L35)，该输入也会分配专用 worker 资源。
3. [数据入口](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/rolling.rs#L1811)在有序缓冲之前进入 worker。[接纳](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/rolling/indicators/input/worker.rs#L191)包含按行有序映射和候选状态复制，[水位闭合](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/rolling/indicators/finalization.rs#L178)再次复制状态、取行、检查前缀、计算和构造输出。相比之下，[Wilder 递推](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/array/indicators/rsi.rs#L18)只维护固定数量的字段。仍需分段计时确认各环节所占比例。

**不计时复核。** 复用本地已有的 `target/review-7487` 调试构建和 PyArrow 24.0.0，用同一生成器构造 64 个实体、25 个时间点，按 12 和 13 个时间点分两批。原始声明与 benchmark 导出图一致。仅从输入去掉 `flag` 后，Rolling 输入由十列变为九列，两个导出 spec 均为 layout 5。两边按 sequence 对齐的 1,600 行完全一致，各含 1,280 个预热空值，均通过独立 oracle。

第二次用显式托管 runner 增加一个列数不变的 UInt8 对照。每组按 12、12、1 个时间点投递，在第一批输出后手动触发一次非终态检查点。读取 v4 manifest 中 `result__cf_rolling` 的 `inline_metadata`，得到以下结果。三组输出都通过同一 oracle，按 sequence 排序后完全一致。

| Input            | Fields | state_layout_version | __calc_flow_operator_state_version |
|------------------|--------|----------------------|------------------------------------|
| Boolean flag     | 10     | 5                    | 5                                  |
| No flag          | 9      | 7                    | 7                                  |
| UInt8 flag       | 10     | 7                    | 7                                  |

因此，保留相同列数、只改变无关列的类型就足以改变物理状态布局。这个实验没有量化两种布局的耗时差，也没有尝试跨布局恢复。

**下一步。** 在相同 release 构建中对上面三组做配对计时，分别记录输入处理、水位闭合和每行分配。若确认主要差距来自执行路径，优先在能证明安全的计划里裁剪无用输入，或验证布尔位图和空值位图计费后扩展准入。[内部状态布局可能由 5 切到 7](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/rolling.rs#L1402)。应覆盖恢复旧状态、乱序、迟到旁路、NULL/NaN 重置、预算拒绝和输出失败。生产输入可先在声明 schema 前裁掉无需透传的列，并为已有检查点保留原图。

## 瓶颈三　热态小批中的固定成本

SMA20 预热 1,000,000 行后，每次追加的延迟见下表，单位为微秒。WM 表示水位。各列分别取中位数，p95 列除外。最后一列是前一列中的 Arrow 转换，不能相加。[原始计时点](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/warm_stream.py#L777)

| Rows   | p50     | p95     | Enqueue -> Data | Data -> WM | WM -> Sink | Sink -> Receive | to_pyarrow |
|--------|---------|---------|-----------------|------------|------------|-----------------|------------|
| 1      | 525.2   | 629.4   | 31.0            | 185.0      | 208.4      | 86.3            | 48.8       |
| 64     | 503.5   | 572.2   | 30.4            | 183.1      | 198.0      | 83.4            | 47.8       |
| 640    | 521.6   | 616.6   | 31.4            | 173.8      | 234.2      | 85.3            | 48.9       |
| 6,400  | 694.8   | 831.0   | 37.1            | 194.9      | 354.8      | 88.5            | 49.8       |
| 64,000 | 2,629.7 | 2,795.0 | 69.3            | 296.4      | 2,111.3    | 139.2           | 95.4       |

64 行时，逐样本计算从源取到 Data 到进入 sink 所占总时间的比例，中位数为 76.4%。其中同时包含 Python 源取下一事件、调度、进度推进、算子和下游交付。sink 内的 `to_pyarrow` 占比中位数为 9.9%。64,000 行时，仅 WM 至 sink 的占比中位数就达 80.2%。指标反映墙钟时间，不能直接视作 CPU 函数占比。

相同 1,000 万行、4T 下，把常规用例与 1,024 行变体对照，投影 p50 为 55.73 与 3,656.06 ms，静态 Join 为 286.02 与 4,145.94 ms，ASOF 为 634.44 与 6,732.28 ms。小批变体还换了[可精确恢复的源与边预算](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/engine_stream.py#L821)。[ASOF 每轮双侧投递后等待对应输出](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/engine_stream.py#L648)。这组差值混合了批次数、源协作和进度等待。

**建议。** 常驻单输入且只有已支持的 Rolling、Expression、Union 时可评估 [StreamSession](../../../docs/table-engine/streaming-engine.md#choose-an-execution-entry-point)，由调用方管理输入位置。需要异步 I/O 和托管恢复时，优先保留同一 runner，按业务允许的最大等待时间合批，选择原生源和 sink。保持水位、游标和 barrier 的顺序。运行时实验先固定 Arrow 批次和水位序列，再逐端替换 Python 回调。记录到首条可见结果的 p95、积压和取消收尾时间。批次边界决定 SQL 快照时，合批也会改变结果契约。

## 瓶颈四　窗口分组与关闭

[图定义](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/engine_stream.py#L261)里 `group_by` 用一个覆盖全输入的窗口，只发出 64 行。`window_sum` 按事件时间划分 10 秒固定窗，每批水位到达时集中关闭已到期的窗口，末尾还有补充水位，共输出 100 万行。两者 4T 时分别为 Polars 参考用时的 5.39 倍和 4.51 倍，1T 与 4T 的 CF 差距都很小。窗口数量、排序、检查点标记和输出行数同时变化，差额无法只归于 SUM。若只需要输入结束后的汇总，同一分片的 Calc Flow 有限 SQL 4T 分组 p50 为 45.39 ms，适合直接评估批处理。

- [现有列式路径](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/window.rs#L1306)已复用重复时间戳，逐行映射组和窗口槽，构造 `(slot, row)` 后按列更新。64 键按时间点循环出现时，[相邻同键缓存](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/window.rs#L789)很难命中。[批末](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/window.rs#L848)按窗口和键序号排序，写入有序状态，并在[托管模式下打标](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/window.rs#L2363)。[闭合](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/window.rs#L1887)先构建整个已关闭前缀的 RecordBatch，再切块。大水位跳跃时值得测首块前的分配。
- [已有分片](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/window/partitioned.rs#L109)需要显式设置 [StreamingRunner 的 window_key_sharding=True](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/python/calc_flow/runtime.py#L1331)。适用范围包括单源单普通 sink、合格线性图、一个 Utf8 键和一个 Float64 SUM 的固定无重叠时间窗（tumbling）。还要满足至少四个 Tokio worker、足够的工作池容量、单 RecordBatch、至少 262,144 行和重复键排列等条件。部分输入会退回串行，不能从 4T 推断已分片。
- [托管分片专项实验](https://github.com/wegamekinglc/calc-flow/pull/824)的 4T 稳态 p50 从 47.515 降至 39.836 ms，包含真实非终态检查点。其[夹具](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/benchmarks/engine_window_managed_sharding.py#L18)与千万行默认表不同，不能直接套用 16.16% 的改进幅度。先在相同图和相同检查点策略下记录实际分片命中、各分片行数和串行回退原因。再针对规则键序列试验批内组号复用，针对高基数输出试验按有序区间生成 Arrow 块。

## 两项需单独跟踪的状态成本

**SQL 累计快照。** [Rust 测试](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/benches/stream_sql_aggregate.rs#L25)对同样 100,000 行执行分组 SUM、COUNT、MIN、MAX，含 NULL 键共 65 组。分 1、10、100、1,000 批时，分别输出 65、650、6,500、65,000 行，p50 为 2.96、4.41、17.21、140.70 ms。分成 100 批并每 10 批、每批捕获一次检查点时，p50 分别为 20.56、43.30 ms。每批捕获组第二轮的准备阶段累计中位数 24.36 ms，[计时](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/benches/stream_sql_aggregate.rs#L481)不含完整 runner 持久化。

[紧凑路径](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/sql/compact.rs#L17)已增量更新，发出结果成功后提交。全量快照仍要构建整个结果。对更新稀疏且下游能消费撤回和更新的查询，先验证 [changelog_sql 的准入](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/sql/incremental.rs#L1386)和下游重建结果。[专项对照](https://github.com/wegamekinglc/calc-flow/pull/809)中 10,000 组预热、20 批各 100 行的 SUM + COUNT 已有按脏组输出优化。需要每批完整快照时保留该语义。复杂 SQL 还需检查[保留历史并重算的路径](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/sql.rs#L1394)，用 `sql_compact_state_budget` 及早识别不适合长期在线的计划。

**ASOF 右侧状态。** [原生水位测试](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/benches/stream_asof_perf.rs)固定 128 个待决左行，右侧保留 512、2,048、8,192 行时，结算 p50 为 21.23、40.01、119.57 µs。均输出 128 行，分别淘汰 480、2,016、8,160 个右行。分配峰值均为 11,968 字节。应拆开查找、输出与淘汰计时。[源码](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/asof/columnar/state.rs#L1507)已有整列回收和阈值跳过，部分前缀路径仍遍历键桶并更新过期行。先确认该路径的耗时占比，再考虑按 run 汇总失效计数。实际生产还要覆盖非零容差、未命中、同时间戳重复和一侧进度停滞。千万行 4T 相对发布版从 618.33 到 634.44 ms，判定不确定。

## 建议的验证顺序

1. 若作业有高扇出或内存告警，先做 Join 的输出块生命周期。保留窄表、宽表、宽表慢消费者三项直接对照，验证在相同输出量下首次 emit 的驻留量会随在途块数受限。
2. 若以金融因子为主，先做 RSI 三个输入类型对照。确认结果、状态布局和热路径后再选择裁剪或扩展准入。常见 SMA 已有[按实体的历史复用](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/state/table/core.rs#L2055)，[有序执行优先尝试 slab](https://github.com/wegamekinglc/calc-flow/blob/506694c0f4f45c59cdaec716a7aba195dadcf999/crates/calc-flow/src/operator/rolling/ordered_stream.rs#L495)。继续优化时先看各分支实际命中率。
3. 若目标是在线尾延迟，用热态 64 行作主例、6,400 行作摊销对照，分离回调和进度开销。若目标是吞吐，先测窗口分片和乱序回退。两种目标分开验收，保留输出逐值校验、资源峰值和完整的检查点语义。

以上为后续独立实验的建议。每项改动执行前固定基线、候选、样本数和预算。当前结论来自已完成的定时样本、明确标出的专项实验、源码和两次不计时核对。
