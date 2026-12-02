# DAL-591 测量协议

三个执行路径都接收相同的 loopback WebSocket NDJSON 帧，运行整数过滤投影
`SELECT id, x * 2 + 1 AS y FROM events WHERE k < 8`，将结果逐行写到 stdout。
基准为 calc-flow 的 `TableExpr.stream` 和 Python/PyArrow 适配。候选复用同一 Rust
StreamingRunner 和得知精确 Arrow schema 的 ExpressionOperator，以拉取式 Rust
WebSocket source 和 Rust NDJSON sink 替代 Python 适配。Arroyo v0.15.0 是直接对照。

| 场景       | 输入                    | 设计问题                       |
| ---------- | ----------------------- | ------------------------------ |
| 稀疏单行   | 192 帧 × 1 行，间隔 2ms | 固定热路径成本及稀疏批提交延迟 |
| 小批突发   | 32 帧 × 512 行，零间隔  | 批量 codec 与调度后的积压/吞吐 |

每场景六轮，每轮包含三条路径。六轮各采用一个不同的运行顺序。每次独立启动进程，
以同形状的预热帧得到首个输出后计时。Arroyo 固定并行度 1，source 行数阈值等于帧行数，
linger 为 100ms。两条 calc-flow 路径禁用 watermark 和检查点，Arroyo 计时阶段的
检查点间隔为 1 小时。
Rust release 对两条 calc-flow 路径均关闭 LTO、设置 16 个 codegen unit，以缩短单次
验证构建。构建不计入测量预算。

观察器在 WebSocket 发送前记录时钟，在 stdout 等到完整行时停止该行时钟。逐行核对
键、值、顺序和数量。输出全部可见前保持源开放，以排除 EOF 驱动的提交。报告逐输出
P50/P95/P99 和首个有效输出。突发吞吐按输入行数除以第一帧发送至末个有效输出的墙钟。
稀疏场景的吞吐受发送间隔限制，仅比较延迟。记录每轮样本与成对比值的中位数。
这些统计用于 POC 评估，主机负载和调度可能改变结果。

正式采集总预算 600 秒，含启动、预热、语义核对、退出和一次单轮冒烟。候选的验证目标
是在两个场景通过完整输出核对，且相对 Python 基准稀疏 P95 下降、突发吞吐提高。
Arroyo 用于定位差距，无追平门槛。发生失败时记录并修复具体原因，保持原定正式样本数。
