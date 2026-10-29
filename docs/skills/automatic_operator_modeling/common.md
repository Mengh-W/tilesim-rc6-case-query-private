# 自动化算子建模通用指南

## 适用场景

- 将旧版 DSL 工程可达算子迁移到新 DSL。
- 基于外部实现补齐或修正 TileSim 算子模型。
- 为新增算子实现工程可达模型或理论极限模型。
- 对已有模型做精度修正、trace 对齐、TileOp 拆分和后端 costmodel 接入。

## 核心原则

1. **先确认后端支撑，再写前端 DSL**
   - 前端可以表达很多 TileOp，但只有后端有真实 costmodel 或明确占位策略时，模型才可以进入主路径。
   - 新增 DSL op 前必须确认：是否有对应 TileOp costmodel、是否是 placeholder、是否需要在文档中登记。
   - 未支撑的 op 不允许静默 fallback 到任意常数时间；如果必须占位，代码和文档都要标注 TODO 与限制。

2. **DSL 语义优先对齐真实执行意图**
   - 旧 DSL 只作为参考，不要求逐行还原；如果旧写法明显不符合硬件或 tilelang/PyPTO lowering 逻辑，应修正。
   - 不为了兼容旧 API 增加额外语法分支。

3. **TileOp 表达保持简单**
   - 当前公开 DSL 用 `T.copy` 表达搬运/fixpipe，用 `T.compute.xxx` 表达计算 TileOp，用 `T.sync.xxx` 表达显式同步。
   - `T.xxx` 顶层只保留结构化 DSL 或高阶语义入口，例如 `T.Tensor`、`T.task`、`T.serial`、`T.ceildiv`、`T.Pipe`、`T.QueuePipe`、`T.BroadcastPipe`。
   - 如果一个调用会生成可计时硬件事件，必须能 lowering 到明确的 TS-MIR op，并有真实 costmodel 或明确 placeholder 标记。

4. **工程可达模型要表达调度与同步**
   - 使用 Task/SubTask/Channel/Buffer 关系表达生产者消费者，而不是依赖复杂 workspace 地址反推。
   - 对 NPU CV group，明确 AIC、AIV0、AIV1 的 lane 关系。
   - AIC push 一次、AIV 多 lane pop 多次时，用 channel token 或 multicast/consumer 计数表达同步语义。
   - 跨 AIC/AIV task 的中间结果禁止只用裸 GM tensor 猜依赖；必须用 `T.Pipe`/`T.QueuePipe`/`T.BroadcastPipe` 的 `push/pop` 建模同步。真实搬运用 `T.copy(..., pipe[...])` / `T.copy(pipe[...], ...)` 表达。

5. **理论极限模型不强制表达 Task**
   - 理论极限关注数据量、计算量、cache 复用和 roofline 式下界。
   - 如果 Task 对理论极限没有意义，不要为了统一形式强行暴露给用户。
   - 但内部仍可复用 TS-MIR/Event/Eval 的部分数据结构，前提是不会增加用户建模成本。

## 通用建模流程

### 1. 收集参考实现

优先级：

1. 外部权威源码，例如 tilelang-ascend 或 PyPTO-lib。
2. TileSim 新 DSL 已迁移算子。
3. TileSim 旧 DSL 算子。
4. 旧版非 DSL 工程可达模型。
5. profile/CAModel trace 和真实 profiling 数据。

分析重点：

- 算子 shape、dtype、layout、输入输出语义。
- block/tile 大小和分核方式。
- 每个阶段的搬运数据量。
- 每个阶段的计算 TileOp 类型和次数。
- AIC/AIV/MIX task 的同步关系。
- 是否存在 Q/K/V/cache 等常驻数据或复用。

### 2. 判断模型类型

工程可达模型：

- 需要表达实际 tile、搬运、计算、同步、资源串并行。
- 输出应能生成 trace，用于和 CAModel 或 profile 对齐。
- 适合瓶颈定位、流水调优、离线调参。

理论极限模型：

- 只表达必要的数据量和计算量。
- 后端负责 cache 复用和 roofline 组合。
- 适合快速估算理论下界、比较硬件配置、筛选性能甜点。

### 3. 检查 TileOp 与 costmodel

新增或迁移算子前，先建立 TileOp 清单：

| 项 | 需要确认的内容 |
| --- | --- |
| DSL 写法 | 是否统一为 `T.compute.xxx` / `T.copy` / `T.sync.xxx` 等当前公开 DSL。 |
| 类型 | copy / vector / cube / reduce / broadcast / sync / placeholder / approximation。 |
| 后端 | 是否有真实 costmodel，或是否明确标记为 placeholder/approximation。 |
| 架构 | 是否区分 910B1、910B2、910B4 等。 |
| 版本 | 是否默认选择最高版本。 |
| 文档 | 是否已更新 TileOp matrix，并刷新自动覆盖表。 |

如果发现 DSL 中有 `T.add`、`T.reduce_sum` 等旧式顶层可计时写法，应迁移为 `T.compute.add`、`T.compute.reduce_sum` 等统一形式。

修改 TileOp costmodel 或 registry metadata 后，运行：

```bash
PYTHONPATH=. python scripts/maintenance/generate_tileop_coverage.py
PYTHONPATH=. python scripts/maintenance/generate_tileop_coverage.py --check
```

### 4. 实现 DSL

工程可达 DSL 建议结构：

- 用 `T.task(...)` 表达外层调度域。
- 用 task 属性表达 `AIC`、`AIV`、`MIX`，不要额外引入无意义的 Scope 层。
- 用 `T.alloc.l1/l0a/l0b/l0c/ub` 表达 L1、L0A、L0B、L0C、UB 等局部存储。
- 用 `T.Pipe` / `T.QueuePipe` / `T.BroadcastPipe` 的 `push/pop` 表达 CV 间同步；用 `pipe[...]` 表达 pipe workspace 的 copy 地址。
- 用 `T.copy`、`T.compute.gemm/mmad/exp/reduce_sum` 等表达实际硬件事件。

如果参考写法里存在 lowering 后才出现的指令，不要盲目假设高阶 DSL 一定一一对应硬件指令。需要通过 trace 或 generated source 确认。

### 5. 实现后端映射

每个 DSL op lowering 到 TS-MIR 后，应能明确映射到：

- resource：AIC CUBE/MTE/FIXPIPE 或 AIV VEC/MTE。
- component：copy、vec、cube、fixpipe、sync 等。
- costmodel key：TileOp 名称 + arch name + version。
- memory location：GM/L1/L0A/L0B/L0C/UB 等。
- region：offset、size、dtype，用于依赖和数据量分析。

不确定的 op 先不要混入真实模型；可放入 placeholder，并在 `docs/development/known_issues.md` 或 TileOp matrix 中记录。

## 验证流程

### 1. 单算子 smoke

最低要求：

- DSL 能 lowering 到 TS-MIR。
- TS-MIR verifier 通过。
- Eval 返回 `latency > 0`。
- trace 能导出 chrome tracing JSON。
- 结果中能看到预期 resource，例如 AIC CUBE、AIV VEC、MTE、FIXPIPE。

### 2. 指令数量对齐

与外部 trace/CAModel/profile 对比时，优先看数量：

1. MMAD / CUBE 指令数。
2. FIXPIPE 指令数，只关注有效搬出，例如 `FIX_L0C_TO_DST`。
3. VEC 指令数，例如 exp、muls、adds、reduce、broadcast。
4. MTE 指令数，区分 MTE1/MTE2/MTE3。
5. BAR、cross、纯同步指令可先忽略，除非它们影响关键路径建模。

数量不一致时，先解释原因，再考虑修模型。不要先调时间系数。

### 3. 数据量对齐

搬运类 TileOp 必须核对数据量：

- GM -> L1/UB。
- L1 -> L0A/L0B。
- L0C -> GM/UB。
- UB -> GM。
- 是否重复搬运、是否有 cache 复用、是否有常驻数据。

对于理论极限模型，要确认拆分 reduce、broadcast、elementwise 后不会破坏 cache 复用假设，避免凭空增加数据搬运。

### 4. 组件时间对齐

数量和数据量基本合理后，再比较时间：

- 每个 component 的无 overlap 总时间。
- 每条 pipeline 的 busy time。
- E2E latency。
- overlap 是否符合预期。

CAModel 看到的组件时间可能包含 overlap 或等待，需要先确认统计口径。TileSim 的 component latency 应尽量输出 busy time 和 critical path contribution。

## Trace 要求

导出 chrome tracing JSON 时，建议保持稳定展示顺序：

- 每个 CV group 内按 `AIC`、`AIV0`、`AIV1` 展示。
- AIC pipeline 顺序：`MTE2`、`MTE1`、`CUBE`、`FIXPIPE`。
- AIV pipeline 顺序：`MTE2`、`VEC`、`MTE3`。
- thread 名称建议使用 `[AIC] MTE1`、`[AIV0] VEC` 这类可读标题。
- 事件中尽量包含依赖信息，至少包括 resource、RAW/WAR/WAW、channel、barrier、task_order。

## 文档更新要求

凡是新增或修改 TileOp，必须同步检查：

- `docs/reference/tileop_dsl_costmodel_matrix.md`
- `docs/reference/tileop_dsl_costmodel_matrix_cn.md`
- `docs/development/known_issues.md`
- 相关算子 README 或迁移说明。

凡是发现旧模型 bug、placeholder、未接 costmodel、trace 口径差异，应记录到已知问题，避免下一次 agent 重复排查。

## 交付标准

完成一个算子迁移或新增时，应至少提供：

- 新 DSL 算子实现路径。
- 参考源码路径。
- 一键运行脚本或 pytest case。
- smoke 结果。
- 与旧模型或 CAModel/profile 的数量、数据量、时间对比。
- 如存在差异，给出明确解释或 TODO。
