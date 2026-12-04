# TileSim 算子建模指南

先确定要回答的问题。估算具体 kernel 在指定架构和 tiling 下的执行时间时，走工程模型。估算给定公式、shape 和 dtype 下的计算量、访存量与性能上限时，走理论模型。

| 输入 | 建模入口 | 先读 |
| --- | --- | --- |
| Ascend C kernel、host tiling 和目标 SoC | `ops/eng/<op>/<arch>/` | [A2/A3 建模](../skills/ascend_c_a2a3_operator_modeling/SKILL.md) 或 [A5 建模](../skills/ascend-c-a5-operator-modeling/SKILL.md) |
| TileLang 源码、生成代码和运行 case | 工程模型 | [TileLang 到 TileSim 的对应关系](../skills/tilelang_accuracy_validation/references/tilelang_modeling.md) |
| PTO / PyPTO kernel、伪代码和调度 | 工程模型 | 按下节还原 tile、内存层级和依赖 |
| LaTeX 公式或算法定义 | `ops/theo/` 中的 `TheoreticalOperator` | 按理论模型一节确定张量形状和逻辑操作 |
| ATen / PyTorch 图 | PyTorch adaptor → 理论模型 | [单算子映射审计](../skills/torch_op_modeling_audit/SKILL.md) |

## 工程模型

主链路为 `EngineeringOperator` → DSL → TS-MIR → SubTaskGraph → ExecutionPlan → EventEvaluator。后端根据每条 TileOp 请求和硬件配置选择成本模型。

1. **固定一个可重现的 case。** 记录算子来源与版本、输入输出 shape/dtype/layout、SoC、分支、tiling、核数和比较对象。在 `operator.py` 中绑定动态符号和核映射。若只有 PTO 伪代码，分别记录已给出的 tiling 和为运行而假定的值。
2. **从 kernel 还原每个 tile 的工作。** 列出分块轴、多级 tiling、尾块、循环边界，以及每个中间量在 GM、L1、L0A/B/C、UB 间的实际读写。遇到 PTO 的 load/store/GEMM，按实际源端、目的端和累加阶段对应到搬运或计算。记录跨核交接双方及缓冲槽复用条件。
3. **在 `dsl.py` 中表达工作与依赖。** `T.task` 定义可独立调度的工作模板，每组 grid 索引产生一个 subtask。实例内顺序迭代用 `T.serial`，核类型按真实执行单元选择。显式描述实际搬运、计算和缓冲区。跨 task 的通道按每个 token 的生产者、读者和槽数选型。[DSL 编程指南](dsl_programming_guide_cn.md) · [DSL API](../reference/dsl_api_reference.md) · [CV pipe 实例](cv_pipe_modeling_guide.md)
4. **核实成本分派。** 用代表 TileOp 的操作数、dtype、字节数和 attrs 查目标架构的 handler。记录任何近似、fallback 和未覆盖分支。[TileOp registry](../costmodel/tileop_costmodel_registry.md)
5. **用同一 case 验证。** 检查 TS-MIR、grid 实例数、placement、channel 参与者、尾块与输出区间。导出 trace，对照硬件或 CAModel 的每类指令数与搬运字节，再分析组件 busy time、重叠和端到端时延。记录证据类型及尚未对齐的项。

## 理论模型

主链路为理论 DSL → TS-MIR → LogicalGraph → Roofline 估算。输出用于评估给定计算图及硬件配置下的性能上限。

1. 从公式列出标量、张量与输入输出，明确维度含义、dtype、广播轴、归约轴及结果 shape。字母大小写无法唯一确定张量阶数时，以算子定义或样例确定。
2. 将公式拆成有顺序的矩阵乘、逐元素计算、归约和视图等子表达式。标出可复用的中间值、累加精度及各操作的输出形状；区别视图和实际数据复制。
3. 参考已有理论模型，在 wrapper 绑定输入符号，用 DSL 表达逻辑数据流。对同一小 shape 手算主要 FLOPs 与读写字节，再检查 LogicalGraph 的 opcode、形状和 Roofline 结果。[理论模型示例](../../ops/theo/common/triu/dsl.py)

工程和理论模型的入口回归可分别从 `tests/ut/core/pipeline/tilesim_eng/test_dsl_to_mir_eng_sim.py` 和 `tests/ut/core/pipeline/tilesim_theo/test_dsl_to_theo_sim.py` 运行。
