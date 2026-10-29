# 自动化算子建模 Skill

本文档目录用于指导 agent 在 TileSim 中新增、迁移、修正算子模型。目标不是机械翻译旧代码，而是在轻量 DSL/IR 能力范围内，建立可解释、可验证、可迭代的算子性能模型。

## 文件结构

| 文件 | 作用 |
| --- | --- |
| `common.md` | 所有来源通用的建模原则、TileOp/costmodel 检查、验证与交付标准。 |
| `pypto.md` | PyPTO / PyPTO-lib 来源算子的自动化建模与 CAModel 对齐经验。 |
| `tilelang.md` | tilelang / tilelang-ascend 来源算子的建模方法。 |

## 使用方式

1. 总是先读 `common.md`。
2. 如果参考实现来自 PyPTO / PyPTO-lib，再读 `pypto.md`。
3. 如果参考实现来自 tilelang / tilelang-ascend，再读 `tilelang.md`。
4. 如果一个算子同时参考多个来源，按来源分别分析，再在 TileSim DSL 中选择更接近真实执行和后端 costmodel 支撑的表达。

## 当前重点

- 新 DSL 工程可达模型：`T.task` + `T.copy` + `T.compute.*` + `T.QueuePipe/BroadcastPipe`。
- 精度校验优先顺序：指令数量 -> 搬运数据量 -> component busy time -> E2E latency。
- 对 PyPTO/CAModel，必须先确认 profiling case 是完整算子、单 kernel，还是单 logical block。
