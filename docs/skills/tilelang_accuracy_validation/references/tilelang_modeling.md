# 从 TileLang kernel 建立 TileSim 工程模型

选定一个真实 kernel case，保留 TileLang 源码版本、shape、dtype、layout、tile 尺寸、block 数、SoC 和编译选项。用同一 case 的生成代码核对高阶调用，再用 CAModel 指令或设备 profile 确认实际工作量。生成代码缺失时，标明仍需核对的映射。

| TileLang 或生成代码中的工作 | TileSim 表达 | 核对点 |
| --- | --- | --- |
| 独立调度的 block 或阶段 | `T.task(..., grid=..., core_type=...)` | 按真实 kernel 的 AIC、AIV、MIX 执行范围和 lane 选择。grid 的笛卡尔积给出 subtask 数 |
| 同一 block 内顺序遍历 K 块等工作 | `for k in T.serial(...)` | 迭代复用当前实例；尾块长度、累加初值与源码一致 |
| 局部存储、分块拷贝及 layout transform | `T.alloc.*`、带源和目的区间的 `T.copy` | 生成代码可能把一次高阶 copy 拆成多次搬运。核对每级存储位置及字节数 |
| 高阶 GEMM 或向量调用 | `T.compute.gemm` 或对应计算原语 | 例如检查 L1→L0 搬运、MMAD 次数、写回及融合。已由后端覆盖的步骤只计一次 |
| 跨 task 的生产与消费 | 具名数据 pipe、`pipe[...]`、`push/pop` | 一个逻辑读者用 Queue，多个读者用 Broadcast。检查真实读者数、缓冲槽数和 CV group 绑定 |

对 FlashAttention，可依据生成代码把 QK、Softmax、PV 和 update 分配到 task，并数出每个逻辑 token 的生产和读取。如果核内协同构成一个真实调度单元，可用 MIX。以阶段为单位做调度探索时，在报告中给出阶段划分及其与原 kernel 的对应关系。[DSL API](../../../reference/dsl_api_reference.md) · [CV pipe 实例](../../../guides/cv_pipe_modeling_guide.md)

将 TS-MIR 和 trace 的 subtask 数、各类指令数、每条指令的数据量与目标 case 对齐，再比较依赖、组件 busy time 和端到端时延。采集与 L0–L6 对照步骤见 [TileLang 精度验证](../SKILL.md)。
