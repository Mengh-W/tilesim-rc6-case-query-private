---
name: ascend-c-a5-operator-modeling
description: 依据 Ascend C 的 host tiling 和 kernel，在 TileSim 中建立、检视或修复 A5/Ascend 950 算子工程性能模型，并用 trace、CAModel 或硬件实测定位预测偏差。
---

# A5 算子工程性能建模

从目标 SoC 上实际可达的 kernel 路径出发，建立能从 TileSim 工程算子入口运行的模型。新建模型按下列顺序工作。检视已有模型时，从受影响的分支开始。分析预测偏差时，先保存同一 case 的修改前结果。

1. **确定建模范围。** 固定算子源码版本、目标硬件和输入，说明本次覆盖固定 case 还是通用输入域。列出 host 能选中的 kernel 分支、拒绝条件和代表用例。[基线与分支](references/modeling_checklist.md#从公开输入追到-kernel)
2. **从源码推导工作量。** 对每个支持分支，列出分核、分块、计算阶段、搬运路径和跨阶段共享的缓冲，给出整块与尾块的预期次数和字节数，并核对每核各存储层的峰值占用。确定哪些调用有现成模型、哪些仍有缺口。[调用与数据流](references/modeling_checklist.md#把-kernel-翻译成建模清单) · [Vector 与 VF 工作量](references/vf_semantic_alignment.md#工作量与后端覆盖)
3. **实现 DSL 与 Wrapper。** 一个 task 描述一段可按数据分块调度的 kernel 工作。在任务体内表达搬运与计算，在任务之间表达数据交接。按用到的完整 API 名查通用参考。Wrapper 将公开输入和 tiling 绑定到 DSL 入口、符号和核映射。Ascend C 算子必须显式设置 `CostModelSelection(suite=CostModelSuite.ASCEND_C_API, fallback_suite=None)`。[DSL API 名称索引](../../reference/dsl_api_reference.md#api-名称索引) · [A5 算子建模示例与常见错误](references/dsl_modeling_examples.md) · [Wrapper 与注册](references/modeling_checklist.md#接入-wrapper) · [仓库变更边界](../../../AGENTS.md#3-变更边界)
4. **逐分支验证模型。** 从真实入口运行代表用例，验证输入分派、指令与流量、尾块和缓冲复用。用多块 trace 检查生产、消费及覆盖顺序，记录缺失的工作与后端诊断。[用例与 trace](references/validation.md#从入口验证分支)
5. **对照参考并交付。** 有 CAModel 或实测数据时，先定位首个能解释偏差的阶段，再比较总时延。交付可复现的用例、运行结果、证据覆盖的结论和仍未验证的分支。[对比与交付](references/validation.md#用同一-case-定位偏差)
