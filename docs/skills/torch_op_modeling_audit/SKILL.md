---
name: torch_op_modeling_audit
description: 审计或修正单个 ATen 算子从 PyTorch adaptor 到 TileSim 理论模型的数学语义、TileOp 映射和成本输入，使用源码、golden 算例与同输入回归验证结果。
---

# Torch 单算子建模审计

1. **确定算子语义和用例。** 从 ATen 定义、算子源码和可用的 golden 提取输入输出、dtype、轴、广播、归约、边界分支及公式。若参考 CANN 实现，记录实际架构和分支。将会改变语义或成本的参数列入检查项，例如 TopK 的 `k`、`dim` 和 `largest`。
2. **跟踪 PyTorch 映射。** 从 `core/frontend/adaptor/pytorch/op_mapper.py` 定位入口。直接映射查 `DIRECT_MAP` 及相关 `DIRECT_OP_ATTRS` 提取器，组合映射查 `EXPANSIONS`。用真实调用生成 MIR，核对操作顺序、输入输出、shape、dtype 和 attrs。按相同数据层级检查视图、复制和广播。
3. **检查成本输入。** 沿 TileOpCode 找到目标架构的 handler，核对请求中的元素数、字节数、轴及控制参数。将参数从调用点显式传到需要它的 handler。例如 TopK 的排序和选择分支应依据实参。若使用 MicroAPI 对照指令组成，注明对应的源码、架构和 dtype。[TileOp registry](../../costmodel/tileop_costmodel_registry.md)
4. **按任务范围修正并验证。** 在负责该差异的映射、展开或 handler 中做最小修正。先运行相关 adaptor 用例，再以同一 shape/dtype/架构对照修改前后的 MIR 与时延。语义修复导致时延不变时，说明修正由哪项 MIR 或数值断言覆盖。[理论链路回归](../../../tests/ut/core/frontend/adaptor/pytorch/test_pipeline_to_theo.py)
5. **报告审计结果。** 写明 ATen 名称、公式、用例来源、对应映射和 TileOp、主要差异、修正位置及验证结果。若用缩小 case 或缺少目标 golden，记录覆盖范围。需要独立报告时，将本次证据和复现命令放入约定的输出目录。
