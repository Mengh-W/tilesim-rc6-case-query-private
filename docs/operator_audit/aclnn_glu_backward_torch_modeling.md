# aclnnGluBackward Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `pytorch_examples reachable`，但 direct `aten.glu_backward` 为 `unsupported`；修改后为 `op_mapper reachable`，通过 `glu_backward` composite expansion 可达。
- pytorch_examples 是否可达：可达，`/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples/test_atk_glu_backward.py:14` 手写 `chunk -> sigmoid -> mul -> sub -> mul -> cat`。
- golden_adapter 是否可达：ATK_CIDA golden 源存在，`/Users/zzh/Documents/ATK_CIDA-main/gdd/opp_test/api_execute/activate/gdd_exec_aclnnGluBackward.py:21` 直接调用 `torch.ops.aten.glu_backward`；本轮未改 golden_adapter，只补 torch op_mapper direct ATen 路径。
- op_mapper/expansion 是否可达：修改前 `classify_op("glu_backward")` 为 `None`，strict 模式报 `Unsupported PyTorch op: 'glu_backward'`；修改后 `classify_op("glu_backward") == OpKind.COMPOSITE`。
- 是否仅存在后端 OpType：否。这里不是后端孤立能力问题，而是 torch frontend 缺少 direct ATen 映射。
- 别名/命名判断：`torch.export` 将 `torch.ops.aten.glu_backward.default(gradOut, self, dim)` 规范化为 `glu_backward`，无需额外 `ATEN_ALIASES`。

## Golden/示例入口

示例入口 `/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples/test_atk_glu_backward.py:14` 的数学式为：

- `a, b = chunk(self, 2, dim=-1)`
- `sig_b = sigmoid(b)`
- `grad_a = grad_out * sig_b`
- `grad_b = (a - a * sig_b) * (grad_out * sig_b)`
- `out = cat([grad_a, grad_b], dim=-1)`

ATK_CIDA golden 源 `/Users/zzh/Documents/ATK_CIDA-main/gdd/opp_test/api_execute/activate/gdd_exec_aclnnGluBackward.py:21` 调用 direct ATen：`torch.ops.aten.glu_backward(gradOut, self, dim=dim)`。这说明 direct `glu_backward` 应该在 torch-chain 中有入口，而不应只依赖手写示例展开。

## tilesim 当前建模数学语义

修改前：

- 手写 PyTorch 示例可运行，导出后 `chunk` 是 metadata，`sigmoid` 展开为 `MULS(-1) -> EXP -> ADDS(1) -> DIVS(1)`，然后走 `MUL -> MUL -> SUB -> MUL -> ASSEMBLE`。
- direct `aten.glu_backward.default` 导出为单个 `glu_backward` 节点，但 `op_mapper.py` 没有 direct map 或 expansion，strict 模式失败。
- 旧 direct 链路无 latency，因为建模缺失；手写示例 latency 为 `0.165372 us`。

修改后：

- 新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/glu_backward.py:18`，注册 `@register_expansion("glu_backward")`。
- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py:29` 自动导入该 expansion。
- 对 `fp16` direct ATen 输入按 A2 源码补 `CAST` 到 `FP32`，计算后再 `CAST` 回输出 dtype；非 `fp16` 保持原 dtype 计算。
- 拆分沿 `dim` 归一化后的正轴建两个 `VIEW`，半维 shape 为 `self_shape[dim] / 2`，最终用 `ASSEMBLE(axis=dim)` 拼回 `self` 的 shape。

## CANN 源码核心数学语义

CANN 文档 `/Users/zzh/Documents/ops-nn/activation/glu_grad/docs/aclnnGluBackward.md:35` 给出：

- `out = [a_grad, b_grad]`
- `sig_b = sigmoid(b)`
- `a_grad = grad_out * sig_b`
- `b_grad = a_grad * (a - a * sig_b)`

约束来自同一文档 `/Users/zzh/Documents/ops-nn/activation/glu_grad/docs/aclnnGluBackward.md:91`：

- `gradOut` 与 `self` dtype 一致。
- `self` 在 `dim` 维可被 2 整除。
- `gradOut` 在 `dim` 维大小为 `self` 的一半。
- `out` shape/dtype 与 `self` 一致。
- `dim` 范围为 `[-self.dim, self.dim - 1]`，维度数不超过 8。

CANN op_api 源 `/Users/zzh/Documents/ops-nn/activation/glu_grad/op_api/aclnn_glu_backward.cpp:38` 注释明确 A2 路径为 `SplitV + Sigmoid + Mul + Sub + ConcatD`，A5 路径为单 `GluGrad` kernel。A2 的具体公式在 `/Users/zzh/Documents/ops-nn/activation/glu_grad/op_api/aclnn_glu_backward.cpp:198` 到 `:228`：`SplitV(self)` 后对后半部分做 `Sigmoid`，再计算 `aGrad`、`a * sig_b`、`a - a * sig_b`、`gradB`。`/Users/zzh/Documents/ops-nn/activation/glu_grad/op_api/aclnn_glu_backward.cpp:231` 到 `:248` 使用 `ConcatD` 拼接输出。

此外，A2 路径在 `/Users/zzh/Documents/ops-nn/activation/glu_grad/op_api/aclnn_glu_backward.cpp:188` 到 `:193` 对 `float16` 输入 cast 到 `float`，在 `:241` 到 `:243` cast 回 `float16`；分支选择在 `:306` 到 `:310`，Regbase 且非 double 走 A5 单 kernel，否则走 A2 分解路径。

## 差异分析
- 差异等级：P0/P3。P0 是 direct `aten.glu_backward` 完全 unsupported，无法得到输出建模；P3 是已有手写示例可绕开 direct op，但不能覆盖 ATK_CIDA golden 的 direct 调用。
- 缺失语义：缺少 direct `glu_backward` 的 split/sigmoid/mul/sub/concat 建模；缺少 CANN A2 `fp16 -> fp32 -> fp16` cast 细节。
- 对建模的影响：ATK_CIDA direct golden 和用户直接写 `torch.ops.aten.glu_backward` 时会失败；手写示例 latency 偏少，因为它没有表达 A2 fp16 cast。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/glu_backward.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：
  - `fp16`: `CAST -> CAST -> VIEW -> VIEW -> MULS -> EXP -> ADDS -> DIVS -> MUL -> MUL -> SUB -> MUL -> ASSEMBLE -> CAST`
  - 非 `fp16`: `VIEW -> VIEW -> MULS -> EXP -> ADDS -> DIVS -> MUL -> MUL -> SUB -> MUL -> ASSEMBLE`
- 兼容性说明：只新增 `glu_backward` expansion，不改变 forward `glu` 现有 coarse direct `MUL` 建模，也不触碰 engineering model。`VIEW` 用于表示 split 形状语义，`ASSEMBLE` 对齐 CANN `ConcatD`。

## 新老建模对比
- shape/dtype/attrs：`gradOut=(2, 32, 64) fp16`，`self=(2, 32, 128) fp16`，`dim=-1`。
- 旧 direct 建模链路：`glu_backward` unsupported，strict 模式报 `Unsupported PyTorch op: 'glu_backward'`。
- 旧 direct latency：不可用。
- 旧手写示例链路：`sigmoid(MULS -> EXP -> ADDS -> DIVS) -> MUL -> MUL -> SUB -> MUL -> ASSEMBLE`。
- 旧手写示例 latency：`0.165372 us`。
- 新 direct 建模链路：`CAST -> CAST -> VIEW -> VIEW -> MULS -> EXP -> ADDS -> DIVS -> MUL -> MUL -> SUB -> MUL -> ASSEMBLE -> CAST`。
- 新 direct latency：`0.202128 us`。

## 结论/待确认

本轮修改有本地 CANN 源码和 ATK_CIDA golden 依据，不属于无源码新增建模。`aclnnGluBackward` 的 direct torch-chain 现在可达，数学公式与 CANN 文档和 A2 分解路径一致，并补上了 `fp16` A2 cast 细节。

残余风险：A5 Regbase 的单 `GluGrad` kernel 在源码中是 fused 实现，tilesim 这里仍用 A2 basic-op 分解来表达数学和理论成本；这比 unsupported 更可用，但不是 A5 fused kernel 的精确成本模型。未进行在线搜索，因为本地 `ops-nn` 源码已覆盖该算子。
