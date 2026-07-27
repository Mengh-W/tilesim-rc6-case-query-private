# aclnnLayerNorm Torch Modeling Audit

## 通路结论
- 通路分类：`op_mapper reachable`，并且 `golden_adapter reachable`。`torch.nn.functional.layer_norm` 导出为 `aten.layer_norm.default`，`torch.ops.aten.native_layer_norm.default` 导出为 `native_layer_norm`，二者都归一化为 tilesim 的 composite expansion。
- pytorch_examples 是否可达：未在 `/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 找到直接示例。
- golden_adapter 是否可达：ATK_CIDA 的 `/Users/zzh/Documents/ATK_CIDA-main/gdd/opp_test/api_execute/regularize/aclnnLayerNorm/gdd_exec_LayerNorm_Accu.py:13` 注册 `LayerNorm`，核心 golden 在同文件 `:31` 调用 `torch.ops.aten.native_layer_norm`。
- op_mapper/expansion 是否可达：`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:243` 到 `:252` 会把已注册 expansion 归类为 `OpKind.COMPOSITE`；`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/layer_norm.py:91` 到 `:98` 注册了 `layer_norm` 和 `native_layer_norm`。
- 是否仅存在后端 OpType：否。虽然 `/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/layer_norm.py` 也有孤立 `OpType.LayerNorm` DSL，但 torch chain 实际不依赖这条旧 DSL。
- 别名/命名判断：`aten.native_layer_norm.default` 通过 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:256` 到 `:266` 归一化为 `native_layer_norm`；`aten.layer_norm.default` 归一化为 `layer_norm`。

## Golden/示例入口

ATK_CIDA golden 入口把 `input`、`weightOptional`、`biasOptional` 转为 `torch.float` 后调用 `torch.ops.aten.native_layer_norm(input, normalizedShape, weightOptional, biasOptional, eps)`，再把三个输出转回 `originDtype`。这说明 `aclnnLayerNorm` 的 golden 数学语义是标准 LayerNorm 三输出：

- `out = (x - mean) * rstd * weightOptional + biasOptional`
- `mean = E[x]`
- `rstd = 1 / sqrt(Var[x] + eps)`

## tilesim 当前建模数学语义

当前 expansion 在 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/layer_norm.py:51` 到 `:88`：

- `normalized_shape` 从 kwargs 或 `_args` 读取；归约轴取输入末尾 `len(normalized_shape)` 个维度，见 `:10` 到 `:28`。
- `mean/rstd` 输出 shape 优先使用 FX 节点记录的 `output_shapes[1:3]`，否则按归约轴 keepdim 后的形状生成，见 `:55` 到 `:56`。
- `reduce_count = prod(normalized_shape)`，作为均值和方差分母，见 `:54`。
- op chain：
  `REDUCE_SUM -> DIVS -> BROADCAST -> SUB -> MUL -> REDUCE_SUM -> DIVS -> ADDS -> RSQRT -> BROADCAST -> MUL -> MUL(weight) -> ADD(bias)`。
- 三输出场景会把 `node.outputs[1]`、`node.outputs[2]` 分别作为 `mean` 和 `rstd`，见 `:58` 到 `:59`。
- dtype 采用 FX 节点输出 dtype：`out` 用 `output_dtypes[0]`，`mean/rstd` 用 `output_dtypes[1:3]`，缺省为 `FP32`，见 `:60` 到 `:62`。

以 `input=(2,32,128) fp16`、`normalized_shape=[128]`、`weight/bias=(128) fp16`、`eps=1e-5` 为例，导出的 `native_layer_norm` 在 tilesim 中被识别为 `COMPOSITE`，归约轴为 `(2,)`，`out` 为 `(2,32,128)`，`mean/rstd` 为 `(2,32,1)`。

## CANN 源码核心数学语义

本地 CANN 源码在 `/Users/zzh/Documents/ops-nn/norm/layer_norm_v4/docs/aclnnLayerNorm&aclnnLayerNormWithImplMode.md:30` 到 `:44` 给出同一公式：

- `out = (x - E[x]) / sqrt(Var[x] + eps) * weightOptional + biasOptional`
- `meanOutOptional = E[x]`
- `rstdOutOptional = 1 / sqrt(Var[x] + eps)`

shape 约束也和 tilesim expansion 对齐：`input` 为 `[A1,...,Ai,R1,...,Rj]`，`normalizedShape` 为 `[R1,...,Rj]`，`mean/rstd` 为 `[A1,...,Ai,1,...,1]`。文档在 `:121` 到 `:135`、`:181` 到 `:195` 描述了这些规则；op_api 在 `/Users/zzh/Documents/ops-nn/norm/layer_norm_v4/op_host/op_api/aclnn_layer_norm.cpp:218` 到 `:257` 做右对齐 shape 校验。

实现上，`aclnnLayerNormGetWorkspaceSize` 默认调用 `implMode = HIGH_PRECISION`，见 `/Users/zzh/Documents/ops-nn/norm/layer_norm_v4/op_host/op_api/aclnn_layer_norm.cpp:484` 到 `:492`。V4 L0 算子先分配与输入 dtype 一致的 `output`，以及 `DT_FLOAT` 的临时 `meanOut/rstdOut`，见 `/Users/zzh/Documents/ops-nn/norm/layer_norm_v4/op_host/op_api/layer_norm_v4.cpp:32` 到 `:43`；ACLNN wrapper 末尾再把三路结果 cast 到用户提供的输出 dtype，见 `/Users/zzh/Documents/ops-nn/norm/layer_norm_v4/op_host/op_api/aclnn_layer_norm.cpp:453` 到 `:476`。kernel 侧 Welford 分支使用 `float` 缓冲维护 `mean/variance/rstd`，见 `/Users/zzh/Documents/ops-nn/norm/layer_norm_v4/op_kernel/arch35/layer_norm_v4_welford.h:117` 到 `:145`、`:237` 到 `:274`。

## 差异分析
- 差异等级：`P2`。公式、输出数量、末尾归约轴、keepdim 形状、weight/bias 仿射都能对上；当前模型没有细分 CANN 的 V3/V4、Welford/two-pass、`implMode`、非连续输入 `Contiguous`、空 tensor 特殊值等执行分支。
- 缺失语义：没有显式建模 `Contiguous`、可选 weight/bias 缺省时 CANN 内部构造全 1/全 0 tensor、`M==0/N==0` 空 tensor 分支、`implMode=KEEP_FP16` 低精度分支。
- 对建模的影响：常规非空、显式 `weight/bias` 的 torch-chain LayerNorm 语义已经足够；缺失项主要影响特殊边界和更细粒度成本，不影响主公式。

一个需要保留的 dtype 风险：本机真实 PyTorch CPU 调用 `torch.ops.aten.native_layer_norm.default` 在 fp16/bf16 输入下三输出 dtype 都是低精度；tilesim 的 `torch.export` 路线记录 `native_layer_norm` 的 `mean/rstd` 为 `FP32`，并且现有 `/Users/zzh/Documents/tilesim/tests/ut/core/frontend/adaptor/pytorch/test_ir_builder_tuple_getitem.py` 已覆盖这一约定。CANN V4 内部也确实使用 `float` 临时 `mean/rstd`，ACLNN wrapper 最终再 cast 到用户输出 dtype。因此本轮不把 expansion 强行改成低精度输出，避免破坏当前 torch frontend 约定。

## 修改方案
- 修改文件：仅新增本报告 `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_layer_norm_torch_modeling.md`。
- 新 op chain：无代码修改，仍为 `REDUCE_SUM -> DIVS -> BROADCAST -> SUB -> MUL -> REDUCE_SUM -> DIVS -> ADDS -> RSQRT -> BROADCAST -> MUL -> MUL -> ADD`。
- 兼容性说明：保持 `layer_norm` 和 `native_layer_norm` 两个 expansion 入口，不调整 op_mapper、不调整 dtype 传播、不触碰工程模型。

## 新老建模对比
- shape/dtype/attrs：`input=(2,32,128) fp16`，`weight=(128) fp16`，`bias=(128) fp16`，`normalized_shape=[128]`，`eps=1e-5`。
- 旧建模链路：当前仓库已有 semantic expansion，`native_layer_norm` 和 `layer_norm` 都可达。
- 旧建模 latency：`0.2314752252252252 us`。
- 新建模链路：未修改，与旧建模链路一致。
- 新建模 latency：`0.2314752252252252 us`。

## 结论/待确认

`aclnnLayerNorm` 在 torch chain 中不是缺建模：`native_layer_norm` 与 `layer_norm` 已经能通过 expansion 建成标准 LayerNorm 数学链，和 ATK_CIDA golden/CANN 公式一致。本轮不建议修改建模代码。

待确认项是特殊分支：如果后续用户重点关注 `mean/rstd` 作为 ACLNN 最终输出的低精度 dtype、`implMode=KEEP_FP16`、空 tensor、或无 `weight/bias` 的 ACLNN 内部 fill 成本，可以单独建一个更窄的审计项处理。

## 验证记录
- `py_compile`：`/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/layer_norm.py core/frontend/adaptor/pytorch/op_mapper.py` 通过。
- export smoke：`torch.ops.aten.native_layer_norm.default` 导出为 `native_layer_norm`，`classify_op(native_layer_norm)=OpKind.COMPOSITE`。
- roofline smoke：`native_layer_norm` 和 `torch.nn.functional.layer_norm` 两条入口在上述 shape 下 latency 均为 `0.2314752252252252 us`，mapping record 为 `support_level='semantic'`。
- pytest：`/opt/anaconda3/envs/ZZH/bin/python -m pytest ...` 失败，原因是当前 conda 环境 `No module named pytest`。
