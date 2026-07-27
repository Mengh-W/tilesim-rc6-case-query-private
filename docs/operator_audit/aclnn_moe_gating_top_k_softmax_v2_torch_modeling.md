# aclnnMoeGatingTopKSoftmaxV2 Torch Modeling Audit

## 通路结论
- 通路分类：`unsupported`。exact op `MoeGatingTopKSoftmaxV2` 在 torch chain 中没有可用入口；仓库里只存在相关但不同的后端 `OpType.MoeGatingTopK`。
- pytorch_examples 是否可达：不可达。`/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 未找到 `MoeGatingTopKSoftmaxV2`、`MoeGatingTopKSoftmax`、`moe_gating_top_k_softmax` 或用户输入的 `TioK` 变体。
- golden_adapter 是否可达：不可达。`/Users/zzh/Documents/ATK_CIDA-main` 未找到 `aclnnMoeGatingTopKSoftmaxV2`、`MoeGatingTopKSoftmaxV2` 或去掉 `V2` 后的相关 golden。
- op_mapper/expansion 是否可达：exact op 不可达。普通 PyTorch `topk` 在 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:198` 映射为 `TileOpCode.TOPK`，但这只是单个 ATen `topk`，不是 ACLNN fused op。
- 是否仅存在后端 OpType：对 exact op 否。`/Users/zzh/Documents/tilesim/core/common/entity.py:232` 只有 `MoeGatingTopK = ({"MoeGatingTopK", "FusedCastAddTopkDivKernel"}, CoreType.AIV)`；它不是 `MoeGatingTopKSoftmaxV2`。
- 别名/命名判断：用户写的 `aclnnMoeGatingTioKSoftmaxV2` 应为笔误；本地 CANN 源码和文档使用 `aclnnMoeGatingTopKSoftmaxV2`。按用户提示去掉 `V2` 搜索后，也没有找到 torch-chain exact 覆盖。

## Golden/示例入口

未找到可用于 torch/golden_adapter 路线的 ATK_CIDA golden。当前能在 torch chain 中自然出现的只是普通 PyTorch 分解模式，例如：

- `torch.softmax(x, dim=-1)` 后接 `torch.topk(..., k=k)`；
- `torch.topk(x, k=k)` 后对 `values` 做 `torch.softmax(..., dim=-1)`。

这两类模式会导出为普通 ATen 节点组合，tilesim 中分别由 softmax expansion 和 `TileOpCode.TOPK` 处理。它们可作为数学参照，但不能代表 `aclnnMoeGatingTopKSoftmaxV2` 的 fused 算子通路，因为缺少 `finishedOptional`、`renorm` 分支选择、`softmaxResultOutOptional` 条件输出，以及 `expertIdxOut` 的 `INT32` 约束。

## tilesim 当前建模数学语义

exact `MoeGatingTopKSoftmaxV2` 当前没有建模语义：没有 PyTorch example、没有 golden_adapter、没有 op_mapper/expansion、没有 exact 后端 `OpType`。

相关但不同的后端模型是 `/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/moe_gating_topk.py:13` 到 `:41` 的 `TheoMoeGatingTopK`。它的注释在 `:17` 到 `:21` 明确写为近似模型：`Sigmoid + 额外算子叠加模拟 TopK 计算量`。实际 DSL 链路为：

`MUL -> EXP -> ADD -> DIV -> MUL -> MAX -> MIN -> MUL -> STORE`

该模型要求输入、输出 shape 完全相等，见 `/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/moe_gating_topk.py:43` 到 `:53`。这与 `MoeGatingTopKSoftmaxV2` 的输出最后一维变为 `k`、并且有 `expertIdxOut`/`softmaxResultOutOptional` 多输出的语义不一致。

普通 `TileOpCode.TOPK` 的成本模型在 `/Users/zzh/Documents/tilesim/core/backend/tile_op_costmodel/plain_ops/vec_op.py:181` 到 `:188`，把 `topk/sort` 近似成 bitonic sort 和 merge stage。它可覆盖普通 `torch.topk` 的排序选择成本，但不包含 softmax、renorm、finished 行处理或可选全量 softmax 输出。

## CANN 源码核心数学语义

本地 CANN 源码路径为 `/Users/zzh/Documents/ops-transformer/moe/moe_gating_top_k_softmax_v2`。

文档 `/Users/zzh/Documents/ops-transformer/moe/moe_gating_top_k_softmax_v2/docs/aclnnMoeGatingTopKSoftmaxV2.md:18` 到 `:39` 给出核心公式：

- `renorm = 0`：先计算 `softmaxResultOutOptional = softmax(x, axis=-1)`，再计算 `yOut, expertIdxOut = topK(softmaxResultOutOptional, k=k)`。
- `renorm = 1`：先计算 `topkOut, expertIdxOut = topK(x, k=k)`，再计算 `yOut = softmax(topkOut, axis=-1)`。
- 若某一行 `finishedOptional` 为 `True`，该行 `expertIdxOut` 直接填 `num_expert`，也就是 `x` 最后一维大小。

同一文档在 `:94` 到 `:171` 描述 shape/dtype 约束：

- `x` 为 2D/3D，dtype 支持 `FLOAT16`、`BFLOAT16`、`FLOAT32`，format 为 `ND`。
- `finishedOptional` shape 为 `x_shape[:-1]`，dtype 为 `BOOL`。
- `0 < k <= x.shape[-1]`，且 `k <= 1024`。
- `renorm` 只支持 `0` 和 `1`。
- `outputSoftmaxResultFlag` 仅在 `renorm=0` 时生效。
- `yOut` shape 为 `x_shape[:-1] + [k]`，dtype 与 `x` 一致。
- `expertIdxOut` shape 与 `yOut` 一致，dtype 为 `INT32`。
- `softmaxResultOutOptional` 在输出时 shape 与 `x` 一致，dtype 为 `FLOAT32`。

host infer shape 在 `/Users/zzh/Documents/ops-transformer/moe/moe_gating_top_k_softmax_v2/op_host/moe_gating_top_k_softmax_v2_infershape.cpp:38` 到 `:60` 设置 `yOut/expertIdxOut` 的末维为 `k`，且只在 `softmaxFlag` 为真时保留 `softmaxResultOutOptional` 的完整 `x` shape，否则输出 shape 为 `(0,)`。`:79` 到 `:107` 校验 rank、`k` 和 `renorm`，`:110` 到 `:115` 设置 `yOut` dtype 跟随 `x`、`expertIdxOut=INT32`、`softmaxResultOutOptional=FLOAT`。

kernel 分支也和文档一致：

- `/Users/zzh/Documents/ops-transformer/moe/moe_gating_top_k_softmax_v2/op_kernel/moe_gating_top_k_softmax_v2_k_fullload.h:152` 到 `:210` 先用 `SoftmaxFlashV2` 计算 softmax 累积，再初始化原始列索引并执行 `TopK`。
- 同文件 `:214` 到 `:251` 处理 NaN softmax sum、`finishedOptional` 行索引填充、按 `1 / softmaxSum` 归一化 topK 值，并把输出 cast 回 `bf16/fp16`。
- 同文件 `:269` 到 `:292` 在需要第三输出时写回完整 `softmax_result = exp(x - max) * softmaxSum`。
- `/Users/zzh/Documents/ops-transformer/moe/moe_gating_top_k_softmax_v2/op_kernel/moe_gating_top_k_softmax_v2_k_renorm.h:156` 到 `:188` 是 `renorm=1` 的 `TopK(x)`，`:192` 到 `:207` 在选出的 k 个值上执行 `SoftMax`。

## 差异分析
- 差异等级：`P3`。这是通路缺失问题，不是已有 exact 建模公式错误；但相关的 `MoeGatingTopK` 后端近似模型不能当作本算子的覆盖。
- 缺失语义：缺少 fused op 入口，缺少 `renorm` 双分支，缺少 `finishedOptional` 行级索引覆盖，缺少 `softmaxResultOutOptional` 条件输出，缺少 `expertIdxOut INT32`，缺少 `yOut` 末维变为 `k` 的多输出 shape 语义。
- 对建模的影响：普通 `softmax -> topk` 或 `topk -> softmax` 可以被 tilesim 分解建模，但不能反映 ACLNN fused op 的输出数量、dtype、可选输出和 finished 行规则。把它直接映射到现有 `MoeGatingTopK` 会产生明显语义误判。

## 修改方案
- 修改文件：仅新增本报告 `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_moe_gating_top_k_softmax_v2_torch_modeling.md`。
- 新 op chain：无代码修改。exact op 仍无 torch-chain 建模；普通可比模式仍为 `SOFTMAX expansion -> TOPK` 或 `TOPK -> SOFTMAX expansion`。
- 兼容性说明：不新增 `op_mapper` alias，不复用 `OpType.MoeGatingTopK`。原因是没有 torch frontend 节点能自然对应 `aclnnMoeGatingTopKSoftmaxV2`，而相关后端模型的 sigmoid/topk 近似与 softmax/topk V2 语义不等价。

## 新老建模对比
- shape/dtype/attrs：exact CANN 语义可取 `x=(3,4) fp16`、`finishedOptional=(3) bool`、`k=2`、`renorm=0/1`、`outputSoftmaxResultFlag=true/false`。
- 旧建模链路：exact op 无链路，latency 不适用。
- 旧建模 latency：`N/A`。
- 新建模链路：未修改，exact op 仍无链路，latency 不适用。
- 新建模 latency：`N/A`。

普通 PyTorch 可比模式的 smoke 结果仅作旁证，不视为 exact op 覆盖：

- `softmax(x, dim=-1) -> torch.topk(..., k=2)`，`x=(3,4) fp16`：导出为 `softmax` composite 加 `topk` direct，latency 为 `0.1608220720720721 us`。
- `torch.topk(x, k=2).values -> softmax(dim=-1)`，`x=(3,4) fp16`：导出为 `topk` direct 加 `softmax` composite，latency 为 `0.16082207207207205 us`。
- PyTorch `topk` 的 indices dtype 为 `INT64`，而 CANN `expertIdxOut` 要求 `INT32`。

## 结论/待确认

`aclnnMoeGatingTopKSoftmaxV2` 语义足够明确，但当前 tilesim torch chain 没有 exact 入口。本轮不建议新增建模或修改 `MoeGatingTopK`，因为那会把普通 PyTorch 分解模式或另一个 sigmoid/topk 近似模型误标成 fused ACLNN 算子的覆盖。

如果后续需要支持这个算子，应先确认上游是否会在 torch/golden_adapter 中产生独立的 `MoeGatingTopKSoftmaxV2` 节点；有了真实入口后，再用现有 `SOFTMAX`、`TOPK`、cast、可选输出和 finished 行规则做一个显式 composite expansion，或者新增 exact `OpType.MoeGatingTopKSoftmaxV2`。

## 验证记录
- 本地搜索：`rg -n "MoeGatingTioK|MoeGatingTopKSoftmax|moe_gating_top_k_softmax|aclnnMoeGating|MoeGatingTopK" examples/api/operator_api/pytorch_examples core/frontend/adaptor/pytorch core ops/theoretical_model` 只命中相关 `MoeGatingTopK`，未命中 exact `MoeGatingTopKSoftmaxV2`。
- classify smoke：`moe_gating_top_k_softmax_v2`、`MoeGatingTopKSoftmaxV2`、`moe_gating_top_k_softmax`、`MoeGatingTopKSoftmax`、`moe_gating_topk`、`MoeGatingTopK` 均未被 PyTorch op mapper 识别为可达前端 op。
- `py_compile`：`/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/op_mapper.py ops/theoretical_model/vector_fused_op/moe_gating_topk.py` 通过。
- pytest：`/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_pipeline.py -q` 失败，原因是当前 conda 环境 `No module named pytest`。
- 在线搜索：未执行；本地 `/Users/zzh/Documents/ops-transformer` 已包含 CANN 源码和文档。
