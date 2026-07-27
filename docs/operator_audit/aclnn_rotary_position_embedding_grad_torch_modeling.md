# aclnnRotaryPositionEmbeddingGrad Torch Modeling Audit

## 通路结论

- 通路分类：`unsupported`。
- pytorch_examples 是否可达：不可达。`examples/api/operator_api/pytorch_examples` 中没有 `RotaryPositionEmbeddingGrad`、`rotary_position_embedding_grad` 或对应 backward/custom op 示例。
- golden_adapter 是否可达：不可达。`/Users/zzh/Documents/ATK_CIDA-main/ascend` 和 `/Users/zzh/Documents/ATK_CIDA-main/gdd` 中未搜到 exact golden。
- op_mapper/expansion 是否可达：不可达。`classify_op("RotaryPositionEmbeddingGrad")`、`classify_op("aclnnRotaryPositionEmbeddingGrad")`、`classify_op("rotary_position_embedding_grad")`、`classify_op("npu_rotary_position_embedding_grad")`、`classify_op("rotary_position_embedding_backward")`、`classify_op("apply_rotary_pos_emb_backward")` 均返回 `None`。
- 是否仅存在后端 OpType：否。`/Users/zzh/Documents/tilesim/core/common/entity.py` 只有前向 `OpType.RotaryPositionEmbedding`，没有 `RotaryPositionEmbeddingGrad`；`/Users/zzh/Documents/tilesim/ops/theoretical_model` 中也没有对应 THEO 模型。
- 别名/命名判断：不能用前向 `RotaryPositionEmbedding` 或独立 `InterleaveRope` 代替该反向算子。`aclnnRotaryPositionEmbeddingGrad` 是三输出反向接口，包含 `dx/dcos/dsin` 和可选 `xOptional` 语义。

## Golden/示例入口

本轮未找到能进入 tilesim torch chain 的入口：

- tilesim 搜索 `RotaryPositionEmbeddingGrad|aclnnRotaryPositionEmbeddingGrad|rotary_position_embedding_grad|rope.*grad`，在 PyTorch examples、PyTorch adaptor、`core/common/entity.py`、`ops/theoretical_model` 中无 exact hit。
- ATK_CIDA 搜索 `/Users/zzh/Documents/ATK_CIDA-main/ascend`、`/Users/zzh/Documents/ATK_CIDA-main/gdd` 无 exact hit。
- direct mapper smoke：

```text
{
  "RotaryPositionEmbeddingGrad": None,
  "aclnnRotaryPositionEmbeddingGrad": None,
  "rotary_position_embedding_grad": None,
  "npu_rotary_position_embedding_grad": None,
  "rotary_position_embedding_backward": None,
  "apply_rotary_pos_emb_backward": None
}
```

因此该算子当前不是“后端有模型但 torch 不通”，而是 torch route 和 tilesim 后端 THEO 模型都缺失。

## tilesim 当前建模数学语义

tilesim 当前没有 `aclnnRotaryPositionEmbeddingGrad` 建模：

- 无 `OpType.RotaryPositionEmbeddingGrad`。
- 无 `ops/theoretical_model/*/rotary_position_embedding_grad.py`。
- 无 PyTorch `op_mapper`、`expansion` 或 `golden_adapter` route。
- 前向 `/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/rotary_position_embedding.py` 是 3 输入 1 输出粗粒度代理，op chain 为 `MUL -> COPY -> MUL -> ADD`，不能表达本算子的 4 输入含 optional、3 输出、反向 reduce 语义。

所以当前 tilesim 对该算子的旧建模链路为 `unsupported`，不存在可比较的 op chain 或 latency。

## CANN 源码核心数学语义

本轮使用本地 `/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding_grad` 作为 CANN 来源，未做在线搜索。`/Users/zzh/Documents/ops-math` 在本机不存在，搜索时仅有效覆盖 `/Users/zzh/Documents/ops-nn` 和 `/Users/zzh/Documents/ops-transformer`。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding_grad/docs/aclnnRotaryPositionEmbeddingGrad.md:18` 说明该接口执行单路旋转位置编码前向的反向计算。设前向 broadcast 的轴列表为 `dims`，核心公式如下。

`mode=0 half`：

- `dy1, dy2 = chunk(dy, chunks=2, dim=-1)`
- `cos1, cos2 = chunk(cos, chunks=2, dim=-1)`
- `sin1, sin2 = chunk(sin, chunks=2, dim=-1)`
- `x1, x2 = chunk(x, chunks=2, dim=-1)`
- `dx = cat((cos1 * dy1 + sin2 * dy2, cos2 * dy2 - sin1 * dy1), dim=-1)`
- `dcos = sum(dy * x, dims)`
- `dsin = sum(dy * cat((-x2, x1), dim=-1), dims)`

`mode=1 interleave`：

- `dy1, dy2 = dy[..., ::2], dy[..., 1::2]`
- `cos1, cos2 = cos[..., ::2], cos[..., 1::2]`
- `sin1, sin2 = sin[..., ::2], sin[..., 1::2]`
- `x1, x2 = x[..., ::2], x[..., 1::2]`
- `dx = stack((cos1 * dy1 + sin2 * dy2, cos2 * dy2 - sin1 * dy1), dim=-1).reshape(dy.shape)`
- `dcos = sum(dy * x, dims)`
- `dsin = sum(dy * stack((-x2, x1), dim=-1).reshape(dy.shape), dims)`

`mode=2 quarter`：

- 最后一维四等分为 `dy1..dy4`、`cos1..cos4`、`sin1..sin4`、`x1..x4`
- `dx = cat((cos1 * dy1 + sin2 * dy2, cos2 * dy2 - sin1 * dy1, cos3 * dy3 + sin4 * dy4, cos4 * dy4 - sin3 * dy3), dim=-1)`
- `dcos = sum(dy * x, dims)`
- `dsin = sum(dy * cat((-x2, x1, -x4, x3), dim=-1), dims)`

`mode=3 interleave-half`：

- `dy1, dy2 = chunk(dy, chunks=2, dim=-1)`
- `cos1, cos2 = chunk(cos, chunks=2, dim=-1)`
- `sin1, sin2 = chunk(sin, chunks=2, dim=-1)`
- `x1, x2 = x[..., ::2], x[..., 1::2]`
- `dx = stack((cos1 * dy1 + sin2 * dy2, cos2 * dy2 - sin1 * dy1), dim=-1).reshape(dy.shape)`
- `dcos = sum(dy * cat((x1, x2), dim=-1), dims)`
- `dsin = sum(dy * cat((-x2, x1), dim=-1), dims)`

ACLNN 两段式接口为 `dy, cos, sin, xOptional, mode, dxOut, dcosOut, dsinOut, workspaceSize, executor`。`xOptional` 为空时不计算有效的 `dcosOut/dsinOut`。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding_grad/op_graph/rotary_position_embedding_grad_proto.h:22` 定义 graph op：输入 `dy/cos/sin/x(optional)`，输出 `dx/dcos/dsin`，attr `mode` 默认 0，dtype 支持 `float16/float/bfloat16`，`D` 要满足平台上限和 2/4 倍数约束，`cos/sin/dcos/dsin` 需满足广播形状关系。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding_grad/op_host/rotary_position_embedding_grad_infershape.cpp:29` 推导 `dx.shape=dy.shape`、`dcos.shape=cos.shape`、`dsin.shape=sin.shape`，输出 dtype 分别跟随 `dy/cos/sin`。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding_grad/op_kernel/rotary_position_embedding_grad.cpp:18` 的 kernel 分发器按 tiling key 调用 `RotateHalfGrad` 或 `RopeInterleavedGrad`，并按 dtype、layout、是否需要 backward/reduce 等模板参数切换路径。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding_grad/op_kernel/rotate_half_grad.h:369` 的 `ComputeInner` 先计算 `xGrad`，当 `IF_NEED_BACKWARD` 为真时再累加 `cosGrad = grad * x` 和 `sinGrad = grad * rotate(x)`，与文档公式一致。

## 差异分析

- 差异等级：`P0/P3`。从 torch-chain 角度是 `P3` route 缺失；从算子覆盖角度是 `P0`，因为 tilesim 没有该反向算子的 OpType、输出个数、shape/dtype 和数学公式建模。
- 缺失语义：`dx/dcos/dsin` 三输出、`xOptional` 控制 `dcos/dsin` 有效性、`mode=0/1/2/3` 分支、切片/交错/四分段 rotate 规则、`dcos/dsin` 对 broadcast 轴的 `sum`、shape infer、dtype 跟随、D 上限和 D 倍数约束。
- 对建模的影响：当前 tilesim 无法表达或评估 `aclnnRotaryPositionEmbeddingGrad`。即使前向 `RotaryPositionEmbedding` 有粗粒度后端模型，也不能推导出本算子的反向三输出链路。

## 修改方案

- 修改文件：仅新增本报告 `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_rotary_position_embedding_grad_torch_modeling.md`。
- 新 op chain：无。代码未修改。
- 兼容性说明：不新增 `OpType`、THEO 模型或 frontend route。虽然 CANN 语义清楚，但缺少真实 torch/golden 入口，且补齐该算子需要同时引入新后端算子、三输出建模、optional input 和 reduce/broadcast 规则；这已经超出本轮保守审计边界。后续若出现明确的 PyTorch custom op 或 ATK_CIDA golden route，可再按 `mode` 分支拆解为 `GATHER/SLICE/CAT/MUL/ADD/SUB/REDUCE_SUM` 等已有 basic ops。

## 新老建模对比

- shape/dtype/attrs：无可运行 torch case。CANN 语义为 `dy/cos/sin/xOptional -> dx/dcos/dsin`，dtype 支持 `BFLOAT16/FLOAT16/FLOAT32`，attr `mode` 为 0/1/2/3。
- 旧建模链路：`unsupported`。
- 旧建模 latency：无。
- 新建模链路：无变化。
- 新建模 latency：无变化。

## 结论/待确认

`aclnnRotaryPositionEmbeddingGrad` 在 CANN 源码中是明确的单路 RoPE 反向算子，核心为 `dx` 的 mode-specific 线性组合，以及 `dcos/dsin` 对前向广播轴的归约。但 tilesim 当前没有 torch 可达入口，也没有孤立后端 THEO 模型，因此本轮结论为 `unsupported`，只记录报告，不做代码修改。

后续如要补支持，建议先确认真实 PyTorch/ATK_CIDA 入口；实现上至少要保留 `mode`、支持三输出、处理 `xOptional=null` 时 `dcos/dsin` 无效的路径，并明确 broadcast axes 的 `REDUCE_SUM` 语义。

验证记录：

- `rg` 搜索 tilesim PyTorch examples、PyTorch adaptor、`core/common/entity.py` 和 `ops/theoretical_model`。
- `rg` 搜索 ATK_CIDA `/Users/zzh/Documents/ATK_CIDA-main/ascend`、`/Users/zzh/Documents/ATK_CIDA-main/gdd`。
- `rg` 搜索本地 CANN `/Users/zzh/Documents/ops-nn`、`/Users/zzh/Documents/ops-transformer`；`/Users/zzh/Documents/ops-math` 不存在。
- 读取 CANN `docs`、`op_graph`、`op_host`、`op_kernel` 关键段。
- `/opt/anaconda3/envs/ZZH/bin/python -c "from core.frontend.adaptor.pytorch.op_mapper import classify_op; ..."` 确认候选名均为 `None`。
- 未运行 `pytest`；本轮没有代码变更，且当前环境此前已确认缺少 `pytest`。
