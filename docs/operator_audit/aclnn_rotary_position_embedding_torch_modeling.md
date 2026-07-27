# aclnnRotaryPositionEmbedding Torch Modeling Audit

## 通路结论

- 通路分类：`backend OpType only`。
- pytorch_examples 是否可达：不可达。`examples/api/operator_api/pytorch_examples/split_qkv_rmsnorm_mrope_shape.py` 里有手写 rope/mrope 数学片段，但不是 `aclnnRotaryPositionEmbedding` 的可执行入口，也不会经过 `RotaryPositionEmbedding` 后端 OpType。
- golden_adapter 是否可达：不可达。在 `/Users/zzh/Documents/ATK_CIDA-main/ascend` 和 `/Users/zzh/Documents/ATK_CIDA-main/gdd` 中未搜到 `RotaryPositionEmbedding`、`aclnnRotaryPositionEmbedding` 或对应 rope 入口。
- op_mapper/expansion 是否可达：不可达。`classify_op("RotaryPositionEmbedding")`、`classify_op("aclnnRotaryPositionEmbedding")`、`classify_op("rotary_position_embedding")`、`classify_op("npu_rotary_position_embedding")` 均返回 `None`。
- 是否仅存在后端 OpType：是。`/Users/zzh/Documents/tilesim/core/common/entity.py:270` 定义 `OpType.RotaryPositionEmbedding`，`/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/rotary_position_embedding.py:40` 注册了 THEO 后端模型。
- 别名/命名判断：`InterleaveRope` 是独立 CANN 算子/独立 `OpType`，不能等同于 `aclnnRotaryPositionEmbedding` 的 `mode=1 interleave` 分支。`/Users/zzh/Documents/tilesim/core/common/entity.py:316` 和 `/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/interleave_rope.py:36` 已将其单独建模。

## Golden/示例入口

本轮没有找到 ATK_CIDA exact golden，也没有找到 tilesim PyTorch 示例或 adaptor route 能自然触发该算子。

检索记录：

- tilesim torch/adaptor/theo 搜索命中仅包括 `OpType.RotaryPositionEmbedding`、后端 THEO 模型、独立 `InterleaveRope` 模型，以及一个手写 mrope shape 示例。
- ATK_CIDA 搜索 `/Users/zzh/Documents/ATK_CIDA-main/ascend`、`/Users/zzh/Documents/ATK_CIDA-main/gdd` 无 exact hit。
- direct smoke：

```text
{
  "RotaryPositionEmbedding": None,
  "aclnnRotaryPositionEmbedding": None,
  "rotary_position_embedding": None,
  "npu_rotary_position_embedding": None,
  "interleave_rope": None,
  "npu_interleave_rope": None
}
```

因此本轮不新增 `op_mapper` 或 expansion。虽然 CANN 源码语义足够明确，但缺少真实 torch/golden 入口时硬造一个 route 会让后续“torch chain supported”结论失真。

## tilesim 当前建模数学语义

当前后端模型位于 `/Users/zzh/Documents/tilesim/ops/theoretical_model/vector_fused_op/rotary_position_embedding.py`。

- DSL 入口：`rotary_position_embedding(x, sin, cos, out)`，3 输入 1 输出，形态更接近 ACLNN 接口里的 `x/cos/sin/out`，没有显式 `mode` 参数。
- 当前 op chain 轮廓：`null_op(x) -> null_op(sin/cos) -> MUL -> COPY -> MUL -> ADD -> STORE`。
- `_input_check` 只检查输入数、输出数、`sin/cos` shape 相等，以及 `x/sin/cos/out` 最后一维相等。
- `_dynamic_shape_assign` 将 `x_size=prod(output_shape)`、`sin_cos_size=prod(cos_shape)`、`dtype=input_dtypes[0]` 传给 DSL。
- `_adjust_coeff` 设置经验系数 `BW_COEFF=0.04`、`COMP_COEFF=1.0`、`SCALAR_TIME=2.7`。

数学上，这个模型只能近似表达 `y = x * cos + rotate(x) * sin` 的总体计算量轮廓。其中 `COPY` 不能表达 CANN 中不同 `mode` 的切片、符号翻转、拼接、交错重排或可选矩阵旋转；`mode`、rank、broadcast layout、D 倍数限制也都没有进入模型。

## CANN 源码核心数学语义

本轮使用本地 `/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding` 作为 CANN 来源，未做在线搜索。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding/docs/aclnnRotaryPositionEmbedding.md:18` 说明该接口执行单路旋转位置编码计算，核心公式按 `mode` 分为四类：

- `mode=0 half`：`x1=x[..., :D/2]`，`x2=x[..., D/2:]`，`x_rotate=cat(-x2, x1)`，`y=x*cos + x_rotate*sin`。
- `mode=1 interleave`：`x1=x[..., ::2]`，`x2=x[..., 1::2]`，`x_rotate=cat(-x2, x1).view(x.shape)`，`y=x*cos + x_rotate*sin`。
- `mode=2 quarter`：将最后一维分成四段 `x1/x2/x3/x4`，`x_rotate=cat(-x2, x1, -x4, x3)`，`y=x*cos + x_rotate*sin`。
- `mode=3 interleave-half`：先构造 `x_part1=cat(x[..., ::2], x[..., 1::2])`，再构造 `x_part2=cat(-x2, x1)`，最终 `y=x_part1*cos + x_part2*sin`。

ACLNN 两段式接口在同一文档中给出 `x, cos, sin, mode, out, workspaceSize, executor` 参数；`x/cos/sin/out` dtype 支持 `BFLOAT16/FLOAT16/FLOAT32`，`x/cos/sin` rank 为 3 或 4，`out` rank 为 4，输出 dtype 跟随 `x`。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding/op_graph/rotary_position_embedding_proto.h:22` 的 graph proto 还包含 optional `rotate` 输入，`mode` 默认 0，并约束 `D <= 1024` 或 `D <= 896`，`half/interleave/interleave-half` 下 D 为 2 的倍数，`quarter` 下 D 为 4 的倍数；`cos/sin` 在 `B/S/N` 维支持若干广播布局。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding/op_host/rope_regbase_tiling_base.cpp:88` 接受 `HALF`、`INTERLEAVE`、`QUARTER`、`DEEPSEEK_INTERLEAVE` 四种 mode；同文件 `:227` 后检查 D 上限和 2/4 倍数关系。

`/Users/zzh/Documents/ops-transformer/posembedding/rotary_position_embedding/op_kernel/rotary_position_embedding.cpp:37` 起按 tiling key 分发到 `RotateHalf`、`RotateHalfBf16`、`InterleavedSplit*`、`RotateMatrixAll` 等实现，说明实际 kernel 会按 dtype、layout、mode 和平台选择不同计算路径。

## 差异分析

- 差异等级：torch 链路为 `P3`，原因是 route/entry 缺失；孤立后端模型相对 CANN 完整语义可记为 `P1/P2` 风险，因为缺少 `mode` 分支、广播布局、shape 约束和真实 rotate/index/cat 语义。
- 缺失语义：`mode` attr、四种 rotate 规则、`cos/sin` 广播布局、rank 3/4 到 output rank 4 的接口约束、D 上限与 D 倍数约束、graph optional `rotate` 矩阵路径、dtype/platform 分支。
- 对建模的影响：当前后端模型可以作为粗粒度计算量代理，但不能用于证明 `aclnnRotaryPositionEmbedding` 在 torch chain 中可达，也不能区分 half/interleave/quarter/interleave-half 的不同数学与访存行为。

## 修改方案

- 修改文件：仅新增本报告 `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_rotary_position_embedding_torch_modeling.md`。
- 新 op chain：无。代码未修改。
- 兼容性说明：保持现有 `OpType.RotaryPositionEmbedding` 后端模型不变，避免在没有真实 PyTorch/golden 入口时人为增加不可验证 route。后续如果出现明确的 `torch_npu` custom op、ATK_CIDA golden、或现有 PyTorch pattern 能稳定 lowering 到该 ACLNN 算子，再考虑增加 frontend expansion，并显式传递 `mode`。

## 新老建模对比

- shape/dtype/attrs：无可运行 torch case；CANN 支持 `BFLOAT16/FLOAT16/FLOAT32`，`mode` 为 0/1/2/3，不同平台支持范围不同。
- 旧建模链路：torch 链路不可达；孤立后端 THEO 为 `MUL -> COPY -> MUL -> ADD` 粗粒度代理。
- 旧建模 latency：未运行。没有 torch-chain 入口，且本轮不改后端模型。
- 新建模链路：无变化。
- 新建模 latency：无变化。

## 结论/待确认

`aclnnRotaryPositionEmbedding` 在 CANN 源码中语义明确，但 tilesim 当前只有孤立后端 `OpType.RotaryPositionEmbedding`，没有 PyTorch 示例、ATK_CIDA golden、`op_mapper` 或 expansion 可达入口。因此本轮按 `backend OpType only` 记录，不做代码建模修改。

如果后续要补 torch-chain 支持，建议先确认真实入口名和导出形式，再设计 lowering：至少需要把 `mode` 作为 attr 保留下来，并将 `mode=0/1/2/3` 分别降到可表达 slice/gather/concat/sign/mul/add 的现有 basic ops；否则只能得到与当前后端模型类似的粗略成本代理。

验证记录：

- `rg` 搜索 tilesim PyTorch examples、PyTorch adaptor、`core/common/entity.py` 和 `ops/theoretical_model`。
- `rg` 搜索 ATK_CIDA `/Users/zzh/Documents/ATK_CIDA-main/ascend`、`/Users/zzh/Documents/ATK_CIDA-main/gdd`。
- 读取本地 CANN `docs`、`op_graph`、`op_host`、`op_kernel` 语义。
- `/opt/anaconda3/envs/ZZH/bin/python -c "from core.frontend.adaptor.pytorch.op_mapper import classify_op; ..."` 确认候选名均为 `None`。
- 未运行 `pytest`；本轮没有代码变更，且当前环境此前已确认缺少 `pytest`。
