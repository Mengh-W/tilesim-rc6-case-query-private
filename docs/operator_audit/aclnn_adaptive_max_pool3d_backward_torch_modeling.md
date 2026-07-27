# aclnnAdaptiveMaxPool3dBackward Torch Modeling Audit

## 通路结论
- 通路分类：`op_mapper reachable`。
- `pytorch_examples` 是否可达：未找到直接样例；`examples/api/operator_api/pytorch_examples` 中没有 `adaptive_max_pool3d_backward`。
- `golden_adapter` 是否可达：未找到 backward 专用入口；当前只看到 `function_aclnn_adaptivemaxpool3d` forward golden，返回 `F.adaptive_max_pool3d(..., return_indices=True)`。
- `op_mapper/expansion` 是否可达：已可达。旧版本是 `DIRECT_MAP["adaptive_max_pool3d_backward"] = TileOpCode.INDEX_PUT`；本次改为 `EXPANSIONS["adaptive_max_pool3d_backward"]`，并在 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:350` 标记为 `approx`。
- 是否仅存在后端 `OpType`：否。它不是 backend-only，torch chain 能经 `op_mapper` 覆盖。
- 别名/命名判断：用户写的 `aclnnadaptiveMAxPool3dBackward` 对应 CANN API `aclnnAdaptiveMaxPool3dBackward`，torch/ATen 侧规范名为 `adaptive_max_pool3d_backward`，CANN kernel op type 为 `AdaptiveMaxPool3DGrad`。

## Golden/示例入口

ATK_CIDA 本地只找到 forward 样例 `/Users/zzh/Documents/ATK_CIDA-main/ascend/Aclnn/pooling_max/aclnnAdaptiveMaxPool3d/aclnnAdaptiveMaxPool3d_Smoke.json`，其中 `api_type` 是 `function_aclnn_adaptivemaxpool3d`，输入 `self` 的 `backward` 字段为 `true`，但没有单独的 `aclnnAdaptiveMaxPool3dBackward` golden case。

tilesim 的 `golden_adapter.py` 也只实现了 forward：`F.adaptive_max_pool3d(self.to(torch.float32), output_size, return_indices=True)`，返回 output 和 int32 indices。backward 当前主要依赖 torch/export graph 里的 `aten.adaptive_max_pool3d_backward` 名称进入 `op_mapper`。

## tilesim 当前建模数学语义

旧建模在 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py` 中是单 op：`adaptive_max_pool3d_backward -> TileOpCode.INDEX_PUT`。这只能表达“按照 max indices 把 `grad_output` scatter 回 `grad_input`”的末端写回，缺少以下关键数学/访存阶段：

- 先把 `gradInput` 或 fp32 workspace 初始化为 0。
- 将 flat `indices` 解码为 `(d, h, w)`：`d = floor(index / (H * W))`，`h = floor((index % (H * W)) / W)`，`w = index % W`。
- 对自适应窗口做 `start = floor(o * input / output)`、`end = ceil((o + 1) * input / output)`，并把 absolute index 转成 window-local index。
- 生成 `kernelIdx`，做 `EQUAL` mask，再用 `SELECT` 保留命中位置的 `grad_output`。
- 对重叠窗口执行 scatter-add/atomic-add；fp16/bf16 overlap 分支可能经 fp32 workspace 累加后 cast 回输出 dtype。

本次改动将它变成 composite expansion，见 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/pooling.py:33`。新 op chain 的核心为：

`VEC_DUP -> CAST -> DIVS -> MULS -> SUB -> DIVS -> DIVS -> MULS -> SUB -> SUBS -> SUBS -> SUBS -> MULS -> MULS -> ADD -> ADD -> RANGE -> EQUAL -> SELECT -> INDEX_PUT`

这仍是 theoretical latency approximation，不是逐元素数值执行器。`DIVS/SUBS/MULS` 的 config 用 `semantic` 记录 floor/index/window 语义；实际 costmodel 仍按现有 basic op 估算。

## CANN 源码核心数学语义

CANN 文档说明该 backward 的功能是：把正向自适应最大池化每个窗口最大值位置收到的梯度回填到 `gradInput`，相同坐标处累加，见 `/Users/zzh/Documents/ops-nn/pooling/adaptive_max_pool3d_grad/docs/aclnnAdaptiveMaxPool3dBackward.md:18`。窗口边界来自 forward adaptive pooling：

`D_left = floor(l * D / D_o)`，`D_right = ceil((l + 1) * D / D_o)`；`H/W` 同理，见同一文档 `:24` 到 `:53`。

API 支持 `gradOutput/self/gradInput` 为 `FLOAT32/FLOAT16/BFLOAT16`，shape 为 4D 或 5D；indices 与 `gradOutput` shape 一致。文档说明 A2/A3 的 indices 不支持 `INT64`，并限制 `D * H * W <= int32_max`，见 `:105` 到 `:203`。

源码分支上，`selectLevelZeroOperation` 在整除窗口且非 Regbase 时会退化到 `MaxPool3DGradWithArgmax`，否则调用 `AdaptiveMaxPool3DGrad`，见 `/Users/zzh/Documents/ops-nn/pooling/adaptive_max_pool3d_grad/op_api/adaptive_max_pool_common.cpp:127` 到 `:176`。kernel 入口按 tiling key 选择 normal/scatter/overlap 分支，见 `/Users/zzh/Documents/ops-nn/pooling/adaptive_max_pool3d_grad/op_kernel/adaptive_max_pool3d_grad.cpp:61` 到 `:77`。

normal kernel 中，`Process()` 先生成 `kernelIdx`，设置 `coeffD = H * W`、`coeffH = W`，再分块遍历输出窗口，见 `/Users/zzh/Documents/ops-nn/pooling/adaptive_max_pool3d_grad/op_kernel/adaptive_max_pool3d_grad_normal.h:135` 到 `:154`。`SubProcess()` 用 `FloorDiv`/`CeilDiv` 计算 `startD/startH/startW` 和 `deltaD/deltaH/deltaW`，见 `:164` 到 `:200`。`CalcIndices()` 把 flat argmax 解码成 D/H/W，见 `:321` 到 `:365`；`CalcIndicesInWindow()` 转成 window-local index，见 `:367` 到 `:390`。随后 `Compare -> Select -> CalcY -> CopyOut` 完成 mask、选梯度、写回/累加，见 `:242` 到 `:250` 和 `:393` 到 `:445`。

## 差异分析
- 差异等级：旧建模为 `P2/P1`。末端 scatter 大方向对，但单 `INDEX_PUT` 漏掉 index decode、window-local 转换、mask/select、zero/workspace 初始化、overlap/atomic-add 与 fp32 workspace cast 分支，shape/dtype/分支语义不完整。
- 缺失语义：旧链路缺少 `VEC_DUP`、`CAST`、`DIVS/MULS/SUB/SUBS/ADD` index 算术、`RANGE` 生成 kernel-local index、`EQUAL` mask、`SELECT` 梯度筛选。
- 对建模的影响：旧 latency 明显偏低，只按一次 indexed write 估算，不能反映 CANN normal 分支里较重的 vector index/mask/select 工作。新链路提高了阶段覆盖，但仍未精确建模整除时 `MaxPool3DGradWithArgmax` 分支、scatter overlap 的 atomic 冲突、fp16/bf16 overlap workspace cast，以及 `floor` 的真实转换成本。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/pooling.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：`VEC_DUP -> CAST -> DIVS -> MULS -> SUB -> DIVS -> DIVS -> MULS -> SUB -> SUBS -> SUBS -> SUBS -> MULS -> MULS -> ADD -> ADD -> RANGE -> EQUAL -> SELECT -> INDEX_PUT`。
- 兼容性说明：没有新增 `TileOpCode`，全部复用现有 basic ops；`map_op` 仍将该 op 标为 `approx`，避免误报为精确语义模型。

## 新老建模对比
- shape/dtype/attrs：手工 `NodeInfo` 对齐 CANN 910B int32 indices 分支，`grad_output=(1,2,2,2,2) fp32`，`self=(1,2,4,4,4) fp32`，`indices=(1,2,2,2,2) int32`，`grad_input=(1,2,4,4,4) fp32`。
- 旧建模链路：`ALLOC -> ALLOC -> ALLOC -> INDEX_PUT -> STORE`。
- 旧建模 latency：`0.000475440000233396 us`。
- 新建模链路：`ALLOC -> ALLOC -> ALLOC -> VEC_DUP -> CAST -> DIVS -> MULS -> SUB -> DIVS -> DIVS -> MULS -> SUB -> SUBS -> SUBS -> SUBS -> MULS -> MULS -> ADD -> ADD -> RANGE -> EQUAL -> SELECT -> INDEX_PUT -> STORE`。
- 新建模 latency：`0.3059121621621622 us`。
- 真实 torch/export smoke：`torch.ops.aten.adaptive_max_pool3d_backward.default`，`fp32/int64 indices`，通路进入 composite expansion，latency 为 `0.32213963963963976 us`。PyTorch CPU 的该 ATen backward 只接受 int64 indices；CANN 910B/A2/A3 文档分支主要是 int32 indices，因此该 smoke 只证明 torch/export 可达，不代表 CANN int32 dtype 完全一致。

## 结论/待确认

结论：`aclnnAdaptiveMaxPool3dBackward` 在 tilesim torch chain 中已从旧的单 `INDEX_PUT` coarse approximation 改为 composite approximation。新模型能覆盖 CANN normal 分支的主要数学阶段：清零、indices 解码、window-local index、kernel index/mask、select 和 scatter-add，因此比旧模型更接近源码中的 vector 工作量。

待确认：如果后续需要更高精度，应继续区分整除窗口 `MaxPool3DGradWithArgmax`、normal/scatter/overlap tiling key、atomic-add 冲突，以及 fp16/bf16 overlap 分支的 fp32 workspace + cast 成本。本次未做在线搜索；本地 `/Users/zzh/Documents/ops-nn` 已包含所需 CANN 源码，`/Users/zzh/Documents/ops-math` 不存在。
