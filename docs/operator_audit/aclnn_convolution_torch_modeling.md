# aclnnConvolution Torch Modeling Audit

## 通路结论

- 通路分类：修改前 `unsupported`，修改后 `op_mapper reachable`。
- pytorch_examples 是否可达：没有专门的 `aclnnConvolution` forward 示例；此前只有 `convolution_backward` 相关建模和 CANN examples。
- golden_adapter 是否可达：未找到 ATK_CIDA exact golden。`/Users/zzh/Documents/ATK_CIDA-main/ascend`、`/Users/zzh/Documents/ATK_CIDA-main/gdd` 中没有 `aclnnConvolution`/`function_aclnn_convolution` 对应 PyTorch golden；gdd 中的 `F.convolve` 是另一类 signal convolution，不作为本算子入口。
- op_mapper/expansion 是否可达：修改前 `classify_op("convolution")` 为 `None`；修改后 `classify_op("convolution") == OpKind.COMPOSITE`，`conv1d/conv2d` 也复用同一 expansion。`conv3d` 保持原有 `FRONTEND_ONLY`。
- 是否仅存在后端 OpType：否。`core/common/entity.py` 有 `OpType.Conv2D`，但当前后端实现位置与命名并不能覆盖 generic ACLNN forward；本轮通过 PyTorch expansion 降到已有 `TileOpCode.VIEW/GEMM/ADD`。
- 别名/命名判断：用户给出的 `aclnnConvolution` 对应 CANN generic convolution forward；PyTorch canonical op 通常是 `aten.convolution` 归一化后的 `convolution`，常见 wrapper 名为 `conv1d/conv2d/conv3d`。

## Golden/示例入口

修改前：

```text
classify_op("convolution") -> None
classify_op("conv1d") -> None
classify_op("conv2d") -> None
classify_op("conv3d") -> OpKind.FRONTEND_ONLY
```

修改后：

```text
classify_op("convolution") -> OpKind.COMPOSITE
classify_op("conv1d") -> OpKind.COMPOSITE
classify_op("conv2d") -> OpKind.COMPOSITE
classify_op("conv3d") -> OpKind.FRONTEND_ONLY
```

smoke case：

- input shape：`(1, 3, 8, 8)`
- weight shape：`(16, 3, 3, 3)`
- bias shape：`(16,)`
- output shape：`(1, 16, 6, 6)`
- new op chain：`VIEW -> VIEW -> GEMM -> ADD`
- proxy shapes：activation matrix `(36, 27)`，weight matrix `(27, 16)`。

## tilesim 当前建模数学语义

本轮新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/convolution.py:68`：

- `convolution/conv1d/conv2d` 共用 `expand_convolution`。
- 输入 `input` 和 `weight` 被近似 reshape 为 im2col-style activation matrix 和 flattened weight matrix。
- 主计算使用 `TileOpCode.GEMM`。
- 如果存在 bias tensor，则追加 `TileOpCode.ADD` 表示 broadcast bias add。

新 op chain：

```text
VIEW(input -> convolution_im2col)
VIEW(weight -> convolution_weight_matrix)
GEMM(convolution_im2col, convolution_weight_matrix)
[optional] ADD(GEMM_out, bias)
```

`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:342` 将该 expansion 标为 `support_level="approx"`，原因是它没有精确建模 padding、dilation、groups、transposed、depthwise、layout、tiling 等 CANN 分支。

测试侧：

- `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py:120` 增加 `convolution/conv1d/conv2d` classify 期望。
- `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py:290` 增加 `VIEW -> VIEW -> GEMM -> ADD` expansion chain 测试。

## CANN 源码核心数学语义

本轮使用本地 `/Users/zzh/Documents/ops-nn/conv/convolution_forward`，未做在线搜索。

`/Users/zzh/Documents/ops-nn/conv/convolution_forward/docs/aclnnConvolution.md:18` 说明 `aclnnConvolution` 支持 1D/2D/3D 卷积，同时支持转置卷积、空洞卷积、分组卷积。核心公式为：

```text
output(N_i, C_out_j, ...) =
  sum_k weight(C_out_j, k) * input(N_i, k, ...) + bias(C_out_j)
```

非转置卷积输出空间维公式：

```text
Dout = floor((D + 2*padding[0] - dilation[0]*(Kd-1) - 1) / stride[0]) + 1
Hout = floor((H + 2*padding[1] - dilation[1]*(Kh-1) - 1) / stride[1]) + 1
Wout = floor((W + 2*padding[2] - dilation[2]*(Kw-1) - 1) / stride[2]) + 1
```

转置卷积输出空间维公式：

```text
Dout = (D-1)*stride[0] - 2*padding[0] + dilation[0]*(Kd-1) + outputPadding[0] + 1
Hout = (H-1)*stride[1] - 2*padding[1] + dilation[1]*(Kh-1) + outputPadding[1] + 1
Wout = (W-1)*stride[2] - 2*padding[2] + dilation[2]*(Kw-1) + outputPadding[2] + 1
```

接口 `/Users/zzh/Documents/ops-nn/conv/convolution_forward/docs/aclnnConvolution.md:55`：

```c++
aclnnConvolutionGetWorkspaceSize(
    input, weight, bias,
    stride, padding, dilation,
    transposed, outputPadding, groups,
    output, cubeMathType, workspaceSize, executor)
```

约束包括：

- `input/weight/output` dtype 支持 `FLOAT/FLOAT16/BFLOAT16/HIFLOAT8/FLOAT8_E4M3FN`，具体平台和转置场景有额外限制。
- format 支持 `NCL/NCHW/NCDHW`。
- shape rank 为 3-5。
- `bias` 可为 `nullptr`；非转置时 bias 一维等于 `weight.shape[0]`，转置时等于 `weight.shape[1] * groups`。
- `stride/dilation/outputPadding` 长度与空间维相关，`padding` 对 1D/2D/3D 有不同长度规则。
- `groups` 范围为 `[1,65535]`，并需满足通道分组关系。
- `cubeMathType` 控制 Cube 计算精度策略。

`/Users/zzh/Documents/ops-nn/conv/convolution_forward/op_host/op_api/convolution.cpp:601`、`:705` 分别构造 `Conv2D/Conv3D` launcher；`/Users/zzh/Documents/ops-nn/conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp:5308` 的 `CreateConvolutionImpl` 根据 rank、`transposed`、TBC、平台能力等选择 `Conv1dImpl`、`Conv2dImpl`、`Conv3dImpl`、`Conv3dTo2dImpl`、`ConvTransposed*Impl` 等路径；`:5393` 是 ACLNN workspace 入口。

## 差异分析

- 差异等级：修改前为 `P3/P0`，因为 torch route 缺失；修改后为 `P2`，主 cube GEMM 计算可近似表达，但分支和边界语义仍粗。
- 缺失语义：真实 im2col/index 生成、padding、dilation、groups/depthwise、transposed/outputPadding、1D/2D/3D rank 分支、Conv3dTo2d、TBC、layout/format transform、dtype promote、cubeMathType、平台 tiling 和 kernel 选择。
- 对建模的影响：对常见非转置 conv1d/conv2d，`VIEW -> VIEW -> GEMM [+ ADD]` 可以表达主要 cube 计算量轮廓；对 grouped/depthwise/conv3d/transposed/特殊 dtype 和平台分支，latency 可能明显偏粗。

## 修改方案

- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/convolution.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
  - `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_convolution_torch_modeling.md`
- 新 op chain：`VIEW -> VIEW -> GEMM -> optional ADD`。
- 兼容性说明：复用已有 `TileOpCode.VIEW/GEMM/ADD`，不新增 backend opcode，不触碰工程模型。`conv3d` 暂不改，仍按原有 `FRONTEND_ONLY` 保守处理。

## 新老建模对比

- shape/dtype/attrs：smoke 使用 2D conv，`input=(1,3,8,8)`、`weight=(16,3,3,3)`、`bias=(16,)`、`output=(1,16,6,6)`、`dtype=float16`、`stride=(1,1)`、`padding=(0,0)`、`dilation=(1,1)`、`groups=1`。
- 旧建模链路：`unsupported`，`classify_op("convolution") -> None`。
- 旧建模 latency：无。
- 新建模链路：`convolution -> VIEW -> VIEW -> GEMM -> ADD`，`support_level="approx"`。
- 新建模 latency：未跑完整 tilesim latency；本轮只做 mapper smoke 和 py_compile。

## 结论/待确认

`aclnnConvolution` 原本在 tilesim torch chain 中没有 forward route。本轮新增了 conservative approximation：对 `convolution/conv1d/conv2d` 使用 im2col-style `VIEW -> VIEW -> GEMM`，bias 存在时追加 `ADD`。这解决了常见 torch forward route 缺失的问题，并把支持等级明确标为 `approx`。

`conv3d` 暂时保持 `FRONTEND_ONLY`，因为 CANN generic convolution 的 3D、transpose、group/depthwise 和平台分支复杂，后续如果要覆盖 3D forward，应单独做更细的 expansion 或后端 THEO 模型。

验证记录：

- `rg` 搜索 tilesim PyTorch examples、PyTorch adaptor、`core/common/entity.py`、`ops/theoretical_model`、`core/backend/tile_op_costmodel`。
- `rg` 搜索 ATK_CIDA，未找到 `aclnnConvolution` exact golden。
- 读取本地 CANN `/Users/zzh/Documents/ops-nn/conv/convolution_forward/docs/aclnnConvolution.md`、`op_host/op_api/aclnn_convolution.cpp`、`op_host/op_api/convolution.cpp`。
- `/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/convolution.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py` 通过。
- direct smoke 确认 `classify_op("convolution") == OpKind.COMPOSITE`、`conv1d/conv2d == OpKind.COMPOSITE`、`conv3d == OpKind.FRONTEND_ONLY`，并确认 2D conv 展开为 `VIEW -> VIEW -> GEMM -> ADD`。
- 未运行 `pytest`；当前环境此前已确认缺少 `pytest`。
