# aclnnConvolutionBackward Torch Modeling Audit

## 通路结论
- 通路分类：修改前表面上是 `op_mapper reachable`，但 direct path 不可执行；修改后为可执行的 `op_mapper reachable` composite expansion。
- `pytorch_examples` 是否可达：未找到 `examples/api/operator_api/pytorch_examples` 下的 `aclnnConvolutionBackward` 专用样例。可通过用户模型直接调用 `torch.ops.aten.convolution_backward.default` 触发。
- `golden_adapter` 是否可达：未在 `/Users/zzh/Documents/ATK_CIDA-main` 找到可用的 `aclnnConvolutionBackward` golden route。
- `op_mapper/expansion` 是否可达：修改前 `convolution_backward` 在 `DIRECT_MAP` 中映射到单个 `TileOpCode.GEMM`；修改后移入 `EXPANSIONS["convolution_backward"]`。
- 是否仅存在后端 `OpType`：否。`TileOpCode.CONV2D/CONV3D` 存在，但当前 `OptimalPipelineModel._process_conv()` 未实现，不能作为 torch-chain 可用建模。
- 别名/命名判断：`aclnnConvolutionBackward` 对应 PyTorch export 中的 `aten.convolution_backward.default`，规范 op 名为 `convolution_backward`。

## Golden/示例入口

用 `torch.export` 实测一个 2D backward case：

- 调用：
  `torch.ops.aten.convolution_backward.default(gradOutput, input, weight, bias_sizes, stride, padding, dilation, transposed, output_padding, groups, output_mask)`
- export 节点：
  `aten.convolution_backward.default`
- tilesim 规范 op：
  `convolution_backward`
- all-output case：
  `outputMask=[True, True, True]` 时产生三个 tensor 输出，后接 `getitem(0/1/2)`。
- bias-only case：
  `outputMask=[False, False, True]` 时 export 只保留一个 compact tensor 输出，后接 `getitem(2)`。

ATK_CIDA 本地没有命中可用的 `ConvolutionBackward/aclnnConvolutionBackward` golden 文件，因此本次 golden route 判定为不可达。

## tilesim 当前建模数学语义

修改前：

- `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py` 将 `convolution_backward` 作为 direct op 映射到 `TileOpCode.GEMM`，并标注为 coarse model。
- 实际 IR 对 `aten.convolution_backward.default` 生成：
  `ALLOC -> ALLOC -> ALLOC -> GEMM(gradOutput, input, weight -> gradInput, gradWeight, gradBias) -> STORE*3`
- 这个 IR 与后端 `plain_gemm` contract 冲突：`GEMM` 后端要求 2 输入、1 输出；旧链路在 roofline 阶段报错 `gemm should have 2 input operand`。
- 因此旧建模不是“仅粗略”，而是 torch-chain roofline 不可执行。

修改后：

- 新增 `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/convolution_backward.py`。
- `outputMask[0]` 为 true 时，对 `gradInput` 建一个 shape-proxy `GEMM`，K 维近似为 `Cout/groups * kernel_extent`。
- `outputMask[1]` 为 true 时，对 `gradWeight` 建一个 shape-proxy `GEMM`，K 维近似为 `N * output_spatial`。
- `outputMask[2]` 为 true 时，对 `gradBias` 建 `REDUCE_SUM(gradOutput, axis=(N, spatial...))`。
- 新建模显式标记 `support_level="approx"`；它是可执行 roofline proxy，不是完整 im2col、padding、dilation、layout、deterministic 分支复刻。

## CANN 源码核心数学语义

本地 CANN 源码存在，关键文件是：

- `/Users/zzh/Documents/ops-nn/conv/convolution_backward/docs/aclnnConvolutionBackward.md`
- `/Users/zzh/Documents/ops-nn/conv/convolution_backward/op_api/aclnn_convolution_backward.cpp`

文档核心语义：

- `aclnnConvolutionBackward` 根据 `outputMask` 计算 `gradInput`、`gradWeight`、`gradBias`，支持 1D、2D、3D 卷积反向。
- `gradInput` 是 `gradOutput` 与 `weight` 在输出通道和 kernel 空间上的累加。
- `gradWeight` 是 `input` 与 `gradOutput` 在 batch 和输出空间上的累加。
- `gradBias` 是 `gradOutput` 在 batch 和空间维上的求和。
- 参数包含 `stride`、`padding`、`dilation`、`transposed`、`outputPadding`、`groups`、`outputMask`、`cubeMathType`，且 shape 不支持 broadcast。

源码分支语义：

- `CalculateBiasGrad()` 将 `gradOutput` reshape/reformat 后调用 `l0op::ReduceSumOp`，按 `N` 和空间维 reduce 得到 `gradBias`。
- `CalculateConv2DBackward()` 先算 bias grad，再按 `outputMask[0]` 调 `Conv2DBackpropInput`，按 `outputMask[1]` 调 `Conv2DBackpropFilter`；某些 deterministic/1x1 场景会转 3D 或 matmul。
- `CalculateConv2DTransposeBackward()` 的 `gradInput` 走正向 `Conv2d5Hd*` 类路径，`gradWeight` 仍走 backprop filter。
- `CalculateConv1DBackwardByMatmulImpl()` 在 Ascend 950、NCL、非 transposed、groups=1、padding=0、dilation=1 等受限条件下，用 batch matmul 实现 `dx/dw`。
- `CalculateConv3DBp()` 按 `transposed` 分发到 3D backward/transpose backward，并存在 3D-to-matmul、D/H 交换、1x1 depthwise 等优化分支。

## 差异分析
- 差异等级：修改前为 `P0`。原因是 direct `GEMM` arity/output contract 错误，导致 roofline 不可执行；同时单个 GEMM 也无法表达 `outputMask` 和 `gradBias` reduction。
- 缺失语义：缺少 `outputMask` 分支、三输出拆分、`gradBias` reduce、1D/2D/3D/transposed/groups/layout 分支；旧链路还缺少后端可执行的 2-input/1-output GEMM 结构。
- 对建模的影响：用户模型中一旦出现 `aten.convolution_backward.default`，旧 tilesim 会在后端 GEMM 阶段失败，不能给出 latency。

修改后的剩余差异为 `P2`：`dx/dw` 使用 shape-proxy `GEMM` 表示主要 cube 计算量，没有显式建 im2col/index/padding/dilation/format transform，也没有复刻 CANN 的 1D/2D/3D、transposed、deterministic、matmul-mode 分支选择。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/convolution_backward.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：
  - all-output 2D case：`VIEW -> VIEW -> GEMM -> VIEW -> VIEW -> GEMM -> REDUCE_SUM`
  - bias-only case：`REDUCE_SUM`
- 兼容性说明：
  - 没有启用 `TileOpCode.CONV2D/CONV3D`，因为当前 THEO backend conv path 未实现。
  - 没有新增 backend opcode。
  - 从 direct mapping 改为 expansion，避免生成 3 输入/3 输出 `GEMM`。
  - `convolution_backward` 仍显式标记为 approximate。

## 新老建模对比
- shape/dtype/attrs：
  - `gradOutput=(1,2,3,3)`，`input=(1,3,5,5)`，`weight=(2,3,3,3)`，`dtype=fp32`
  - `stride=[1,1]`，`padding=[0,0]`，`dilation=[1,1]`，`transposed=False`，`outputPadding=[0,0]`，`groups=1`
- 旧建模链路：
  - `ALLOC -> ALLOC -> ALLOC -> GEMM(3 inputs, 3 outputs) -> STORE*3`
- 旧建模 latency：
  - 无。旧链路失败：`gemm should have 2 input operand`。
- 新建模链路：
  - all-output：`ALLOC*3 -> VIEW -> VIEW -> GEMM -> VIEW -> VIEW -> GEMM -> REDUCE_SUM -> STORE*3`
  - bias-only：`ALLOC*3 -> REDUCE_SUM -> STORE`
- 新建模 latency：
  - all-output case：`0.020551801801801804 us`
  - bias-only case：`0.020551801801801804 us`

## 结论/待确认

结论：`aclnnConvolutionBackward` 在 torch-chain 中并非完全没有入口，但旧入口是错误的 direct `GEMM`，无法通过后端 roofline。已改为 `outputMask` aware 的 composite expansion，使 `gradInput/gradWeight/gradBias` 至少能分别进入可执行的 cube/reduce proxy。

待确认：当前 `dx/dw` 是粗粒度 shape-proxy GEMM，不是 CANN 完整分支级建模；若后续要提升精度，应在 THEO backend 增加可用的 `CONV2D/CONV3D` cost path，或按 CANN 的 1D/2D/3D/transposed/matmul-mode 分支进一步细化 expansion。
