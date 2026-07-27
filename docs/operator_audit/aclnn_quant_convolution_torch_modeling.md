# aclnnQuantConvolution Torch Modeling Audit

## 通路结论
- 通路分类：原始状态为 `unsupported`；本次新增后为 `op_mapper reachable`，通过 `quant_convolution` composite expansion 接入。
- pytorch_examples 是否可达：未发现 `examples/api/operator_api/pytorch_examples` 中存在 `aclnnQuantConvolution` 或 `quant_convolution` 示例入口。
- golden_adapter 是否可达：未发现 `/Users/zzh/Documents/ATK_CIDA-main` 中存在 `aclnnQuantConvolution` golden_adapter 路径。
- op_mapper/expansion 是否可达：本次新增 `core/frontend/adaptor/pytorch/expansions/quant_convolution.py`，并在 `op_mapper.py` 中加入 `aclnnQuantConvolution` 等别名。
- 是否仅存在后端 OpType：不是。tilesim 中未发现 `QuantConvolution` 后端 `OpType` 或独立理论模型；本次只在 torch frontend expansion 层建 approximate proxy。
- 别名/命名判断：`QuantConvolution`、`aclnnQuantConvolution`、`quantconvolution`、`aclnnquantconvolution`、`aclnn_quant_convolution` 归一为 `quant_convolution`。

## Golden/示例入口

- tilesim 搜索：未命中 `QuantConvolution|quant_convolution|aclnnQuantConvolution|quant.*conv`。
- ATK_CIDA 搜索：未命中 `QuantConvolution|quant_convolution|aclnnQuantConvolution`。
- 本地 CANN 搜索：
  - `/Users/zzh/Documents/ops-nn/conv/convolution_forward/docs/aclnnQuantConvolution.md` 说明该接口完成 per-channel 量化 2D/3D 卷积，卷积过程与 `aclnnConvolution` 一致。
  - `/Users/zzh/Documents/ops-nn/conv/convolution_forward/tests/assets/golden.py` 中 `aclnn_quant_conv_golden` 给出可执行 golden：先将输入和权重转为 `float32`，处理 padding/offsetx 后调用 `torch.ops.aten.convolution`，再按输出通道 broadcast `scale`，最后按 output dtype 做 round/cast。
  - `/Users/zzh/Documents/ops-nn/conv/convolution_forward/op_host/op_api/aclnn_quant_convolution.cpp` 将 2D/3D 分派到 `ExtendConv2dImpl`、`QuantConv3dImpl`，后者进一步选择 `QuantConvV2L0`、`Conv3dV2L0`、`QuantConv3d6HdInt8ToNCDHW*` 等 L0 分支。

## tilesim 当前建模数学语义

旧状态下没有 torch-chain 建模：

- `op_mapper.py` 没有 `aclnnQuantConvolution` alias。
- `EXPANSIONS` 中没有 `quant_convolution`。
- 后端 `OpType`/theoretical_model 中没有可被 torch 链路直接触达的 `QuantConvolution`。
- 普通 `convolution/conv1d/conv2d` 已有 `VIEW -> VIEW -> GEMM -> ADD` 近似，但它缺少 `scale`、`roundMode`、output dtype fixpipe、`offsetx` padding 语义；`conv3d` 在当前 mapper 中仍属于 `FRONTEND_ONLY_OPS`。

因此旧链路对 `aclnnQuantConvolution` 是 unsupported，不能把它当普通 convolution alias。

## CANN 源码核心数学语义

根据本地 CANN 文档和测试 golden，可抽象为：

```text
conv = convolution(input, weight, bias, stride, padding/offsetx, dilation, groups)
scaled = conv * scale.reshape(1, Cout, 1, ...)
output = round/cast(scaled, roundMode, output dtype)
```

关键分支和限制：

- `scale` 是 per-channel 参数，shape 与 `weight[0]` 即 `Cout` 对齐；`INT64/UINT64` scale 在 golden 中按 bit pattern decode 成 `float32`。
- padding 可以是 2D/4D 或 3D/6D 表达；当 `offsetx != 0` 时，golden 将 padding 区填为 `offsetx`。
- 2D 走 `ExtendConv2D`，3D 走 `QuantConv3D`/`Conv3dV2L0` 等分支；host 层还会做 contiguous、format、dtype、ND/NCDHW 转换。
- 文档公式写作 `conv_sum * scale + bias`，但本地 CANN golden 的可执行语义是将 `bias` 传入 `aten.convolution` 后再乘 `scale`，即 `(conv_sum + bias) * scale`。本次 expansion 采用本地 golden 的顺序，并把 fixpipe 顺序作为残余风险记录。

## 差异分析
- 差异等级：旧状态 `P3`，缺少 torch-chain route；若用户 workload 已显式包含该 ACLNN 名称，会直接 unsupported。
- 缺失语义：缺少 per-channel `scale`、可选 `bias`、`roundMode`、output dtype cast、`offsetx` padding、2D/3D L0 分支记录。
- 对建模的影响：普通 convolution proxy 只能覆盖卷积主体代价，不能覆盖量化卷积的 fixpipe 代价；直接 alias 到普通 convolution 会漏算 `scale/round/cast` 并混淆 3D 状态。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/quant_convolution.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
- 新 op chain：
  - 带 `bias`、`roundMode=rint`、输出 `fp16`：`VIEW -> VIEW -> GEMM -> ADD -> BROADCAST -> MUL -> ROUND -> CAST`
  - 无 `bias`、输出 `fp32`：`VIEW -> VIEW -> GEMM -> BROADCAST -> MUL`
- 兼容性说明：
  - 支持 `x,w,bias,scale` 和 `x,w,scale` 两种 tensor-input 排列。
  - `stride/padding/dilation/groups/offsetx/roundMode` 进入 attrs，用于保留语义和后续成本识别。
  - `offsetx` padding 不实际展开成 `PAD`，因为当前 `TileOpCode.PAD` 不能表达量化卷积 padding 常量填充值。
  - 该建模是 approximate，不覆盖 CANN 的 `ExtendConv2D/QuantConv3D/Conv3dV2L0` 分支、float8/hifloat8 decode、layout transform、tiling/fixpipe 细节。

## 新老建模对比
- shape/dtype/attrs：smoke 使用 `input=(1,3,8,8) INT8`，`weight=(16,3,3,3) INT8`，`bias=(16,) INT32`，`scale=(16,) FP32`，`output=(1,16,6,6) FP16`，`stride=(1,1)`，`padding=(0,0)`，`dilation=(1,1)`，`groups=1`，`roundMode=rint`。
- 旧建模链路：无，`aclnnQuantConvolution` 未在 torch-chain mapper/expansion 中注册。
- 旧建模 latency：未运行；旧链路 unsupported。
- 新建模链路：`VIEW -> VIEW -> GEMM -> ADD -> BROADCAST -> MUL -> ROUND -> CAST`。
- 新建模 latency：未运行完整 tilesim workload；本轮只验证 mapper expansion smoke。

## 结论/待确认

本次将 `aclnnQuantConvolution` 从缺失通路补成 approximate torch-chain composite expansion。语义上覆盖主公式中的卷积主体、bias、per-channel scale、round 和 output dtype cast；成本模型粒度比完全 unsupported 或普通 convolution alias 更合理。

残余风险是 CANN fused L0 的 fixpipe 顺序、float8/hifloat8/INT64 scale decode、`offsetx` padding 物化、format 转换和 2D/3D tiling 分支没有精确展开。若后续需要对特定 shape/dtype 做高精度建模，应以 CANN kernel/fixpipe 细节或实测 latency 继续细化。

验证：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/quant_convolution.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
通过

direct smoke:
quant_convolution
VIEW -> VIEW -> GEMM -> ADD -> BROADCAST -> MUL -> ROUND -> CAST
通过

/opt/anaconda3/envs/ZZH/bin/python -m pytest tests/ut/tools/pt_to_ir/test_op_mapper.py -q
失败：No module named pytest
```
