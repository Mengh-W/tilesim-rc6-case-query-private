# aclnnWeightQuantBatchMatmul Torch Modeling Audit

## 通路结论
- 通路分类：修改前为 `unsupported`；修改后为 `op_mapper reachable`，通过 `weight_quant_batch_matmul` expansion 进入 torch chain。
- pytorch_examples 是否可达：未发现 `examples/api/operator_api/pytorch_examples` 中有 `WeightQuantBatchMatmul`、`WeightQuantBatchMamul` 或对应 torch wrapper 样例。
- golden_adapter 是否可达：未发现 tilesim `golden_adapter.py` 或 ATK_CIDA 主仓库中存在该算子的专用 torch/golden 入口。
- op_mapper/expansion 是否可达：修改后 `core/frontend/adaptor/pytorch/op_mapper.py` 将 `aclnnWeightQuantBatchMatmul`、`aclnnWeightQuantBatchMatMul`、用户输入的 `aclnnWeightQuantBatchMamul` 等归一到 `weight_quant_batch_matmul`。
- 是否仅存在后端 OpType：否。tilesim 中只看到普通 `matmul`/`bmm` 到 `TileOpCode.GEMM`，以及独立 `batch_matmul`/`grouped_matmul` 理论模型；没有 `WeightQuantBatchMatmul` 专用后端模型。
- 别名/命名判断：CANN 正式 API 是 `aclnnWeightQuantBatchMatmul`；本次用户写的 `Mamul` 应为拼写误差，已作为 alias 容错。

## Golden/示例入口

ATK_CIDA 主仓库未命中 `WeightQuantBatchMatmul`。本地 CANN 示例位于 `/Users/zzh/Documents/ops-nn/matmul/weight_quant_batch_matmul/examples/test_aclnn_weight_quant_batch_mat_mul.cpp`，直接调用：

```text
aclnnWeightQuantBatchMatmulGetWorkspaceSize(...)
aclnnWeightQuantBatchMatmul(...)
```

该示例可以确认 API 入参顺序和调用方式，但不是 tilesim torch-chain golden。CANN 文档也提示该旧接口后续废弃，应使用 `aclnnWeightQuantBatchMatmulV3`；本次按用户指定的旧接口审计。

## tilesim 当前建模数学语义

修改前，tilesim torch chain 中没有该算子的 mapper、expansion、PyTorch example 或 golden adapter 入口。普通 `matmul`、`mm`、`bmm` 会直接映射到 `TileOpCode.GEMM`，但这只覆盖矩阵乘本身，不包含 `x2` 的反量化、`addOffset`、`mulScale`、`bias`、transpose、fixpipe 分支和 final cast。

修改后新增的近似 expansion 以“反量化权重 + GEMM/batch GEMM + bias + cast”为主线。普通 `M > 64` 标量反量化路径：

```text
CAST -> ADDS -> MULS -> CAST -> ADD -> MUL -> GEMM -> ADD
```

其中：

- `CAST`：`x2 int8 -> fp32`。
- `ADDS`：可选 `x2 + antiquantOffset`。
- `MULS`：可选 `(x2 + antiquantOffset) * antiquantScale`。
- `CAST`：反量化后的 `x2` 转为 `fp16`。
- `ADD`：可选 `addOffset`。
- `MUL`：可选 `mulScale`。
- `GEMM`：表达 `x1 @ antiquant(x2)`，batch 维度作为 GEMM 近似属性保留。
- `ADD`：可选 broadcast `bias`。
- 当输出 dtype 不是 `FP16` 或中间输出名需要收敛时，追加 `CAST` 到 `out` dtype。

当静态 shape 可判断 `M <= 64` 且存在 `deqOffset`/`deqScale` 时，expansion 记录 fixpipe 近似路径：

```text
CAST -> ADD -> MUL -> CAST -> GEMM
```

这里的 `ADD/MUL` 只近似表示 `deqOffset`/`deqScale` 对 `x2` 的反量化影响；`UINT64 deqScale` packed 表示、`diagonalMatrix`、NC1HWC0 storage format 和 fixpipe rounding 未精确建模。

## CANN 源码核心数学语义

CANN README `/Users/zzh/Documents/ops-nn/matmul/weight_quant_batch_matmul/README.md` 给出的核心公式为：

```text
result = self @ ANTIQUANT(mat2) + bias
ANTIQUANT(mat2) = (mat2 + antiquantOffset) * antiquantScale
```

如果需要输出量化，则文档中描述为：

```text
result = (self @ ANTIQUANT(mat2) + bias) * quantScale + quantOffset
```

旧版 API 文档 `/Users/zzh/Documents/ops-nn/matmul/weight_quant_batch_matmul/docs/aclnnWeightQuantBatchMatmul.md` 的参数包括 `x1`、`x2`、`diagonalMatrix`、`deqOffset`、`deqScale`、`addOffset`、`mulScale`、`bias`、`transposeX1`、`transposeX2`、`antiquantScale`、`antiquantOffset` 和 `out`。

源码 `/Users/zzh/Documents/ops-nn/matmul/weight_quant_batch_matmul/op_host/op_api/aclnn_weight_quant_batch_matmul.cpp` 的关键分支为：

```text
if x1/x2 empty:
  Fill(out, 0) -> optional Cast/Add bias -> Cast/ViewCopy
InputPreProcess(contiguous + ND reformat)
M = transposeX1 ? x1[-1] : x1[-2]
if M <= 64:
  deqScale storage format = NC1HWC0
  WeightQuantBatchmatmul(x1, x2, bias, diagonalMatrix, deqOffset, deqScale, transposeX1, transposeX2)
else:
  Cast(x2, FP32)
  optional Add scalar antiquantOffset
  optional Muls scalar antiquantScale
  Cast(FP16)
  optional Add addOffset
  optional Mul mulScale
  MatMulNd or BatchMatmul with optional bias and transpose attrs
Cast(matmulOut, out dtype) -> ViewCopy(out)
```

`/Users/zzh/Documents/ops-nn/matmul/weight_quant_batch_matmul/op_host/op_api/weightQuantBatchmatmul.cpp` 注册了 L0 `WeightQuantBatchmatmul`，用于 fixpipe 分支，其内部细节不是普通基础 op 展开。

## 差异分析
- 差异等级：修改前为 `P3`，即 torch-chain route 缺失；修改后为 `P1/P2` 近似模型。
- 缺失语义：`M <= 64` fixpipe 分支的 packed `deqScale`、`diagonalMatrix`、storage format 和 rounding 未精确；`MatMulNd` 与 `BatchMatmul` 的真实分支、空 tensor fill、非连续 tensor 的转置限制、final ViewCopy、旧接口文档中的输出量化细节未完全表达。
- 对建模的影响：新模型能覆盖主要算术数据流和 GEMM 计算量，明显优于单个 `GEMM` 或完全 unsupported；但不能作为逐 bit 精确的量化/fixpipe golden。

## 修改方案
- 修改文件：
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/weight_quant_batch_matmul.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/expansions/__init__.py`
  - `/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py`
  - `/Users/zzh/Documents/tilesim/tests/ut/tools/pt_to_ir/test_op_mapper.py`
  - `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_weight_quant_batch_matmul_torch_modeling.md`
- 新 op chain：

```text
CAST -> ADDS -> MULS -> CAST -> ADD -> MUL -> GEMM -> ADD
```

fixpipe tensor 近似路径：

```text
CAST -> ADD -> MUL -> CAST -> GEMM
```

- 兼容性说明：仅新增 frontend expansion 和 alias，不新增后端 opcode，不修改 engineering model；普通 `matmul`/`bmm` 仍走原有 direct `GEMM`。

## 新老建模对比
- shape/dtype/attrs：smoke 使用 `x1` shape `(128, 64)`、`x2` shape `(64, 32)`、`addOffset/mulScale` shape `(1, 32)`、`bias` shape `(32,)`、`out` shape `(128, 32)`；`x1 FP16`、`x2 INT8`、`out FP16`；`transposeX1=False`、`transposeX2=False`、`antiquantScale=0.5`、`antiquantOffset=1.0`。
- 旧建模链路：无 torch-chain 建模入口。
- 旧建模 latency：无可跑入口，未记录。
- 新建模链路：

```text
CAST -> ADDS -> MULS -> CAST -> ADD -> MUL -> GEMM -> ADD
```

- 新建模 latency：未跑完整 cost/latency；本次只做 mapper/expansion smoke，确认 op chain 可生成。

## 结论/待确认

`aclnnWeightQuantBatchMatmul` 原先在 tilesim torch chain 中不可达。本次依据本地 ops-nn README 和 `aclnn_weight_quant_batch_matmul.cpp` 的明确 host 构图逻辑，新增了保守近似 expansion：先表达 `x2` 反量化，再进入 `GEMM`/batch GEMM，最后处理 bias 和 output cast。

已验证：

```text
/opt/anaconda3/envs/ZZH/bin/python -m py_compile core/frontend/adaptor/pytorch/expansions/weight_quant_batch_matmul.py core/frontend/adaptor/pytorch/expansions/__init__.py core/frontend/adaptor/pytorch/op_mapper.py tests/ut/tools/pt_to_ir/test_op_mapper.py
direct smoke: wq_batch_matmul smoke ok ['CAST', 'ADDS', 'MULS', 'CAST', 'ADD', 'MUL', 'GEMM', 'ADD']
```

`pytest` 在当前 conda 环境中不可用：

```text
/opt/anaconda3/envs/ZZH/bin/python: No module named pytest
```

本次未做在线搜索；结论基于 tilesim、ATK_CIDA 本地搜索结果和本地 ops-nn 源码。
