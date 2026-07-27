# aclnnQuantMatmulV5 Torch Modeling Audit

## 通路结论
- 通路分类：`unsupported`。本轮没有在 tilesim torch 链路中找到 exact `aclnnQuantMatmulV5`、`QuantMatmulV5`、`quant_matmul_v5` 或 `QuantBatchMatmulV4` 入口。
- pytorch_examples 是否可达：不可达。`/Users/zzh/Documents/tilesim/examples/api/operator_api/pytorch_examples` 未命中 `QuantMatmulV5`、`aclnnQuantMatmulV5`、`quant_matmul_v5` 或相关 quant matmul 名称。
- golden_adapter 是否可达：不可达。`/Users/zzh/Documents/ATK_CIDA-main/ascend` 和 `/Users/zzh/Documents/ATK_CIDA-main/gdd` 未找到 exact V5 golden；历史搜索中能看到 `QuantMatmulV4` 用例，但不能当成 V5 覆盖。
- op_mapper/expansion 是否可达：不可达。`/Users/zzh/Documents/tilesim/core/frontend/adaptor/pytorch/op_mapper.py:115` 到 `:119` 只把普通 `matmul/mm/bmm/linear/addmm` 映射到 `TileOpCode.GEMM`，没有量化矩阵乘、scale、offset、groupSize 或 V5 wrapper 入口。
- 是否仅存在后端 OpType：否。`/Users/zzh/Documents/tilesim/core` 和 `/Users/zzh/Documents/tilesim/ops/theoretical_model` 未找到 `QuantMatmulV5`、`QuantBatchMatmulV4` 或等价 backend theoretical model。
- 别名/命名判断：CANN exact ACLNN 名称是 `aclnnQuantMatmulV5`，内部 L0 分支会调用 `QuantBatchMatmulV4` 或 `QuantBatchMatmulV3`；这不等于 tilesim torch 链路已经支持 V5。

## Golden/示例入口

未找到可进入 tilesim torch 链路的 exact golden 或示例入口。

本轮搜索结论：

- tilesim：`rg -n "QuantMatmulV5|aclnnQuantMatmulV5|quant_matmul_v5|QuantBatchMatmulV4|quant_batch_matmul_v4|quant.*matmul|QuantMatmul" examples/api/operator_api/pytorch_examples core/frontend/adaptor/pytorch core ops/theoretical_model` 无命中。
- ATK_CIDA：`rg -n "QuantMatmulV5|aclnnQuantMatmulV5|quant_matmul_v5|QuantBatchMatmulV4|quant_batch_matmul_v4" /Users/zzh/Documents/ATK_CIDA-main/ascend /Users/zzh/Documents/ATK_CIDA-main/gdd` 无命中。
- docs 下没有既有 quant matmul audit 报告。

因此本轮没有可运行的 `golden_main.py` case，也没有能用来比较 old/new latency 的 torch route。

## tilesim 当前建模数学语义

exact `aclnnQuantMatmulV5` 当前没有建模数学语义。

tilesim 现有普通矩阵乘映射是：

`matmul/mm/bmm/linear/addmm -> TileOpCode.GEMM`

该链路只表达普通矩阵乘成本，无法表达 V5 的量化反量化数学：

- `x1Scale`、`x2Scale`、`yScale` 的 dtype/shape/广播和分组关系。
- `x2Offset`、`yOffset`、`bias` 在不同量化模式下的位置差异。
- `transposeX1`、`transposeX2` 对最后两轴矩阵乘维度和 scale shape 的影响。
- `groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32` 的分组语义。
- `A8W4`、`A8W8`、`A4W4`、`K-C/K-T`、`T-C/T-T`、`K-G`、`G-B/B-B/MX`、`T-CG` 等分支选择。

所以不能把普通 `GEMM` 路线视为 `aclnnQuantMatmulV5` 的有效 torch 建模。

## CANN 源码核心数学语义

本地 CANN source 存在，路径为 `/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4`。

文档 `/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/docs/aclnnQuantMatmulV5.md:18` 到 `:24` 说明 V5 是量化矩阵乘：A2/A3 兼容 V3/V4 功能；Ascend 950 增加 `G-B`、`B-B`、`T-CG`、`MX` 等量化模式以及 `fp8/fp4/hifloat8` 输入。

核心公式按量化模式分支：

- `K-G`：`out = ((x1 @ (x2*x2Scale)) + yOffset) * x1Scale`，或 `out = x1Scale * x2Scale * (x1 @ x2 - x1 @ x2Offset)`。
- `K-C/K-T`：常见形式为 `out = x1@x2 * x2Scale * x1Scale`；`bias INT32` 时是 `(x1@x2 + bias) * x2Scale * x1Scale`；浮点 `bias` 时是 `x1@x2 * x2Scale * x1Scale + bias`。
- `T-C/T-T`：常见形式为 `out = x1@x2 * x2Scale + x2Offset`、`(x1@x2 + bias) * x2Scale + x2Offset` 或 `x1@x2 * x2Scale + bias`；部分 `fp8` 场景还包含 `x1Scale`。
- `G-B/B-B/MX`：`out[m,n] = sum_j ((sum_k x1Slice*x2Slice) * (x1Scale[m/gsM,j] * x2Scale[j,n/gsN])) + bias[n]`。文档说明 `G-B`、`B-B`、`MX` 的 `[groupSizeM, groupSizeN, groupSizeK]` 分别只支持 `[1,128,128]`、`[128,128,128]`、`[1,1,32]`。
- `T-CG`：`out = (x1@(x2 * x2Scale)) * yScale`。

参数和约束方面，`/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/docs/aclnnQuantMatmulV5.md:229` 到 `:245` 给出 V5 两段式接口参数：

`x1, x2, x1Scale, x2Scale, yScale, x1Offset, x2Offset, yOffset, bias, transposeX1, transposeX2, groupSize, out`

同文档 `/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/docs/aclnnQuantMatmulV5.md:282` 到 `:452` 说明 `x1/x2` 支持 `INT4/INT8/INT32/float8/hifloat8/float4` 等 dtype，`x2Scale` 是必需量化参数，`x1Offset` 当前不支持且需要传入 `nullptr`，输出 dtype 支持 `FLOAT16/INT8/BFLOAT16/INT32/FLOAT32`。

host wrapper `/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/op_host/op_api/aclnn_quant_matmul_v5.cpp:1063` 到 `:1182` 展示执行流程：

- 校验必需输入、空 tensor、dtype/format、shape、groupSize。
- 对输入、scale、bias、offset 做 contiguous/format 处理，部分平台还会 `TransData` 到 `FRACTAL_NZ`。
- 非 `A8W4` 分支通过 `QuantMatmulChecker` 推断 `groupSizeReal`。
- `isA8W4 || isA8W8Perblock || isA4W4PergroupNonSymmetric` 时调用 `l0op::QuantBatchMatmulV4(...)`。
- 其他分支调用 `l0op::QuantBatchMatmulV3(...)`。
- 第二段接口 `/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/op_host/op_api/aclnn_quant_matmul_v5.cpp:1223` 到 `:1226` 通过 `CommonOpExecutorRun` 执行 executor。

图算子定义 `/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/op_graph/quant_batch_matmul_v4_proto.h:21` 到 `:86` 将 `QuantBatchMatmulV4` 定义为 antiquant 和 matmul 的融合算子，输入包含 `x1/x2/bias/x1_scale/x2_scale/y_scale/x1_offset/x2_offset/y_offset`，attrs 包含 `transpose_x1`、`transpose_x2`、`group_size`。

## 差异分析
- 差异等级：`P3`，原因是 torch 路由缺失。若误用普通 `GEMM` 代表 V5，则会升级为 `P0/P1` 级语义错误，因为输出公式、scale/offset/bias 位置、dtype/shape/group 分支都会不完整。
- 缺失语义：exact ACLNN V5 入口、ATK_CIDA V5 golden、`QuantBatchMatmulV4/V3` backend theoretical model、量化模式分支、scale/offset/bias/groupSize/transpose/NZ 处理。
- 对建模的影响：当前 tilesim 不能通过 torch 链路评估 `aclnnQuantMatmulV5`。普通 PyTorch `matmul` 的 `TileOpCode.GEMM` 只能作为非量化矩阵乘成本，不能宣称覆盖 V5。

## 修改方案
- 修改文件：仅新增本报告 `/Users/zzh/Documents/tilesim/docs/operator_audit/aclnn_quant_matmul_v5_torch_modeling.md`。
- 新 op chain：无。本轮不新增 `op_mapper`、不新增 expansion、不新增后端 `OpType`。
- 兼容性说明：保持代码不变。原因是 exact torch/golden route 不存在，而 CANN V5 分支矩阵很宽；在没有可运行 V5 case 的情况下，把它降成一个 generic `GEMM` 或临时 composite 会掩盖量化语义缺口。

## 新老建模对比
- shape/dtype/attrs：无用户指定 case；本轮也没有 exact V5 torch/golden case 可跑。
- 旧建模链路：无 exact `aclnnQuantMatmulV5` 链路。普通 `matmul/mm/bmm/linear/addmm -> GEMM` 与 V5 不等价。
- 旧建模 latency：不可得，route missing。
- 新建模链路：无变化。
- 新建模 latency：不可得，report-only。

## 结论/待确认

`aclnnQuantMatmulV5` 在本地 CANN 源码中语义明确，但在 tilesim torch 链路中目前不可达，也没有 exact backend theoretical model。按 torch-chain audit 口径，本轮结论是 `unsupported`，不做建模修改。

后续如果要支持它，建议先补一个明确入口和最小 case 集，而不是直接把名称映射到 `GEMM`：

- 确定来源：ATK_CIDA V5 golden、PyTorch 自定义函数/adapter，或项目内 ACLNN API 示例。
- 先选定一个受控分支，例如 `K-C/K-T` 的 `out = x1@x2 * x2Scale * x1Scale (+ bias)`，并显式记录 dtype、shape、scale shape、broadcast 和 `groupSize`。
- 再考虑将其拆为 `GEMM -> MUL/BROADCAST -> ADD/MUL` 等已有 `TileOpCode` 组合；其他模式保留 unsupported 或单独扩展。

## 验证记录
- tilesim 精确搜索：无 `aclnnQuantMatmulV5`、`QuantMatmulV5`、`quant_matmul_v5`、`QuantBatchMatmulV4` 命中。
- ATK_CIDA 精确搜索：无 exact V5 golden 命中。
- CANN 本地源码：已确认 `/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/docs/aclnnQuantMatmulV5.md`、`/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/op_host/op_api/aclnn_quant_matmul_v5.cpp`、`/Users/zzh/Documents/ops-nn/matmul/quant_batch_matmul_v4/op_graph/quant_batch_matmul_v4_proto.h` 存在并包含 V5 语义。
- py_compile/pytest：本轮没有修改 Python 代码，未运行。
- 在线搜索：未执行；本地 `/Users/zzh/Documents/ops-nn` 已包含 exact CANN 文档和源码。
