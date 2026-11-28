# QuantLightningIndexer A3 建模说明

## 建模范围

本模型对应 Atlas A3 / 910B3 的 `arch22` 实现，入口为
`experimental/attention/quant_lightning_indexer/op_kernel/quant_lightning_indexer.cpp`。
当前闭合的模板条件是：

- `query`: BSND、INT8、`N1=64`、`D=128`；
- `key`: BSND 或 PA_BSND、INT8、`N2=1`；实测对比使用 BSND；
- `weights/query_dequant_scale/key_dequant_scale`: FP16；
- `query_quant_mode=key_quant_mode=0`、`sparse_mode=0/3`、`return_value=False`；
- batch 内实际 Q/K 长度一致；按 host `SplitCore` 均匀切分 base block，支持一个 query-group 被拆成两个 fragment 后进入跨核 LD；
- S1 是 `s1BaseSize=ceil(256/N1)=4` 的整数倍；有效 K 长度在 2048 以内时按 128 对齐，超过 2048 时按 2048 对齐；
- `sparse_mode=3` 时逐 query row 使用源码的下三角有效 K，当前要求各行仍落在相同的 2048-token S2 tile 域，覆盖现有七个实测 case。

不满足上述条件会显式报错，不会自动套用其它分支的成本。

## 源码到任务图

主要源码：

- `arch22/quant_lightning_indexer_kernel.h`：`ProcessMain`、`ProcessBaseBlock`、`ProcessDecode`；
- `arch22/quant_lightning_indexer_service_cube.h`：`ComputeMm1`、`ProcessQk`、`ProcessWs`；
- `arch22/quant_lightning_indexer_service_vector.h`：`ProcessVec0`、`ProcessVec1`、`ProcessLD`；
- `arch22/quant_lightning_indexer_vector.h`：`SortAll`、`MergeSort`、`ExtractIndex`；
- `op_host/quant_lightning_indexer_tiling.cpp` 和 metadata AICPU：workspace、分核和负载均衡。

| TileSim task | 核 | 源码阶段 | 任务粒度 |
|---|---|---|---|
| `qli_vec0_weight` | AIV0 | `ProcessVec0` | `(B, query-group, fragment)`，每个分核 fragment 初始化自身 weight workspace |
| `qli_cube_load_inputs` | AIC | `ComputeMm1` 的首个 S2 tile | 每个 fragment 将 Q 与 scaled weights 搬入 L1 一次，供其全部 S2 tile 使用 |
| `qli_cube_mm1` | AIC | `ComputeMm1` | 每个 fragment 的每个 S2 tile 单独发布 score |
| `qli_vec1_topk` | AIV0/AIV1 | `ProcessVec1` | 每个 S2 tile 的两个 lane 分别读取自己的行，逐行在 UB 保留 TopK 供下一 tile 合并 |
| `qli_vec1_ld` | AIV0/AIV1 | `ProcessDecode/ProcessLD` | query-group 被拆为两个 fragment 时，合并 partial TopK 并输出索引 |

`weight_pipe` 和 `score_pipe` 表达源码中的双缓冲 workspace 及 CV 同步。
`score_pipe` 在每个 CV 组内有两个槽。每个 CV 组负责一个 fragment，AIC 按递增的 `local_kt` 发起 MM1，以 `local_kt % 2` 选择槽。该 fragment 的 token 随 `local_kt` 递增，两个 AIV lane 读完当前 tile 后，同槽才交给下一个使用它的 token。

## Ascend C API costmodel

以下主路径直接使用 Ascend C API TileOp，最终由
`CostModelSuite.ASCEND_C_API` 下探到对应 CCE：

- `DataCopy`：Query/Key ND2NZ、weight workspace 到 L1；
- `DataCopyPad`：weights、query scale、key scale、MM1 workspace 的 GM/UB 搬运；
- `Mul`、`Cast`、`Brcb`、`Duplicate`、`Adds`；
- `LoadData` 3D V2；
- `Mmad`：INT8 QK 和 FP16 weighted reduction；
- `Fixpipe`：QK INT32→FP16+ReLU，以及 FP32 MM1 结果写 workspace。

模型未做经验拟合。BSND 地址、`sparse_mode=3` 逐行有效 K，以及现有实测
case 触发的双 fragment `ProcessLD` 已按 arch22 源码表达；当前证据等级是
“主计算结构已闭合、周期未经过 A3 实测校准”。

## 替代 TileOp

下列源码 API 目前没有可直接使用的 A2/A3 Ascend C API handler，或现有 Python DSL
不能表达源码的目标 operand，因此按用户要求使用其它 TileOp，并通过
`costmodel_fallbacks` 暴露：

| 源码操作 | 当前替代 | 影响 |
|---|---|---|
| Key/weight `LoadData2D` | generic `COPY` (L1→L0B/L0A) | 搬运字节和路径保留；缺少 LoadData2D 启动/参数成本 |
| INT32 `Duplicate`、`Adds`、`ArithProgression` | FP32 `Duplicate`、`Adds` | 保留向量指令次数；INT32/FP32 吞吐差异待对应 handler 补齐 |
| `CrossCoreSetFlag/WaitFlag` | `Pipe.push/pop` | 依赖拓扑闭合；不计硬件跨核 flag 本身的周期 |
| 输出 `DataCopyPad` | generic `COPY` (UB→GM) | 搬运路径和字节保留；原因是 return-form DSL 不能绑定已有输出 region |
| `DataCopyCO12Dst + SetFixpipe*Flag` | `Fixpipe` | 使用同类 FIX pipeline/COPY leaf；参数由 `DEQF16/ROW_MAJOR` 显式携带 |

## 尚未覆盖的源码分支

- causal 行跨越不同 2048-token S2 tile 域时的条件 base-block replay；
- host `SplitCore` 产生不均匀 base-block 分配或超过两个 fragment 时的通用 `ProcessLD`；
- 非均匀 batch actual lengths、TND query 和非 128/2048 对齐的尾块；
- PageAttention block-table 标量取址成本；DSL 使用逻辑连续 Key/KeyScale 视图计搬运；
- `ICachePreLoad`、跨核 flag、`vbitsort`/`vmrgsort4` 和 `vreducev2` 叶子的 A3 实测周期。

这些边界均通过输入检查或本说明暴露；当前模型不宣称覆盖它们。
