# KvQuantSparseAttnSharedkv A5 建模说明

## 证据基线

- CANN 源码：`ops-transformer`，版本为 `master@10f6dc027b81f3f9030638e63c5cb89ee2b96968`。
- 目标架构：Ascend 950 / arch35，TileSim 配置为 `950PR_9599`。
- 本次实现没有使用独立的硬件实测结果或 CAModel 结果进行校准。

Host 侧在仅存在 `ori_kv` 时选择 `SWA`，同时存在 `cmp_kv` 时选择 `CFA`，存在
`cmp_sparse_indices` 时选择 `SCFA`。`N1=128` 时选择 Split-G，`N1=64` 时不使用
Split-G。BSND 和 TND 查询布局会先归一化为有效查询项，再进入相同的 Kernel 流水。

## 分支矩阵

| 分支 | 状态 | 选择条件 | Kernel 差异 | 验证方式 |
| --- | --- | --- | --- | --- |
| `swa_*_nosplit` | 可达 | 仅有 ori KV，N1=64 | 窗口 KV 反量化和 Attention | template 模式 UT |
| `swa_*_splitg` | 可达 | 仅有 ori KV，N1=128 | 两个 G 分区、四条 AIV lane | 通过 Split-G 条件的 template 模式 UT |
| `cfa_*_nosplit` | 可达 | ori + cmp KV，无稀疏索引，N1=64 | 窗口 KV 和压缩 KV 循环 | template 模式 UT |
| `cfa_*_splitg` | 可达 | ori + cmp KV，无稀疏索引，N1=128 | 压缩路径加 Split-G | 与 CFA/Split-G 共用 lowering |
| `scfa_*_nosplit` | 可达 | 存在 cmp 稀疏索引，N1=64 | 页表地址 VF 加稀疏 gather | lowering UT |
| `scfa_*_splitg` | 可达 | 存在 cmp 稀疏索引，N1=128 | 稀疏地址 VF 加 Split-G | template 模式 UT |

## 源码阶段与 API 映射

| 源码位置或辅助函数 | 源码 API | DSL / MIR | 状态 | 说明 |
| --- | --- | --- | --- | --- |
| `scfa_block_vector.h::CopyInKvNotSparse/ProcessSparseKv` | `DataCopyPad` | `T.compute.data_copy_pad` / `ts.data_copy_pad` | 结构建模 | 保留 GM 到 UB 的搬运字节数和执行阶段；简化 PA 分片、尾块 burst 和稀疏地址驱动的读取 |
| `scfa_block_vector.h::CopyOutKvUb2Gm` | `DataCopy` | `T.compute.data_copy_pad` | 结构建模 | 按 AIV 有效行写入 NZ 布局的 GM 槽，目标行距按 16 行对齐 |
| `scfa_block_cube.h::IterateLoadQK` 的 KV 搬运 | 两次 `DataCopy` | `kvqsa_load_qk` | 结构建模 | 每个 AIC 各搬两个 D 半块至同一 L1 槽；BMM1 和 BMM2 按各自需要读取这份数据 |
| `scfa_block_cube.h::CopyQGmToL1` | `DataCopy` ND2NZ 辅助函数 | `T.compute.data_copy(overload="nd2nz")` | 展开建模 | 使用公开 DataCopy 格式重载表达该辅助函数 |
| `matmul.h::LoadDataToL0A/B` | `LoadData2DParamsV2` | `T.compute.load_data(overload="3d_v2")` | API 替代 | 当前 A5 handler 没有 2D 重载；保留结构和字节数，但 CCE 序列不同 |
| `scfa_block_cube.h::IterateBmm1SCFA` | `LoadDataWithTranspose`、MMAD、`Fixpipe` | 对应 TileOp | 结构建模 | 保留两个 K=256 的 MMAD 半块及 L0C 输出；抽象辅助配置和运行时缓冲协议 |
| `scfa_block_cube.h::IterateBmm2SCFA` | `LoadData`、MMAD、`Fixpipe` | 对应 TileOp | 结构建模 | 保留对共享反量化 KV 的 P 次迭代；仍抽象 LoadData2D 和运行时缓冲协议 |
| `AntiquantVFImplFp8D448` | Reg/MicroAPI cast、broadcast load、mul、deinterleave/store | `with T.vf` | 可执行替代 | FP8 转换使用已有的 F16-to-F32 时序形式；分布式 load 和交错 store 使用普通 load/store 时序形式 |
| `GetKVPhyAddrVFImpl` | `DataCopyGather` 和整数地址运算 | `with T.vf` | 可执行替代 | 页表 gather 在地址运算前使用普通 load 时序形式 |
| `ProcessVec1*`、`UpdateExpSumAndExpMaxVF` | Reg/MicroAPI online softmax | `with T.vf` | 可执行替代 | 将完整的两阶段 reduce 和布局实现简化为可执行的依赖骨架，具体差异见后文 |
| `InitSinksBuffer`、首次 `ProcessVec1` | `DataCopyPad`、由 sink 初始化的 max/sum | 仅保留输入和状态 shape | 缺失 | 目前无法让所有逻辑 Vec1 任务安全共享每条 AIV 仅执行一次的初始化 |
| `ProcessMainLoop` 跨核缓冲区和 flag | buffer Set/Wait/CrossCore | pipe token 和共享 region | 语义建模 | 保留阶段间 RAW 顺序，不复现逐指令的同步时序 |
| metadata 任务分配 | 运行时 GM metadata | 基于 shape 上界的轮询式核分配 | 不支持精确放置 | 无法从形式化 shape metadata 获得运行时 metadata 的具体值 |

算子 wrapper 选择 `CostModelSuite.ASCEND_C_API`。测试要求已建模的公开 API 不产生
`costmodel_fallbacks`。已明确记录的 LoadData2D 替代仍会进入 LoadData A5 handler，但并不与
源码重载精确匹配。

## 近似与替代完整清单

本节是该模型的精度约束清单，各分类含义如下：

- **等价拆分**：保留数学运算，但不保证融合指令的时序和中间结果舍入完全一致。
- **时序代理**：保留可执行依赖和近似的指令类别，但所用指令并非源码指令。
- **结构抽象**：在更高层级保留工作量、字节数或执行顺序，不逐条复现源码指令。
- **结构省略**：当前模型没有表达对应源码操作及其周期。

### 输入、切分与任务放置

| 源码行为 | 当前模型 | 类型 | 精度影响 |
| --- | --- | --- | --- |
| FLOAT8_E4M3FN 和 HIFLOAT8 使用不同的 Kernel 特化 | 两者都映射到 TileSim `DType.FP8`，`kv_quant_mode` 仅保留分支身份 | 类型抽象 | 两种格式当前使用相同的 VF 时序 |
| `metadata[1024]` 提供精确的逐核范围、空闲任务及预取、排空信息 | 根据 shape 和属性推导选中 token 总数，并轮询放置逻辑工作 | 结构抽象 | 无法复现逐核负载不均、空闲核和 metadata 驱动的循环边界 |
| 运行时 PA block table 和稀疏索引决定 KV 物理地址 | 保留地址 VF，但后续 `DataCopyPad` 读取逻辑 `cmp_kv` 切片，没有消费计算得到的地址 | 结构抽象 | 稀疏地址计算具有时序工作量，但不会控制模型中的 GM 访问区域 |
| 最后一个 S2/G tile 使用运行时行数、尾块大小和对齐、非对齐专用分支 | 大部分 VF 循环和搬运次数均按完整的 `S2_BASE=128`、`G_TILE/2` 执行 | 完整 tile 近似 | 非完整尾块可能被高估，且不会选择对应的精确 VF 分支 |
| GM KV 和 L1 KV 的三缓冲复用 | GM 槽按共享核组分配，L1 槽按 AIC 分配。两条数据 pipe 均启用 `fixed_slots` | 结构建模 | 生产任务通过 `push(token=t, slot=s)` 指定槽号，首次写入前占槽。消费者 `pop` 后从匹配 token 继承槽号。GM 等本组所有 LoadQK 读完，L1 等本 AIC 的 BMM1、BMM2 都读完，下一份数据才可写入同槽。跨任务核对同一 workspace、AIC、槽号、有效范围及读写时间。 |

### 数据搬运与 Cube 计算

| 源码行为 | 当前模型 | 类型 | 精度影响 |
| --- | --- | --- | --- |
| `LoadData2D/LoadData2DParamsV2` 将 Q/V 搬入 L0A/L0B | `T.compute.load_data(overload="3d_v2")` | API 替代 | 搬运字节数和 Cube 阶段仍可见，但 CCE 序列和周期模型来自另一重载 |
| PA 搬运使用运行时物理地址、burst、stride、尾块参数和 buffer 切换 | 公开 `DataCopy`/`DataCopyPad` TileOp 使用 shape 可见的字节数和固定 tile 参数 | 结构抽象 | 省略精确 PA 分片、尾块 burst、cache 行为和源 buffer 切换 |
| 源码辅助函数管理 L1/L0 双缓冲以及 MMAD/Fixpipe 前后的配置 | 直接发射两个 K=256 MMAD 半块、LoadData 和 Fixpipe | 结构抽象 | 保留主要 Cube 工作量，但缺少辅助、控制指令和部分可重叠机会 |
| `view` 仅表示指针和 region metadata | 从 Ascend C API suite 回退到默认的零周期 metadata 模型 | costmodel 回退 | 不计直接周期，仅保留 region 关系 |

### `AntiquantVFImplFp8D448`

| 源码指令或行为 | 当前 VF 指令 | 类型 | 精度影响 |
| --- | --- | --- | --- |
| 带 post-update 的 `LoadAlign<DIST_UNPACK4_B8>` | 普通 `VLDS` | 时序代理 | 未表达 unpack 分布、post-update 地址行为及其延迟 |
| FP8/HIF8 `Cast<float, KV_T>` | `VCVT_F16_TO_F32` | 时序代理 | 使用最接近的现有转换形式，并非 8-bit float 转换 |
| 用于逐 tile scale 的 BF16 `LoadAlign<DIST_BRC_B16>` | 普通 FP32 `VLDS` | 时序代理 | 未表达 broadcast 分布和 BF16 load 形式 |
| FP32 到 BF16 cast trait | `VCVT_F32_TO_F16` | 时序代理 | VfSimulator 具有 FP16 形式，但没有 BF16 形式 |
| 带 mask 的 BF16 multiply | FP32 `VMUL` | 时序代理 | 保留运算依赖，但 BF16 吞吐、mask 和舍入行为不同 |
| 两路转换结果的 `DeInterleave` | 省略，一路结果直接进入 store | 结构省略 | 缺少布局指令成本和精确输出打包过程 |
| `StoreAlign<DATA_BLOCK_COPY, POST_MODE_UPDATE>` | 普通 `VSTS` | 时序代理 | 未表达 store 分布、block stride 和 post-update 语义 |
| 独立的 448 维主体和 64 维 rope 尾段，包括 `Duplicate`、半宽 mask 和 rope copy | 一个统一的四 block 循环 | 结构抽象 | 未复现尾段专用指令、rope 路径和 mask |

### `GetKVPhyAddrVFImpl`

| 源码指令或行为 | 当前 VF 指令 | 类型 | 精度影响 |
| --- | --- | --- | --- |
| 稀疏索引 load、`Muls`、`ShiftRights`、`Sub` 和物理页偏移计算 | 两个普通 `VLDS` 后接一个 `VADDS` | 依赖骨架 | 大部分整数地址运算没有计入周期 |
| 从页表执行 `DataCopyGather` | 普通 `VLDS` | 时序代理 | 缺少 gather 延迟和索引访存行为 |
| 使用 `Mull`、产生进位的 `Add` 和 `AddC` 构造 64 位地址 | 省略 | 结构省略 | 缺少高低位运算和进位依赖 |
| 尾块 mask、非法地址填充和输出 store | 省略 | 结构省略 | 缺少尾块工作量和结果地址写回 |

这是当前稀疏路径中最主要的低估风险之一。

### `ProcessVec1NoUpdate` 与 `ProcessVec1Update`

| 源码指令或行为 | 当前 VF 指令 | 类型 | 精度影响 |
| --- | --- | --- | --- |
| 第一阶段：分别缩放两个 64 元素半块并写回，通过 `Max` 合并后执行 `Reduce<MAX>` | 每个半块使用 `VMULS` + `VCMAX` 骨架 | 结构抽象 | 简化精确的双半块 max/reduce 序列和 score 写回 |
| 使用 `StoreUnAlign/Post` 写回逐行 max/sum，并执行 `LocalMemBar<VEC_STORE,VEC_LOAD>` | 普通 `VSTS`，省略 LocalMemBar | 时序代理和省略 | 缺少非对齐 store 成本和 VF 内部 memory barrier 时序 |
| 第二阶段的 `LoadAlign<DIST_BRC_B32>` 和 `DIST_DINTLV_B32` | 普通 `VLDS` | 时序代理 | 缺少 broadcast/deinterleave load 行为 |
| 融合 `ExpSub` | `VSUB` 后接 `VEXP` | 等价拆分 | 保留数学依赖，但融合时序和舍入行为不同 |
| 两个指数半块相加后执行 `Reduce<SUM>` | 每个半块使用 `VCADD` 骨架 | 结构抽象 | 简化精确的先加后 reduce 拓扑 |
| 两种 BF16 cast trait、`Or` 打包和 `StoreAlign<DATA_BLOCK_COPY>` | 每个半块使用一个 `VCVT_F32_TO_F16` 和普通 `VSTS` | 时序代理 | 缺少 BF16 形式、OR 打包、布局和 block-copy 时序 |
| update 路径的临时缓冲区、两个 LocalMemBar 及源码定义的 max/sum 状态交换 | QueuePipe 状态加 `VLDS/VMAX/VMUL/VADD/VSTS` | 结构抽象 | 保留状态依赖，但简化临时缓冲区流量和 barrier 成本 |
| 对齐 128、非对齐不超过 64、非对齐 65～128 三种实现及其尾块 mask | 一个固定 `S2_BASE=128` 的指令骨架 | 分支抽象 | 未表达不同分支的专用指令和部分尾块成本 |
| 由 sink 初始化的首次 max/sum | 校验 sink 存在，但不发射 `InitSinksBuffer` | 结构省略 | 缺少 sink 初始化及其对首次 softmax update 的影响 |

### `FlashUpdateBasicVF`、`FlashUpdateLastBasicVF` 与 `LastDivNewVF`

| 源码指令或行为 | 当前 VF 指令 | 类型 | 精度影响 |
| --- | --- | --- | --- |
| 用于 exp-max/exp-sum 的 `LoadAlign<DIST_BRC_B32>` | 普通 `VLDS` | 时序代理 | 缺少 broadcast load 延迟和分布行为 |
| 融合 `MulDstAdd(pre, scale, cur)` | `VMUL` 后接 `VADD` | 等价拆分 | 保留数值依赖，但融合时序和中间结果舍入不同 |
| `StoreAlign<DIST_NORM_B32>` | 普通 `VSTS` | 时序代理 | 未表达源码 store 分布 |
| `CreateMask`/`UpdateMask` 和带 mask 的尾块 store | 省略 mask，循环使用固定完整维度 | 结构省略 | 缺少尾块、谓词指令成本和非活跃 lane 行为 |
| 最终 BF16 输出转换 | 在 `VSTS` 前使用 `VCVT_F32_TO_F16` | 时序代理 | 使用已有 FP16 形式保留输出类型意图，并非精确 BF16 时序 |

### 同步及继承的 costmodel 限制

| 源码行为 | 当前模型 | 类型 | 精度影响 |
| --- | --- | --- | --- |
| buffer Set/Wait/CrossCore、TQue 操作和源码预取、排空协议 | QueuePipe token 加 RAW 依赖 | 语义抽象 | 保留执行顺序，但指令发射成本、同步等待和队列反压并不精确 |
| 源码按 query、tile 和双 lane 推进在线 softmax 流水 | 算子使用 `WavefrontPolicy`，并按 `(query, tile, lane)` 展开 update/middle 任务 | 调度语义 | 防止通用字典序调度先填满后续 token 导致有界 pipe 无可运行任务；不等价于硬件的真实并发调度 |
| Ascend C API 内部的状态和配置指令 | 委托给当前 A5 Ascend C API handler | 继承限制 | handler 中的 placeholder、零周期控制指令或近似 form 都会影响该算子 |
| GM/L1/L0/UB 搬运和 Fixpipe | 委托给当前带宽和 Fixpipe 模型 | 继承限制 | 结果依赖配置的带宽、启动延迟以及尚不完整的流水重叠模型 |

该算子 DSL 中已经没有 `VPLACEHOLDER`。这只说明 VF 数据流可以执行，不代表上述时序代理和
结构抽象已经成为精确指令模型。

## 精度边界

当前实现是基于源码的第一版结构模型，尚未校准。分支和 lowering 测试使用确定性的 VF adapter
stub。可执行 VF 路径也使用 `VfSimulator` 源码仓进行了验证：发射出的 8 类 VF
segment 均可在不含 placeholder 的情况下完成。单 query 的 SWA、CFA、SCFA case 分别为
22.2843 us、44.5686 us 和 112.6032 us。这些数字只证明仿真路径可以运行；源码中尚不受
支持的指令仍使用上文列出的时序替代。

主要待完善项如下：

1. 补充 A5 `LoadData2D/LoadData2DParamsV2` lowering，替换临时使用的 `3d_v2`。
2. 读取或回放具体的 `metadata[1024]` 值，复现精确的逐核任务范围、空闲核行为以及预取、排空循环。
3. 建模每条 AIV 仅执行一次的 `InitSinksBuffer` 搬运和由 sink 初始化的首次 online-softmax
   update，同时避免对每个逻辑 query 重复计算该成本。
4. VfSimulator 支持精确 ISA form 后，替换当前 FP8/HIF8 cast、分布式 load/store、寄存器
   gather 和 BF16 时序代理。
5. 使用 CAModel 或硬件 trace 校验 S2 尾块、PA 分片以及 SWA/CFA/SCFA 的 tile 数量。

在上述问题解决前，当前交付状态是**可运行的结构模型**，而不是“已完成硬件精度校准”的模型。

## Current VF backend representation

Packed FP4/FP8/E8M0 buffers use INT8 byte storage in the DSL, preserving
the source byte counts. Public dtype validation remains in the operator.
Floating-point register instructions use the existing FP16/FP32 timing
proxies; unsupported packing and conversion semantics remain documented
placeholders. This is a structural timing model, not a numerical emulator.
