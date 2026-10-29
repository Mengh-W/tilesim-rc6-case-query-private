# A5 MicroAPI 到微指令映射参考

本文用于指导 A5 / Arch35 RegBase 源码的建模：如何判断一段 Ascend C 代码是高阶封装、MicroAPI，还是最终需要映射到 TileSim VF / 微指令的操作；以及如何把高阶 helper 展开到可建模的微指令序列。

这份表不是硬件 ISA 手册。它的定位是 TileSim 建模参考：先依据本地 `ops-nn` 源码和 CANN 包头文件建立候选映射，再用 `msprof op simulator --soc-version=Ascend950PR_9599` 产生的 CAModel `trace.json` / `*_instr_exe.csv` 校准最终指令名、数量和数据量。

## 术语分层

| 层级 | 典型形式 | 建模含义 |
| --- | --- | --- |
| 算子算法层 | `CalculateY`、`CalculateXAdd`、`ComputeFormerImplV2` | 控制 tiling、循环、分支和双缓冲，不直接等于微指令。 |
| 算子公共 helper | `LoadRegForDtype`、`StoreRegForDtype`、`CalculateSquareReduceSum` | 算子仓里封装的函数，需要继续下沉展开。 |
| Ascend C MicroAPI | `AscendC::MicroAPI::DataCopy`、`Add`、`Mul`、`ReduceSum`、`Cast`、`RegTensor`、`MaskReg` | RegBase 的核心 API，通常可映射到 VF 指令或 VF 记录项。 |
| CCE / CAModel 指令层 | `VLDS`、`VSTS`、`VADD`、`VMUL`、`VCVT_*`、`VCADD` 等 | TileSim VF costmodel 的目标粒度。必须用 CAModel trace 验证。 |

## 如何识别 MicroAPI 和高阶封装

### MicroAPI 的识别规则

满足以下特征之一，基本可以判断为 MicroAPI 层：

- 使用 `AscendC::MicroAPI::` 命名空间，或文件中有 `using namespace AscendC::MicroAPI`。
- 使用 `RegTensor<T>`、`MaskReg`、`LoadDist`、`StoreDist`、`MaskPattern`、`MemType`。
- 代码位于 `__VEC_SCOPE__` 作用域内，且操作对象是寄存器和 UB 指针。
- 函数签名类似 `DataCopy<T, LoadDist::...>(reg, ub_ptr)`、`Mul(dstReg, srcReg, srcReg, preg)`。

### 高阶 helper 的识别规则

满足以下特征时，不应直接作为一条微指令建模：

- 函数定义不在 `AscendC::MicroAPI` 命名空间内，例如 `NormCommonRegbase::LoadRegForDtype`。
- 函数体内部继续调用 `DataCopy`、`Cast`、`Add`、`ReduceSum` 等 MicroAPI。
- 函数名表达算法动作，例如 `CalculateSquareReduceSum`、`DichotomyAdd`、`ComputeMultiLevelRstd`。

这类 helper 需要先展开，再建模展开后的 MicroAPI。

### 不是 RegBase MicroAPI 的情况

以下通常属于传统 Ascend C / LocalTensor 层，不应直接按 VF 指令逐条建模：

- 参数是 `LocalTensor<T>`、`GlobalTensor<T>`，而不是 `RegTensor<T>`。
- 使用 `DataCopyPad`、`DataCopyExtParams`、`EnQue`、`DeQue`、`TQue`。
- 调用形式是 `Add(dstLocal, srcLocal, srcLocal, count)` 这类整段 LocalTensor vector API。

这些可以继续用 TileSim 的 TileOp / compute DSL 表达，除非源码明确进入 `__VEC_SCOPE__` 并使用 RegBase MicroAPI。

## 展开流程

1. 建立命名空间上下文：扫描 `using namespace AscendC::MicroAPI`、`using AscendC::MicroAPI::*` 和 include。
2. 找 helper 定义：优先在当前算子目录、`norm_common`、公共 `op_kernel` 中查找函数实现。
3. 展开 helper：把 `LoadRegForDtype`、`StoreRegForDtype` 这类函数展开成 `DataCopy` / `Cast` / `DataCopy` 序列。
4. 建立候选微指令：根据 MicroAPI 名称、dtype、`LoadDist` / `StoreDist` 生成 TileSim `T.vinst.*` 或 `VPLACEHOLDER`。
5. 跑 CAModel 校准：使用 `msprof op simulator --soc-version=Ascend950PR_9599`，比对 `trace.json` 和 `*_instr_exe.csv` 的指令名、数量、泳道、数据量。
6. 更新 TileSim：已确认且当前 VFSim 可执行的映射写成 VF 指令；已确认但当前 VFSim / TileSim 表达不了的操作写 `VPLACEHOLDER`。此时 `source_op` 必须写目标微指令 / 指令序列名，原始 CANN API 写入 `source_api`，并按需保留 `dist` / `target_sequence` / `reason`。

## 已确认的 helper 展开

本节依据本地源码：

- `/Users/wangxingkai/CLionProjects/ops-nn/norm/norm_common/op_kernel/reduce_common_regbase.h`
- `/Users/wangxingkai/CLionProjects/ops-nn/norm/add_rms_norm/op_kernel/arch35/add_rms_norm_regbase_common.h`

### `LoadRegForDtype<T>`

源码逻辑：

```cpp
template <typename T, LoadDist FLOAT_LOAD_DIST = LoadDist::DIST_NORM,
          LoadDist NON_FLOAT_LOAD_DIST = LoadDist::DIST_UNPACK_B16>
__aicore__ inline void LoadRegForDtype(__local_mem__ T* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<float, FLOAT_LOAD_DIST>(dst, src + offset);
    } else {
        RegTensor<T> srcReg;
        DataCopy<T, NON_FLOAT_LOAD_DIST>(srcReg, src + offset);
        Cast<float, T, castTraitB162B32>(dst, srcReg, preg);
    }
}
```

建模展开：

| dtype | 展开结果 | TileSim 建模 |
| --- | --- | --- |
| `float` | `DataCopy<float, DIST_NORM>` | `T.vinst.vlds(dst)` |
| `half` / `bfloat16_t` | `DataCopy<T, DIST_UNPACK_B16>` + `Cast<float, T>` | `T.vinst.vlds(tmp)` + `T.vinst.vcvt_f16_to_f32(dst, tmp)`；BF16 先用 placeholder 或注明近似。 |

### `StoreRegForDtype<T>`

源码逻辑：

```cpp
template <typename T, StoreDist FLOAT_STORE_DIST = StoreDist::DIST_NORM,
          StoreDist NON_FLOAT_STORE_DIST = StoreDist::DIST_PACK_B32>
__aicore__ inline void StoreRegForDtype(__local_mem__ T* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<T, FLOAT_STORE_DIST>(dst + offset, src, preg);
    } else {
        RegTensor<T> dstReg;
        Cast<T, float, castTraitB322B16>(dstReg, src, preg);
        DataCopy<T, NON_FLOAT_STORE_DIST>(dst + offset, dstReg, preg);
    }
}
```

建模展开：

| dtype | 展开结果 | TileSim 建模 |
| --- | --- | --- |
| `float` | `DataCopy<float, DIST_NORM>` | `T.vinst.vsts(src)` |
| `half` / `bfloat16_t` | `Cast<T, float>` + `DataCopy<T, DIST_PACK_B32>` | `T.vinst.vcvt_f32_to_f16(tmp, src)` + `T.vinst.vsts(tmp)`；BF16 先用 placeholder 或注明近似。 |

## MicroAPI 映射表

| 源码 MicroAPI / helper | 语义 | 候选 CCE / VF 指令 | TileSim 当前表达 | 置信度 | 校验要求 |
| --- | --- | --- | --- | --- | --- |
| `RegTensor<T>` | VF 寄存器对象 | 无独立指令 | `T.alloc_reg` / 操作数 | 高 | 不计指令数量。 |
| `MaskReg` / `CreateMask` / `UpdateMask` | 谓词 / mask 设置 | `plt_b8/b16/b32(..., POST_UPDATE)` / `pset_b*` | `VPLACEHOLDER(source_op="PLT_POST_UPDATE", source_api="UpdateMask")` | 中 | 看 CAModel 是否出现独立 mask 指令；即使 VFSim 暂不支持，也记录目标指令名。 |
| `DataCopy<T, LoadDist::DIST_NORM>(reg, ub)` | UB 到寄存器常规加载 | `VLDS` / load 类 | `T.vinst.vlds(reg)` | 高 | 核对 load 数量和元素数。 |
| `DataCopy<T, LoadDist::DIST_UNPACK_B16>(reg, ub)` | B16 加载并按布局 unpack | `VLDS` + unpack 语义 | `T.vinst.vlds(tmp)`，必要时加 `VCVT` 或 placeholder | 中 | 半精度 / BF16 必须用 CAModel 确认是否拆成 load+convert。 |
| `DataCopy<float, LoadDist::DIST_BRC_B32>(reg, ub)` | scalar B32 broadcast load | `vlds` with `LoadDist::DIST_BRC_B32` | `VPLACEHOLDER(source_op="VLDS_DIST_BRC_B32", source_api="DataCopy<LoadDist::DIST_BRC_B32>", dist="DIST_BRC_B32")`，或未来给 `vlds` 增加 dist metadata | 高 | CANN 已坐实是 `vlds`，TileSim 还缺 dist 表达。 |
| `DataCopy<T, StoreDist::DIST_NORM>(ub, reg, mask)` | 寄存器常规写回 UB | `VSTS` / store 类 | `T.vinst.vsts(reg)` | 高 | 核对 store 数量和元素数。 |
| `DataCopy<T, StoreDist::DIST_PACK_B32>(ub, reg, mask)` | B32 pack 后写回 B16 | `vsts` with `StoreDist::DIST_PACK_B32`，常配合前置 `vcvt` | `T.vinst.vcvt_f32_to_f16(tmp, reg)` + `VPLACEHOLDER(source_op="VSTS_DIST_PACK_B32", source_api="DataCopy<StoreDist::DIST_PACK_B32>", dist="DIST_PACK_B32")`；未来改成 dist-aware `vsts` | 高 | CANN 已坐实是 `vsts`，TileSim 还缺 dist 表达。 |
| `DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ub, reg, VL1)` | 只写第一个 B32 lane | `vsts` with `StoreDist::DIST_FIRST_ELEMENT_B32` | `VPLACEHOLDER(source_op="VSTS_DIST_FIRST_ELEMENT_B32", source_api="DataCopy<StoreDist::DIST_FIRST_ELEMENT_B32>", dist="DIST_FIRST_ELEMENT_B32")`；未来改成 dist-aware `vsts` | 高 | CANN 已坐实是 `vsts`，TileSim 还缺 dist 表达。 |
| `Add(dst, a, b, mask)` | 向量加 | `VADD` | `T.vinst.vadd(dst, a, b)` | 高 | 核对数量。 |
| `Adds(dst, a, scalar, mask)` | 向量加标量 | `VADDS` | `T.vinst.vadds(dst, a, scalar)` | 高 | 核对数量。 |
| `Mul(dst, a, b, mask)` | 向量乘 | `VMUL` | `T.vinst.vmul(dst, a, b)` | 高 | 核对数量。 |
| `Muls(dst, a, scalar, mask)` | 向量乘标量 | `VMULS` | `T.vinst.vmuls(dst, a, scalar)` | 高 | 核对数量。 |
| `Div(dst, a, b, mask)` | 向量除 | `VDIV` | `T.vinst.vdiv(dst, a, b)` | 高 | 核对数量和 latency。 |
| `Sqrt(dst, a, mask)` | 向量开方 | 默认路径为 `vsqrt`；高精度模式会展开为多条指令 | `VPLACEHOLDER(source_op="VSQRT", source_api="Sqrt")`，等 VFSim 支持后补 `VSQRT` | 高 | CANN 已坐实默认下沉为 `vsqrt`，TileSim 当前无 `VSQRT`。 |
| `Duplicate(dst, scalar, mask)` | 标量广播到寄存器 | `VDUP` | `T.vinst.vdup(dst, scalar)` | 中 | 看 CAModel 是否将常量折叠。 |
| `Cast<float, half/bfloat16_t>` | B16 到 FP32 | `VCVT_F16_TO_F32` / BF16 变体 | `T.vinst.vcvt_f16_to_f32`；BF16 用 placeholder 或注明近似 | 中 | dtype 必须区分。 |
| `Cast<half/bfloat16_t, float>` | FP32 到 B16 | `VCVT_F32_TO_F16` / BF16 变体 | `T.vinst.vcvt_f32_to_f16`；BF16 用 placeholder 或注明近似 | 中 | dtype 必须区分。 |
| `ReduceSum(dst, src, mask)` | 寄存器内 reduce sum | B64 以外的普通路径为 `vcadd`；B64 会拆多条 | `T.vinst.vcadd(dst, src)` | 高 | CANN 已坐实 AddRMSNorm 普通路径为 `vcadd`，VFSim 支持 `VCADD`。 |
| `LocalMemBar<...>()` | VF 内存依赖屏障 | `mem_bar(...)`，如 `VEC_STORE -> VEC_LOAD` 为 `mem_bar(VST_VLD)` | `VPLACEHOLDER(source_op="MEM_BAR_VST_VLD", source_api="LocalMemBar<VEC_STORE,VEC_LOAD>")` 或依赖边 | 高 | 作为依赖 / barrier，不按普通 vec compute 计时。 |
| `Copy<..., MaskMergeMode::...>` | 寄存器拷贝 / merge | copy / select 类 | `VPLACEHOLDER(source_op="Copy")` | 低 | 需要 CAModel 和 CANN 头文件确认。 |
| `DataCopyGather` / `DataCopyScatter` | gather/scatter load/store | gather/scatter 类 | `VPLACEHOLDER` | 低 | 需单独 micro-benchmark。 |

## CANN 包源码检查方法

在 910B3 环境上检查 CANN 9.0 包时，按以下顺序执行。910B3 只是运行宿主，A5 目标由 `Ascend950PR_9599` 选择。

当前已在 910B3 环境确认过以下入口路径存在：

- `/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/tikcpp/tikcfw/kernel_operator.h`
- `/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/asc/impl/micro_api/kernel_micro_datacopy_intf_impl.h`
- `/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/asc/impl/micro_api/dav_m510/kernel_micro_datacopy_load_impl.h`
- `/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/asc/impl/micro_api/dav_m510/kernel_micro_datacopy_store_impl.h`
- `/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/asc/impl/micro_api/dav_m510/kernel_micro_vec_binary_impl.h`
- `/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/asc/impl/micro_api/dav_m510/kernel_micro_vec_unary_impl.h`
- `/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/asc/impl/micro_api/dav_m510/kernel_micro_vec_reduce_impl.h`

```bash
source /usr/local/Ascend/cann-9.0.0-beta.1/set_env.sh
export CANN_HOME=/usr/local/Ascend/cann-9.0.0-beta.1
export ARCH=aarch64-linux

find "$CANN_HOME" -name 'kernel_operator*.h' -o -name '*micro*api*.h' -o -name '*reg*.h'
grep -R "namespace MicroAPI" "$CANN_HOME/include" "$CANN_HOME/$ARCH/include" 2>/dev/null | head -50
grep -R "enum class LoadDist\\|LoadDist::DIST_\\|StoreDist::DIST_" "$CANN_HOME/include" "$CANN_HOME/$ARCH/include" 2>/dev/null | head -100
grep -R "RegTensor\\|MaskReg\\|ReduceSum" "$CANN_HOME/include" "$CANN_HOME/$ARCH/include" 2>/dev/null | head -100
```

如果 `$CANN_HOME/include` 里搜不到，继续搜 `$CANN_HOME/$ARCH/asc/impl/micro_api` 和 `$CANN_HOME/$ARCH/tikcpp/tikcfw`。如果 CANN 包中只有模板包装或内建函数包装，继续使用 CAModel 的 `*_instr_exe.csv` 作为最终证据。

## CAModel 校验要点

- 必须使用 `msprof op simulator`，不能用普通 `msprof op` 替代。
- A5 / Arch35 使用 `--soc-version=Ascend950PR_9599`。
- 成功采集必须同时有 `simulator/trace.json`、`simulator/visualize_data.bin` 和至少一个有有效指令行的 `*_instr_exe.csv`。
- 对比顺序：case 一致性 -> 核数 / lane -> 指令数量 -> 搬运数据量 -> 依赖关系 -> component time -> E2E time。
- 对未知 MicroAPI，不允许 silent fallback。要么实现明确 VF 指令，要么用 `VPLACEHOLDER` 保留源码语义和未支持原因。

## TileSim 建模约定

- `with T.vf(...)` 只写 RegBase VF 级操作，不混入 TileOp 级 `T.compute.*`。
- 源码 helper 不能在 DSL 中作为黑盒一笔带过，必须展开到 MicroAPI 序列。
- 已有 VFSim 支持的指令写成 `T.vinst.<mnemonic>`。
- 当前 VFSim 不支持但源码存在的操作写成 `T.vinst.vplaceholder(..., source_op="目标微指令名", source_api="原始API", reason="...")`；`source_op` 不再写高阶 API 名，避免后续 VFSim 适配时失去目标指令信息。
- BF16、pack/unpack、first-lane store、reduce、local memory barrier 是当前最需要 CAModel 校准的区域。
