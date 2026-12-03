# A5 MicroAPI 到微指令映射参考

本文用于指导 A5 / Arch35 RegBase 源码的建模：如何判断一段 Ascend C 代码是高阶封装、MicroAPI，还是最终需要映射到 TileSim VF / 微指令的操作；以及如何把高阶 helper 展开到可建模的微指令序列。

先用算子源码和所用 CANN 版本的头文件确认分支与指令 form，再用目标 SoC 的 CAModel 指令数据核对次数和字节。算子显式 VF DSL 与 Ascend C API handler 各自选择表达，表中可直接写出的指令仍须对目标后端和 dtype 核实支持。例见 [A5 AddRMSNorm 的显式 VF](../../ops/eng/add_rms_norm/a5/normal.py) 与 [Reg::Sqrt handler](../../core/backend/tile_op_costmodel/ascend_c_api/reg_api/sqrt.py)。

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
5. 跑 CAModel 校准：使用与该 case 的 SoC 匹配的 `msprof op simulator`，比对 `trace.json` 和 `*_instr_exe.csv` 的指令名、数量、泳道、数据量。
6. 更新 TileSim：已确认且当前 VFSim 可执行的映射写成 VF 指令；已确认但当前 VFSim / TileSim 表达不了的操作写 `VPLACEHOLDER`。此时 `source_op` 必须写目标微指令 / 指令序列名，原始 CANN API 写入 `source_api`，并按需保留 `dist` / `target_sequence` / `reason`。

## 已确认的 helper 展开

本节依据本地源码：

- `ops-nn/norm/norm_common/op_kernel/reduce_common_regbase.h`
- `ops-nn/norm/add_rms_norm/op_kernel/arch35/add_rms_norm_regbase_common.h`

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
| `float` | `DataCopy<float, DIST_NORM>` | `T.vinst.vlds(dst, ub_region)` |
| `half` / `bfloat16_t` | `DataCopy<T, DIST_UNPACK_B16>` + `Cast<float, T>` | `T.vinst.vlds(tmp, ub_region, catalog_mode="UNPK_B16")`，再按 dtype 使用 `vcvt_f16_to_f32` 或 `vcvt_bf16_to_f32`。 |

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
| `float` | `DataCopy<float, DIST_NORM>` | `T.vinst.vsts(ub_region, src, mask)` |
| `half` / `bfloat16_t` | `Cast<T, float>` + `DataCopy<T, DIST_PACK_B32>` | 按 dtype 使用 `vcvt_f32_to_f16` 或 `vcvt_f32_to_bf16`，再用 `T.vinst.vsts(ub_region, tmp, mask, catalog_mode="PK_B32")`。 |

## MicroAPI 映射表

表中的 `T.vinst` 调用写在显式 VF 内。load/store 的 region 选实际访问的 UB 区间，predicate 取自对应的 mask。源 helper 中独立的转换和读写分别计数。

| MicroAPI 或源码动作 | 显式 VF 中的对应写法 | 核对内容 |
| --- | --- | --- |
| RegTensor、MaskReg | `T.alloc.reg`，谓词使用 `storage="PredicateRegister"` | 分清寄存器声明以及创建或更新谓词的实际指令 |
| CreateMask、UpdateMask | `T.vinst.pset_b32(p, pattern="PAT_ALL")`、`T.vinst.plt((p, count), count, form="b32")` | 例为 B32，核对实际元素宽度和计数更新 |
| 常规 UB 读、解包读、标量广播读 | `T.vinst.vlds(dst, ub_region)`；按 form 传 `catalog_mode="UNPK_B16"` 或 `"BRC_B32"` | lane 布局、读取长度和每轮 offset |
| 常规 UB 写、打包写、仅写首元素 | `T.vinst.vsts(ub_region, src, mask)`；按 form 传 `catalog_mode="PK_B32"` 或 `"ONEPT_B32"` | pack 前的精度转换、首元素区间和实际写出字节 |
| Add、Mul、Div | `T.vinst.vadd(dst, a, b, p)`、`vmul`、`vdiv` | mask、输入输出 dtype、寄存器依赖 |
| Adds、Muls、Duplicate | `T.vinst.vadds(dst, a, scalar=s, predicate=p)`、`vmuls`、`T.vinst.vdup(dst, scalar=s, predicate=p)` | 标量来源、谓词和指令数 |
| Sqrt | 默认分支可写 `T.vinst.vsqrt(dst, src, p)`。高精度分支按实际指令序列展开 | 单独的 API 路径中，`lower_reg_sqrt` 为 FP16/FP32 生成记录目标 VSQRT 的 placeholder。确认当前 case 使用哪条路径 |
| Cast | `vcvt_f16_to_f32`、`vcvt_bf16_to_f32` 或对应的反向转换 | FP16/BF16 分开，按源码保留 round mode 和 predicate |
| ReduceSum | 单步归约时可用 `T.vinst.vcadd(dst, src, p)` | 按元素宽度、有效长度与源码归约树确认是否需要多条指令 |
| `LocalMemBar<VEC_STORE, VEC_LOAD>` | 在 `with T.vf(...)` 内，依源码顺序在 `T.vinst.vsts(buf, reg)` 与 `T.vinst.vlds(reg, buf)` 之间写 `T.membar("VST_VLD")`。 | 检查交给 VFSim 的程序含有 `VSTS → VST_VLD 屏障 → VLDS`，屏障方向为先写后读。[显式屏障转换回归](../../tests/ut/core/backend/vf_costmodel/test_vf_membar.py#L18-L45) |
| Copy/merge、DataCopyGather/Scatter 等其他 form | 按目标 dtype、mask、地址模式检查已有指令和 handler | 如使用占位，记录缺失的 form、预期顺序和可验证证据 |

后端 Reg API 的 `lower_reg_local_mem_bar` 生成 `VPLACEHOLDER`，用 `barrier_mode` 记录方向。转换为 VFSim 程序时该占位会被过滤。将此 helper 写在显式 VF 中会在 DSL lowering 时抛出 `NotImplementedError`。[Reg API helper](../../core/backend/tile_op_costmodel/ascend_c_api/reg_api/local_mem_bar.py) · [VFSim 转换](../../core/backend/vf_costmodel/vf_program.py)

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
- `--soc-version` 取目标 case 的完整 SoC identifier，例如 `Ascend950PR_9599`。
- 检查本次 kernel 的指令文件中有有效行。核对时间和泳道时，保留同次采集的 trace，并注明缺失字段。
- 对比顺序：case 一致性 -> 核数 / lane -> 指令数量 -> 搬运数据量 -> 依赖关系 -> component time -> E2E time。
- 对未知 MicroAPI，不允许 silent fallback。要么实现明确 VF 指令，要么用 `VPLACEHOLDER` 保留源码语义和未支持原因。

## TileSim 建模约定

- `with T.vf(...)` 只写 RegBase VF 级操作，不混入 TileOp 级 `T.compute.*`。
- 源码 helper 不能在 DSL 中作为黑盒一笔带过，必须展开到 MicroAPI 序列。
- 已有 VFSim 支持的指令写成 `T.vinst.<mnemonic>`。
- 当前 VFSim 不支持但源码存在的操作写成 `T.vinst.vplaceholder(..., source_op="目标微指令名", source_api="原始API", reason="...")`；`source_op` 不再写高阶 API 名，避免后续 VFSim 适配时失去目标指令信息。
- BF16、pack/unpack、first-lane store、reduce、local memory barrier 是当前最需要 CAModel 校准的区域。
