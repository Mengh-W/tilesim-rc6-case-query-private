# DynamicMxQuant A5 建模说明

## 建模合同

本模型只覆盖用户给出的默认属性分支：输入 `BF16`，`axis=-1`，
`round_mode="rint"`，`dst_type=FLOAT4_E2M1`，`blocksize=32`，
`scale_alg=0`，`dst_type_max=0`，`max_low_bound=0`。用户只提供了 shape，
没有提供 dtype/attrs；BF16 是本轮明确采用的假设。其他公开分支会在 wrapper 中拒绝，
不会静默复用本模型。

模型使用 `CostModelSuite.ASCEND_C_API`。公开的三次 `DataCopyPad` 由 A5
Ascend C API costmodel 计时；RegBase 计算进入真实 `vfsimulator`。没有引入固定经验常数、
shape 特判补偿或依据实测值拟合的 scale。

源码基线：

- `ops-nn`，revision `896567f7501fac91387bcbfac6f87a66e1ad09da`。
- 公共默认属性：`op_graph/dynamic_mx_quant_proto.h:25-85`。
- host 路由：`op_host/arch35/dynamic_mx_quant_tiling_arch35.cpp:667-721`。
- 尾轴 tiling：`op_host/arch35/dynamic_mx_quant_tail_axis_tiling_arch35.cpp:76-224`。
- kernel 入口：`op_kernel/dynamic_mx_quant.cpp:88-98,148-149`。
- BF16/FP4 kernel：`op_kernel/arch35/dynamic_mx_quant_tail_axis.h:172-420,469-508,798-864,1229-1291,1388-1429,1534-1575`。

## Host 与 kernel 控制流

`IsTailAxisAndBlockSize32` 在通用 tiling 前优先检查；默认 `axis=-1`、
`blocksize=32` 因此进入 `DynamicMxQuantTailAxisTiling::DoTiling()`。leading axes
先折叠为 `rowNum`，末轴为 `colNum`。本轮 5 个 case 都得到：

- `sliceSize=512`；
- `rowTileNum=64`、`colTileNum=1`、`usedCoreNum=64`；
- BF16→FP4 的 `maxUbBlockNum=1480`；
- tiling key 10（`TPL_TAIL_AXIS_QUANT_OPTI + scaleAlg=0`）。

每个 AIV 依次执行 `CopyIn -> Compute -> CopyOut`。`ComputeOcp` 对 BF16 的
源函数顺序为：

1. `ComputeMaxExpOcpBf16`；
2. `ComputeScaleOcp`；
3. `ComputeDataOptimizeBf16<CAST_TRUNC, CAST_RINT>`。

FP4 在 GM 中每两个值占一个 byte，因此 DSL 将 `y` 的物理存储表示为
`float8[ROW, COL/2]`；E8M0 scale 表示为 `float8[ROW, COL/32]`。这是物理字节
代理，不表示数据类型语义相同。

## MicroAPI / VF 映射

| 源 API | TileSim 表达 | 分类 | 边界 |
| --- | --- | --- | --- |
| GM↔UB `DataCopyPad` | `T.compute.data_copy_pad` | expanded exact | blockCount、blockLen、stride、Compact 模式来自源码 |
| `Duplicate` | `VDUP` | VF executable | uint16 使用当前 fp16 timing form |
| `LoadAlign<...,DIST_DINTLV_B16>` | `VLDS` + second-result placeholder | VF structural | 一条源 load 产生两个寄存器，而 DSL 目前只有一个 dst |
| `LoadAlign<...,DIST_E2B_B16>` | `VLDS` + layout placeholder | VF structural | leaf 计时可执行，E2B 分布语义未在 VfSimulator 表达 |
| `And` / `Max` | `VAND` / `VMAX` | VF executable | BF16 bit pattern 使用 fp16 timing form |
| `ReduceMaxWithDataBlock` | `VCGMAX` | VF executable | 与普通 `VCMAX`/`VCADD` 区分 |
| `Compare<NE/LE>` / predicate | `VPLACEHOLDER` | VF structural | 当前加载 ISA 无 `VCMP_NE/VCMP_LE` |
| `Select` / `Sub` / `ShiftRights` / `Mul` | `VSEL` / `VSUB` / `VSHRS` / `VMUL` | VF executable | predicate 数据流不由 VfSimulator 校验 |
| `StoreUnAlign` / `StoreUnAlignPost` | `VSTS` leaf + state placeholder | VF structural | unalign register state 未表达 |
| `Interleave` | `VPLACEHOLDER(VINTERLEAVE)` | VF structural | 当前加载 ISA 不支持 |
| `Cast<FP4,bfloat16_t>` | `VPLACEHOLDER(VCVT_BF16_TO_FP4_E2M1_RINT)` | VF structural | FP4 cast 未支持 |
| `StoreAlign<...,DIST_PACK4_B32>` | `VSTS` leaf + layout placeholder | VF structural | store leaf 计时，FP4 pack layout 未表达 |

实际使用的 VfSimulator wheel 路径由验证脚本写入每条 JSON 记录。模型不允许
VF fallback；缺少 wheel 或 ISA 不匹配会直接失败。

## L0-L6 证据状态

| 层级 | 状态 | 证据 |
| --- | --- | --- |
| L0 输入/输出规格 | 已完成 | 默认 attrs、shape flatten、FP4/E8M0 物理存储代理 |
| L1 host 分支 | 已完成 | 尾轴 block32 优先路由、tiling key 10 |
| L2 tiling/核映射 | 已完成 | AutoTiling、64 AIV、UB block 公式与 5 case replay |
| L3 kernel 控制流 | 已完成 | CopyIn/三段 VF/CopyOut、loopNum2VF/loopNum1VF |
| L4 MicroAPI 映射 | 部分完成 | 可执行 leaf 与 placeholder 均显式保留；缺 CAModel 指令 trace |
| L5 TileSim 结构验证 | 由 UT/验证脚本执行 | 无 costmodel fallback；placeholder 单独报告 |
| L6 硬件精度 | 未校准 | 仅与用户实测 E2E 对比，不将误差反向拟合进模型 |

## 已知上界与解释限制

`DataCopyPad` MIR schema 的 `block_count` 必须是编译期整数。当前 DSL 用均衡后的
normal UB 行数为每个 UB 循环计时，短尾循环也按 normal 行数计，因此是可计算的上界：

- `[2048,1024]`：无短尾；
- `[2048,4096]`：32 行实际为 `11+11+10`，模型计 33 行，+3.125%；
- `[12288,4096]`：192 行实际为 `11*17+5`，模型计 198 行，+3.125%；
- `[2048,8,4096]`：256 行实际为 `11*23+3`，模型计 264 行，+3.125%；
- `[2048,8192]`：32 行实际为 `5*6+2`，模型计 35 行，+9.375%。

这只描述 normal/tail 表达造成的工作量上界，不是精度修正。另一方面，predicate、
interleave、FP4 cast/pack 等 placeholder 不计时，会形成相反方向的低估。因而最终
E2E 误差不能归因于单一因素，也不能视为已校准硬件模型。

## Current VF backend representation

Packed FP4/FP8/E8M0 buffers use INT8 byte storage in the DSL, preserving
the source byte counts. Public dtype validation remains in the operator.
Floating-point register instructions use the existing FP16/FP32 timing
proxies; unsupported packing and conversion semantics remain documented
placeholders. This is a structural timing model, not a numerical emulator.
