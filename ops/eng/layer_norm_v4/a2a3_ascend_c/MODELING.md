# LayerNormV4AscendC

A2 `LayerNormV4SingleRead` 的 BF16/BF16 模型。名称 `layer_norm_v4_ascend_c`，入口 `EngLayerNormV4AscendC`；固定 `ASCEND_C_API`，`fallback_suite=None`。保留 ReduceSum→GetAccVal→标量 rstd→Vector 依赖链，不能将整个归一化当成单条 Vector 指令。

## 输入与用法

```python
from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam
from ops.eng.layer_norm_v4.a2a3_ascend_c import EngLayerNormV4AscendC

op = EngLayerNormV4AscendC(OperatorInput(
    target=BuiltinHardwareTarget(ArchName.N910B1),
    input_dict=dict(rows=49, cols=1024, dtype="bf16", epsilon=1e-5),
    param=OperatorExtraParam(),
))
result = op.run()
print(result.latency, result.data_transfer, op.tiling_summary)
```

正式输入 X[R,N]、gamma[N]、beta[N]，全部 BF16；输出 Y BF16，mean/rstd FP32，可用 [R] 或 [R,1]。R>0，**N=1024 或 4096**，epsilon 有限且为正。N=2048 不属于当前源码 single-read 的选择范围，明确拒绝。A3/其他型号尚未校准新的标量指令，缺少对应 timing 时直接报错。

## 源码依据与 tiling

`cann/ops-nn` commit `08d70f03a85a4f64d4bc624027b227b517989029`：

- `norm/layer_norm_v4/op_host/layer_norm_v4_single_read_tiling.cpp:27` IsCapable、GetTilingKey、75 起 DoOpTiling。
- `norm/layer_norm_v4/op_kernel/layer_norm_v4_single_read.h:37` Init；115/122 完整/尾块调用；127 起 ProcessBasicBlock；208 行标量 `1/sqrt(var+eps)`。
- API 叶子依据本机 CANN dav-c220 源码；安装路径名 `cann-9.2.0-beta.1`，package metadata 实际 **9.1.0**。

`rowMax=(UB-8*32)//4//2`；R≤AIV 核数时 nRow=1，否则 `min(32,rowMax//N)`；blockNum=min(R,48)。按源码 blockCount/loopCount/tailLoop/tailNRow 分配。910B1 R49,N1024 得 nRow=23，核 0/1 各 23 行，最后一核 3 行；没有工作量的核不生成算术事件。

## Task 与 API

只有 `single_read(core,tile)` AIV task：按核绑定到 CV group/lane，完整块与尾块保持源码顺序。X 每个有效元素读一次；gamma/beta 每次 ProcessBasicBlock 读一次。

| 阶段 | Ascend C API 与流水 |
|---|---|
| 输入及均值 | DataCopyPad MTE2；Cast/Muls VEC；逐行 ReduceSum、GetAccVal、SetValue、标量取负、Adds |
| 方差与 rstd | Mul/Muls VEC；逐行 ReduceSum、GetAccVal；原生 FP32 add/sqrt/div；SetValue；Muls |
| affine | 在前两行 rstd 阶段穿插 gamma/beta DataCopyPad 和 Cast；逐行 Mul/Add |
| 输出 | Cast BF16，DataCopyPad MTE3；mean/rstd 各单独写回 |

尾块的批量 Cast/Mul/Muls 仍执行 **tileLength=nRow*N**，逐行循环和 GM 搬运只执行有效行。单行块 beta 的 Copy/Cast 位于乘 gamma 之后。`pipe_barrier_after` 将源码显式 PIPE_V 合并到前一个 API 的 CCE epoch，保留未完成指令的 completion，复用当前 barrier 参数。

每行共 2 ReduceSum、2 GetAccVal、2 SetValue、4 标量算术（neg/add/sqrt/reciprocal）。标量寄存器作为 MIR operand 保留依赖，不产生伪 UB→UB 搬运。跨流水 gamma/beta 的源码先后关系由显式 dependency operand 保留，该 operand 不算作第二个 DMA payload。

若有效 ProcessBasicBlock 次数为 Q，逻辑 GM→UB 字节为 `2*R*N+4*Q*N`，UB→GM 为 `2*R*N+8*R`。这是源码 API 工作量，不是硬件 HBM counter 结果。

## 标量 timing 与已知边界

新增 FP32 SCALAR_FADD=4、SCALAR_FSQRT=19、SCALAR_FDIV=13 cycles，来自本机 NPU 2 依赖链微基准，写入 910B1 的 CCE scalar CSV。其他型号不借用 Vector Sqrt/Div 参数。

微基准每循环展开 32 次，外循环 16/64/256，各 128 次采样，剔除前 8 次。GetSystemCycle 50 MHz 转 AIV 1850 MHz；sqrt/div 取嵌套依赖链差分。FADD 仍含少量摊销循环开销；取整为 4/19/13，未用整算子误差拟合。LLVM IR 已核对原生 fadd/sqrt/fdiv。原有两个 Vector 校准 CSV 未修改。

剩余边界：编译器生成的循环/地址/同步标量指令、kernel 启动、跨 API 的 scalar store retirement 尚未完整建模。UB 使用逻辑 SSA buffer 表达读写依赖，尚未精确还原源码 ReinterpretCast 的全部存储复用，不能用于严格 UB 峰值容量证明。GM MTE2/MTE3 使用现有带宽叶子，没有新增缓存命中或启动拟合。

## L0–L6 验证记录

| 层级 | 结果 |
|---|---|
| L0 源码分支 | single-read BF16/BF16 限定分支；其余路径显式拒绝 |
| L1 DSL/MIR | 动态标量 register、显式 dst、尾块 padding 工作可 lowering |
| L2 TileOp/CCE | GetAccVal/SetValue/原生标量 timing 与源码 barrier 有 UT；无 fallback |
| L3 Task/DAG | 行间归约依赖、gamma/beta 穿插、末核尾块已检查 |
| L4 工作量 | R32/R49、N1024/4096 的 API 次数、标量数和字节有 UT |
| L5 微基准 | 910B1 scalar add/sqrt/div 实测完成；Vector 复用现有校准 |
| L6 整算子 | 5 组形状仿真完成；NPU 2 上 R49,N1024 数值验证通过；整算子精度未收敛 |

R49,N1024：预测 **8.9227 μs**，原生 5 次预热后 40 次 task duration 中位数 **15.4205 μs**，偏差 **−42.14%**。Profiler 确认 OP Type=LayerNormV4、BF16 输入和 48 AIV；未导出安装二进制 tiling payload，不能将其等同于逐项验证本地 host tiling。

原始记录、流水对比、编译命令、binary hash、标量差分和复现脚本放在：
`ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/`，整算子报告为 `output/ffn_layernorm_models/REPORT.md`，标量报告为 `output/scalar_fp32_math/summary.json`。单组数据仅用于揭示差距，没有算子级补偿系数。
