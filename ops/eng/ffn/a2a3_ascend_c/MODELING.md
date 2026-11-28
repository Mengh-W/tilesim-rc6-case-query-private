# FfnAscendC

A2 非量化 FFN 性能模型：`Gelu(X @ W1) @ W2`。后端固定为 `ASCEND_C_API`，`fallback_suite=None`；名称 `ffn_ascend_c`，入口 `EngFfnAscendC`。实现了所列分支的 API 与流水结构，整算子精度尚未收敛。

## 输入与用法

```python
from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam
from ops.eng.ffn.a2a3_ascend_c import EngFfnAscendC

op = EngFfnAscendC(OperatorInput(
    target=BuiltinHardwareTarget(ArchName.N910B1),
    input_dict=dict(m=129, hidden=1024, intermediate=4096,
                    dtype="fp16", activation="gelu", inner_precise=1),
    param=OperatorExtraParam(),
))
result = op.run()
print(result.latency, result.data_transfer, op.tiling_summary)
```

也支持正式输入 X[M,H]、W1[H,I]、W2[I,H]，输出 Y[M,H]，全部 FP16。当前要求 M>0、H/I 为不小于 256 的 256 倍数，无 bias，expert_num=1，Gelu，inner_precise=1。不支持的 dtype/激活/量化/专家分支明确报错。

模型识别源码 MM2 无等待分支的末核 N 尾块回移。如果需要跨核重叠写相同输出，当前明确报错：调度器尚无“允许相同值重复写”的契约。普通不重叠 M/N 尾块和 Elewise1/Elewise2 均已实现。

## 源码依据

- `cann/ops-transformer` commit `f2e2e4cfc9a4e598b4651b2d136cf31854ca8725`。
- `ffn/ffn/op_kernel/ffn.cpp:120`：tiling key 0，FP16、`MIX_AIC_1_1`。
- `ffn/ffn/op_kernel/ffn_base.h:144`：CheckSyncBeforeMM1；MM1Compute、Elewise1/2、MM2Compute；ProcessNormal 的 SyncAll。
- `ffn/ffn/op_kernel/ffn_kernel.h:303`：KernelTiling 的 M/N 贪心拆核与 tie break；353 起判断两次 Matmul 的核数关系。
- `ffn/ffn/op_host/ffn_tiling.cpp`：FP16 performance baseMNK、FFNCalMMStep、FFNCalUbSize。
- 本机 CANN `asc/impl/adv_api/detail/activation/gelu/gelu_impl.h`：GeluFormulas/GeluCalcSimplifiedAvoid，显式 scratch 决定分块。
- 本机 CANN `asc/impl/adv_api/detail/matmul/stage/split/load_to_l0{a,b}/*loadInstr.h`：dav-c220 FP16 ND 分支为 LoadData3D V2，A/B 独立 FMATRIX 寄存器。

安装路径 `/usr/local/Ascend/cann-9.2.0-beta.1` 的 package metadata 为 **9.1.0**。原生验证调用安装包 aclnnFFN；未提取安装二进制的完整 tiling payload，不能声称其与源码 checkout 每项 tiling 完全一致。

## 任务、流水与搬运

| Task | 核映射 | 显式 API / 工作 |
|---|---|---|
| matmul1 | AIC，KernelTiling 的 P1 个核 | DataCopy ND2NZ GM→L1；LoadData3D V2 L1→L0A/B；GEMM 展开 MMAD；Fixpipe FP32→FP16 写 workspace |
| activation | 同 CV group 的 AIV lane 0 | 等待本核 MM1 全部输出；DataCopyPad GM→UB；Gelu；DataCopyPad UB→GM |
| matmul2 | AIC，重新 KernelTiling 的 P2 个核 | 等待全部 activation producer；第二次 Matmul；Fixpipe 写 Y |

910B1 launch 为 24 AIC + 24 AIV（1:1），有些核无有效任务。`T.QueuePipe` 表示 MM1 本核 ready，`T.BroadcastPipe(producers=P1,fanout=P2)` 表示源码全局就绪。token 本身不增加 payload 搬运；未校准 SyncAll 额外耗时。

L1 按 stepKa/stepKb 分段，L1/L0 用两个槽建立覆盖写与读取的依赖。baseN=256，baseK 根据 L0B 推导；M≤16/64 时 baseM=16/64，其他情况按 L0A/L0C 推导。Elewise1 使用 UB baseM/baseN，整行可容纳时 Elewise2 使用连续块。M 尾块只搬实际行，L1→L0 按 16 对齐物理范围计数。

无重复写分支中：Fixpipe 输出总字节 `2*M*(I+H)`；activation 的 GM→UB 与 UB→GM 各 `2*M*I`。GM→L1 的重读次数由模型 Matmul 分块决定，不等同于 HBM 流量。

## 后端覆盖与边界

| 依赖 | 实现/验证状态 |
|---|---|
| Gelu | 新增源码展开；每公式 13 次 Vector 调用及 barrier；scratch chunk/tail；FP16/FP32、可选 FP16 high_precision Cast |
| Gelu high_performance=True | 尚缺 Reciprocal API，明确报错；本算子使用源码默认 False，与 FFN inner_precise=1 是不同参数 |
| Abs(mask) | 补齐 mask overload，避免破坏 Gelu 的 count mask |
| DataCopy / DataCopyPad / Fixpipe | Ascend API 叶子，保留几何与字节；GM/cache/Fixpipe 启动仍为现有带宽模型的边界 |
| LoadData3D V2 / SetFmatrix | 按源码分支建模；A/B 寄存器写为结构控制；Load3D 尚无独立 completion/issue 校准 |
| MMAD | 复用 Ascend API CCE 模型；未用普通 Matmul costmodel 回退 |

模型没有算子级倍率或固定耗时补偿。Matmul 内部完整缓存复用策略、编译后标量控制、启动与 SyncAll 开销，以及真实 UB/L1 buffer 生命周期仍需进一步验证。双缓冲和逻辑 region 不构成完整物理容量证明。

## L0–L6 验证记录

| 层级 | 结果 |
|---|---|
| L0 源码分支 | 已梳理上述限定分支；未覆盖其余 FFN 分支 |
| L1 DSL/MIR | 输入契约、显式目标切片、动态参数、分支可 lowering |
| L2 TileOp/CCE | Gelu 指令顺序、scratch/tail/mask、Load3D A/B FMATRIX 有 UT；无 fallback |
| L3 Task/DAG | 跨核 activation→MM2 全局等待、lane 0 和双缓冲依赖已检查 |
| L4 工作量 | UT 检查两次 Fixpipe、activation 字节及尾块；trace 可审计 |
| L5 微基准 | Vector 复用 910B1 校准；新增标量测量用于配套 LayerNorm；Load3D/缓存/Fixpipe 未新增拟合 |
| L6 整算子 | NPU 2 上一组 FFN 数值验证通过；11 组联合模型场景中的 6 组 FFN 仿真完成；尚未达到精度验收 |

本次 FFN M/H/I=129/1024/4096：预测 **61.8812 μs**，原生 5 次预热后 40 次 task duration 中位数 **49.8710 μs**，偏差 **+24.08%**。流水对比、原始 profile 和复现脚本统一放在仓库外：
`ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/output/ffn_layernorm_models/REPORT.md`。
