# DynamicMxQuant A5 建模说明

当前实现覆盖 BF16 输入、尾轴 `axis=-1`、`blocksize=32`、
`round_mode="rint"`、`dst_type=FLOAT4_E2M1`、`scale_alg=0` 的分支。
其他属性由 `operator.py` 校验。分核和 UB 分块使用原生 tiling，
不根据报告中的 shape 调整耗时。

`dsl.py` 依次表达 `ComputeMaxExpOcpBf16`、`ComputeScaleOcp`、
`ComputeDataOptimizeBf16`。沿用 master 的原生向量指令、类型和 predicate，
由 VFSim 0.5 计算向量成本。FP4 输出按两个值一字节存储，E8M0 scale
每 32 个输入值占一字节；搬运量取实际有效行数。

GM 与 UB 之间的搬运使用现有 `T.compute.data_copy_pad`，其 blockCount、
blockLen 和 stride 同时描述字节量及物理访问。三个数据队列各使用两个
槽位。X 和 Y 按 tiling 的最大块数分配，scale 单槽容量再按 128 字节对齐。
容量公式见 [Arch35 内核的 InitBuffer](https://gitcode.com/cann/ops-nn/blob/896567f7501fac91387bcbfac6f87a66e1ad09da/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis.h#L185)。
max-exponent 与 reciprocal-scale 临时量使用
单槽。VF 内存区域与 DMA 共用这些地址，依赖系统据此约束槽位重用。

具体生命周期及测试条件见
[双缓冲说明](../../../../docs/development/dynamic_mx_quant_double_buffer.md)。
