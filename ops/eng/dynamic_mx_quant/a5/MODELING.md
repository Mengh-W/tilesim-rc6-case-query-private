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

一个 AIV 上，第 `i` 次搬运使用 `i % 2` 号槽。最大块数为 1480 时，
每个 X 槽容纳 `1480 × 32 = 47,360` 个 BF16 元素，每个 Y 槽容纳
`47,360 / 2 = 23,680` 字节，scale 槽跨度为 `ceil(1480 / 128) × 128 = 1536` 字节。
例如单 AIV 处理 `[185, 512]` 时，三次 scale 写回分别从 UB 字节偏移
0、1536、0 读取 992、992、976 字节。尾块沿用槽跨度，仅缩短有效搬运长度。

回归检查 VF 生产结果后 DMA 才能读出、相邻槽可独立使用、重用同一槽需等待先前访问结束，
并覆盖单核、多核、尾块和三维输入。[双缓冲回归](../../../../tests/ut/ops/engineering_model/test_dynamic_mx_quant_double_buffer.py)
