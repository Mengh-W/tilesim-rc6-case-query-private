# 1. 输入格式
输入格式要求 双目输入/单目输入，当单目输入的时候，认为第二个入参和第一个入参相同维度，支持1~n维的张量输入。
当维度为1的时候，认为rows = 维度大小，cols = 1。
当维度大于1时候，认为rows = 前n-1个维度乘积，cols = 最后一个维度大小

# 2. 精度说明
# 2.1 shape覆盖
基于：
Deepseek-v3-no-quant
Deepseek-v3-w8a8c8
Deepseek-v3.2
Qwen3-VL-MoE-image
Qwen3-VL-MoE-video
Qwen3Nex
的模型采集的相关Add数据
总体累计精度 约为49% ，shape较小的时候误差较大

# 2.2 微架构覆盖
覆盖910B4_1平台

# 3. gap校准 (2026-08)
基于 Deepseek-v3-w8a8c8 decode 图 (gap.xlsx) 的 Add 行新增
add_gap_zhanlu_profiling_910B4_1.csv (12 shape: [32/64/96/128, 7168/1536] 的
广播/逐位相加)。该批小 shape 实测 profiling_time 含 4~14us 的图级排队开销
(ST CSV 中 duration 与 profiling_time 的差值可证), 算子级模型按源码可见结构
(启动开销 + 单块 DataCopyPad 下发下限 + 读写带宽竞争) 建模:
- 8/12 shape 相对系数进入 [0.8, 1.2], 其余 4 个在 0.60~0.79
  (对应图级排队异常偏大的采集行, 以 profiling_time_sum 占比大的行优先)
- 累计精度 ~90%
