# Add + RMSNorm + Bias 实测与预测对比

两版 kernel 都先计算输入与残差之和，再逐行做 RMSNorm、乘权重并加偏置。[原版](kernels/add_rmsnorm_bias_kernel.py)用 `1 / tl.sqrt(variance + eps)` 计算归一化系数，[rsqrt 版](kernels/add_rmsnorm_bias_kernel_rsqrt.py)将这一步替换为 `tl.rsqrt(variance + eps)`。两版都使用 BF16 输入 `[4, 256]` 和 grid `[4, 1, 1]`，每个 program 处理一行。

| 版本 | TileSim 预测 / μs | 设备实测中位数 / μs | 绝对相对误差 |
|---|---:|---:|---:|
| sqrt + div | 0.9007 | 1.304 | 30.92% |
| rsqrt | 0.8828 | 1.262 | 30.05% |

rsqrt 版的预测耗时减少 **0.0180 μs（2.00%）**，实测中位数减少 **0.042 μs（3.22%）**。两者方向一致，两版的 5 次实测样本有重叠。实测来自 `950PR_9579` 的 1 号卡，使用 Level0/AiCoreNone，预热 2 次后采 1 轮、共 5 次，取设备 kernel 任务耗时的中位数。

打开[流水线对比图](timeline.html)可离线查看两版预测 trace 中的指令和耗时差异。

下表的两份 `prediction.json` 是用于本次对比的离线汇总快照，记录输入形状、grid、预测耗时和标定匹配次数。运行 `scripts/predict_triton.py --output` 可保存完整预测结果，其中包含分流水耗时、搬运字节数和逐事件 trace，字段与快照不同。

| 版本 | 编译结果 | 预测快照 | 实测样本 |
|---|---|---|---|
| sqrt + div | [TTIR](results/add_rmsnorm_bias_kernel/kernel.ttir) | [预测](results/add_rmsnorm_bias_kernel/prediction.json) | [5 次实测](results/measurements/add_rmsnorm_bias_kernel.json) |
| rsqrt | [TTIR](results/add_rmsnorm_bias_kernel_rsqrt/kernel.ttir) | [预测](results/add_rmsnorm_bias_kernel_rsqrt/prediction.json) | [5 次实测](results/measurements/add_rmsnorm_bias_kernel_rsqrt.json) |
