# 历史有限采样：采集与产物分析

`finite_suite.py` 保留上一轮的采样矩阵、预算和原始产物解析，仅提供
`plan / build / run / analyze`。该轮使用的旧模型、拟合器和配置发布入口已删除。
当前标定使用 [原公式流程](INVERSE_README.md)。

此前协议仅等待每核自身预装载，后续审计发现其他核的预装载可能与目标搬运重叠。
该入口用于历史协议诊断；正式标定使用 `inverse_suite.py` 的全核硬件屏障。

```bash
python scripts/calibration/a5_camodel/finite_suite.py plan --output /absolute/new_run
python scripts/calibration/a5_camodel/finite_suite.py build --output /absolute/new_run
python scripts/calibration/a5_camodel/finite_suite.py run --output /absolute/new_run --budget-minutes 120
python scripts/calibration/a5_camodel/finite_suite.py analyze --output /absolute/new_run
```

基础矩阵仍为 54 个单次点、6 个重复点、1 个流水诊断点，共 61 次 kernel、16 个批次。
最多 20 次 profiler 启动，每次最多 360 秒，保留原预算和断点续跑行为；仅对缺失采集重试，
不再依据旧模型误差补测。共享路径按实际 AIC/AIV 数记录总带宽，保留逐核时间和指令字节校验。

此前生成的参数、图表、原始 trace 和源码快照保留在实验输出目录中：
[上一轮报告](/home/zsh/code/benchmark/a5_camodel_bandwidth_fit_20260910/REPORT.md)、
[原公式重拟合报告](/home/zsh/code/benchmark/a5_camodel_bandwidth_inverse_sync_20260910/REPORT.md)。
