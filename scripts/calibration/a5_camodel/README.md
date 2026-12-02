# Ascend950PR_9599 CAModel 带宽标定

本目录用于复现 9599 的历史测量。采集使用 9599 拓扑。需要与归档曲线比较时，向
`inverse_suite.py fit` 传入 `--reference-config` 指定当时的性能 YAML。已有基线快照的运行可直接复用。
`apply --apply-target` 只更新指定的外部档案副本。

[INVERSE_README.md](INVERSE_README.md) 记录了使用原来的
`percore_inverse_power_saturation_v1`，采集经过全核同步的单次 COPY 完成耗时，
没有整轮时间或 profiler 启动次数预算。入口为 `inverse_suite.py`，提供
`plan / build / run / analyze / fit / apply`，支持断点续跑、独立验证、重复测量与原始产物校验。
默认只写入通过验收的通路；显式 `apply --select-best-vectors` 可按用户选择发布 GM↔UB
误差最低的原公式分域参数，保留未通过的重复稳定性记录及完整选型依据。

[FINITE_README.md](FINITE_README.md) 说明历史采集和原始产物分析；该轮旧模型的拟合与发布入口已删除。
旧的 `fit_*.py` 与 `run_remote_*.sh` 用于历史数据和远端实验；其输入口径不能与
当前的同步后单次 COPY 数据混用。各次实验的原始日志、测量清单、质量报告和复现命令
保存在所选输出目录中。
