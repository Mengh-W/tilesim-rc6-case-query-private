# HiVM FlexAttention 轻量负载均衡示例

本目录包含真实缓存的 FlexAttention HiVM 和用于复现的 causal 控制张量。控制张量由原复现脚本重建，并非硬件采集的完整输入快照。配置为 B=4、H=8、S=2048、D=64、Q/K tile=64，20 个 AIC、40 个 AIV；共 1024 个 Q tile。IR 为缓存的 Triton FlexAttention 编译结果。

在安装好 TileSim 运行依赖的仓库根目录执行：

```bash
# 只解释全 grid 的控制流和矩阵工作量，再搜索分配方案
python -m examples.api.bottleneck_analysis.hivm_flex_attention.run_example --output-dir outputs/flex-search
# 通过正常预测 API，执行原性能预测，再附加同样的分析
python -m examples.api.bottleneck_analysis.hivm_flex_attention.run_example --predict --output-dir outputs/flex-predict
```

默认快速示例直接准备内部 MIR 分析上下文；生产调用使用 `--predict` 展示的 `predict_operator` 接口。`request.json` 包含动态标量输入及分析选项；`causal_tensor_data.json` 提供控制张量，runner 将两者一起交给 HiVM 前端。

## 任务边界与寻优

`workload_task_index=arg17__region62` 显式选择本 IR 的 AIC 外层 Q tile 循环。每次迭代作为一个完整逻辑任务，累计其中所有 QK/PV 的 `2*M*N*K`。该名称与当前解析后的 IR 对应，不能直接用于其他文件；没有指定边界时仍只进行原有每核工作量统计。

以原分配和 LPT 分配为两个起点，分别尝试单任务 move 和双任务 swap。优先降低最大每核工作量，最大值相同时降低各核负载平方和以继续搜索。最终结果始终保留原分配和 LPT 中较好的方案，因此不会在该工作量目标上退化。默认最多 16 轮、100000 次邻居评分，评分只进行整数加减，不调用事件仿真。达到预算会返回已找到的最好方案，不能据此宣称全局最优。

此版本按实验目的不增加任务独立性、数值确定性或共享内存安全检查，也不改写 IR。不保证跨核迁移后正确，更不表示已验证实际提速。迁移完整 Q tile 时还需要对应迁移 AIV 伙伴；输出映射仅供优化实现参考，不是可直接交给仿真器执行的 PlacementPlan。

## 输出

`summary.json` 保持通用五字段摘要；`status=estimated_only`、`has_better_strategy=null` 表示尚未验证耗时改进。摘要描述估计工作量下降，详情 JSON 的 `workload_search` 包含：

- `candidate_task_assignment`：逻辑任务 ID 到全局 `aic_core_id` 的推荐映射。
- `logical_tasks`：每个任务的逻辑循环索引、原核编号和矩阵工作量，零工作任务也保留。
- `candidate_core_workloads`：候选方案每核工作量。
- `current_max_matrix_scalar_ops`、`lpt_max_matrix_scalar_ops`、`candidate_max_matrix_scalar_ops`：三者目标值。
- `estimated_has_better_strategy`、`estimated_improvement_ratio`：仅针对工作量模型。
- `selected_source`、`search_history`、`neighbor_evaluations`：选择来源与搜索过程。
- `additive_optimality_proven`：仅当达到整数工作量下界时成立，不代表仿真耗时全局最优。

本输入初次实测分析约 15.4 秒：34816 次矩阵乘，原最大/平均工作量比 1.07537；最大工作量 981467136 → 914358272，减少约 6.84%。时间与机器有关，工作量下降不能解释为同等比例的性能收益。
