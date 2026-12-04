# HiVM AIC 矩阵计算工作量分析

HiVM 的 load_balance 现在默认使用轻量工作量统计，不需要识别 Attention，也不运行分析用的全核事件仿真。原始 predict_operator 的性能预测仍执行原路径；轻量化的是随后附加的负载均衡分析。

## 统计含义

按照实际 launch 的逻辑 block 展开、绑定 AIC/AIV，解释循环、分支、控制张量快照和协作同步，只累计实际执行的 `ts.gemm`、`ts.mmad`：

- 每核矩阵乘指令次数；
- 每核 `sum(2*M*N*K)`，单位为标量乘加操作数量；
- 每种形状、dtype、转置组合的次数；
- 所有配置 AIC 核上的最大／平均工作量比，实际未分配计算的核为零。

矩阵维度使用 MIR 中实际执行的操作数范围，支持 transpose_a/b，不依据有效 mask 元素猜测跳过了哪些计算。GEMM 和 MMAD 均统计，因而 Attention 中 QK 与 PV 都包含在内。

这里的工作量不是微秒，不包含 AIV 算术、搬运耗时、等待、缓存命中和资源竞争。不同 dtype 的吞吐不同，2MNK 不能视为跨 dtype 的精确时间权重。每种计算特征保存在详情中以供检视。

## 实现

`core/performance_analysis/load_balance/hivm_workload.py`：

- `_work_slice` 保留矩阵操作及标量/控制/同步语义，跳过张量数值计算和数据搬运。
- 复用标量依赖裁剪，保留矩阵形状、循环条件、元数据快照和共享状态需要的标量表达式。
- 复用 HiVM 协作控制解释器的无事件执行模式，正确处理生产者/消费者控制数据和信号；不构建 Event，不调用 VF 或矩阵延迟模型。
- `_matrix_feature` 解析实际执行的矩阵形状并检查一致性；未支持的 Cube 操作或无法解析的维度明确返回 not_applicable，不按零计算。
- `analyze_hivm_workload` 聚合各核负载；每个共享任务模板只裁剪一次，计算特征缓存仅用于本请求。

默认仅统计核程序负载，不自动推断内部任务边界。显式设置 `workload_task_index` 后，可以将指定 AIC For 循环的每次迭代视为逻辑任务，实验性生成工作量分配建议。无事件控制解释不证明张量读写独立性；此版本不修改算子，也不验证数值正确性。

普通 DSL MatMul 仍使用已有独立任务安全证明、负载缓存、低成本搜索和完整候选验证。

## 预算和限制

`options.load_balance` 增加：

```json
{
  "max_workload_steps": 5000000,
  "max_workload_seconds": 60.0
}
```

它们只约束 HiVM 轻量解释。已有 max_simulation_steps/seconds 继续用于原事件仿真寻优路径，max_tasks 继续约束 grid 展开。

需要能够解析 launch 大小（logical_block_num）及输入控制数据；缺失时不猜测为硬件最大核数。协作程序目前要求每个物理核组对应一组完整 AIC/AIV 伙伴。无 AIC、无实际矩阵操作、未支持控制流或未知矩阵尺寸，均返回不适用原因。

预算耗尽返回 budget_exceeded，不发布部分执行形成的“全核负载比”。该预算是协作式检查，不是强制进程终止计时器。

## 输出

通用摘要仍只有五个字段：

```json
{
  "type": "load_balance",
  "status": "estimated_only",
  "has_better_strategy": null,
  "optimization_description": "AIC matrix-work max_to_mean_load: ...; ... not a latency prediction ...",
  "details_file": "..."
}
```

详情包含 analysis_method=hivm_aic_matrix_workload、work_unit、current_cores、matrix_features、matrix_instruction_count、workload_cache、semantic_steps 和 analysis_seconds。

`workload_imbalanced` 表示比值超过 `1 + min_improvement_ratio`；沿用该阈值只是估计工作量的显示判断，不表示候选方案已实现对应比例的提速。

安全状态为 not_checked，has_better_strategy 为 null，没有 candidate_bindings 或 candidate_latency_us。不能把这些缺失解释为“已证明没有更优策略”。

## 实验性逻辑任务搜索

可通过 `options.load_balance` 指定：

```json
{
  "workload_task_index": "arg17__region62",
  "max_workload_tasks": 4096,
  "max_workload_neighbors": 100000,
  "max_surrogate_rounds": 16
}
```

循环名称必须匹配当前 MIR 的 AIC 任务模板，且包含要统计的所有矩阵计算。每次完整迭代记录逻辑索引、原核编号、矩阵工作量；零工作任务也保留。此边界是调用方显式选择，不是系统证明的可迁移边界。

`workload_search.py` 复用 LPT 初始分配，以原分配和 LPT 为起点做 move/swap；评分最小化最大每核矩阵工作量，平局时使用负载平方和。候选始终不差于两个初始方案。邻居评分无事件仿真，不调用安全检查，不产生可执行的 PlacementPlan。

详情的 `workload_search.candidate_task_assignment` 是逻辑任务到全局 AIC 核的映射。`estimated_has_better_strategy` 只表示工作量改进；通用摘要仍为 `estimated_only`，`has_better_strategy=null`。需要实际修改算子并验证正确性和耗时后，才能声称性能优化。

仓库内可运行示例及资产见 [HiVM FlexAttention](../../examples/api/bottleneck_analysis/hivm_flex_attention/README.md)。不指定任务边界的调用保持原有每核统计行为。

## Composite logical task identity

`workload_task_index` selects the counted loop whose complete iteration is one
work unit. Optional `workload_task_identity` separates that boundary from the
coordinates used to identify the work unit:

```json
{
  "workload_task_index": "tile",
  "workload_task_identity": ["hivm_block_idx", "group", "tile"]
}
```

The identity is a nonempty list of unique MIR index names and must include the
boundary index. Names must refer to launch indices or counted-loop indices in
scope at the boundary, including the boundary itself. Arbitrary scalar
expressions, inner-loop indices and missing values are rejected. All coordinate
values must be concrete integers. This restricted contract avoids reading stale
loop values or losing dependencies during scalar pruning.

Each logical task includes `logical_coordinates`. Its ID encodes the task
template and the ordered name/value pairs; the selected physical destination
remains in `candidate_task_assignment`. A launch block coordinate describes the
original logical partition and does not change when its target core changes.
The report records `logical_task_identity` alongside `logical_task_index`.

If omitted, the historical template-plus-single-index IDs and ordering are
preserved. Duplicate IDs are still rejected; do not remove that check or merge
colliding work. Grouped matmul may require group and tile coordinates, batched
attention batch and query coordinates, and cooperative split kernels their
logical partition coordinate. These coordinates identify work; they do not
prove that partitions can move independently or that AIC/AIV partners and
shared state can be relocated safely. Search results remain `estimated_only`.
