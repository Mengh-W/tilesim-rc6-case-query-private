# Event View Specification

Event View 是 TS-MIR 面向 evaluation 的派生视图。默认 Planner 生成 subtask 顺序，EventEvaluator 按[执行计划](evaluation_api_design.md)重放，并在处理相应 subtask 时展开事件。

## 1. Event

字段：

- `id`
- `task_id`
- `subtask_id`
- `op_code`
- `resource`
- `reads`
- `writes`
- `duration_model_key`
- `predecessors`
- `attrs`

## 2. ResourceId

NPU 存在 `1 AIC + 2 AIV` 的 CV 核组。Event View 必须使用层级资源 id：

```text
ResourceId {
  unit: CoreUnit
  cv_group: int | None
  lane: int | None
  physical_core: int | None
}
```

约定：

- AIC event: `unit=CUBE/AIC_MTE*/AIC_FIXPIPE`, `cv_group=g`, `lane=None`。
- AIV event: `unit=VEC/AIV_MTE*/AIV_SCALAR`, `cv_group=g`, `lane=0/1`。
- 非 CV 绑定架构可以只填 `physical_core`。

## 3. Predecessor

predecessor 来源：

- `resource`: 同一 resource 上前一个 event。
- `raw`: read after write。
- `war`: write after read。
- `waw`: write after write。
- `sync`: barrier / set_flag / wait_flag。
- `pipeline`: pipeline stage constraint。
- `task_order`: task/subtask mapping 强制顺序。

每条 predecessor 应保留 `kind`，便于 debug trace 解释。

## 4. 延迟展开

当前路径使用 `SubTaskGraph + ExecutionPlan + EventEvaluator`：

- `SubTaskGraph` 展开 task grid 和 channel token 依赖，生成 planning 所需的最小图。
- Planning 层产出确定的 `ExecutionPlan`，包括 subtask placement 和完整 subtask order。
- `EventEvaluator` 按 `ExecutionPlan.ordering.subtask_order` replay。
- 被 replay 的 subtask 才展开 body 内 for/if/op，并生成 event。
- Eval 消费 event 后更新 trackers 和统计。
- 不要求保存完整 event DAG 或全局 scheduled event list。

必须保留的状态：

- `ResourceTracker`: 每个 resource 最近 event。
- `TensorRegionRegistry`: 每个 tensor region 的最近 writers/readers。
- `SyncTracker`: barrier 状态。
- `ChannelTracker`: fifo/broadcast token 状态。
- `TaskOrderTracker`: mapping/order 约束状态。

## 5. Eval 公式

每个 event 的最早开始时间：

```text
start = max(
  resource_ready(resource),
  max(pred.end for pred in predecessors)
)
end = start + costmodel(event)
```

## 6. EventEvaluator

`EventEvaluator` 通过 `DurationProvider` 估算 event duration。第一版已提供两类 provider：

- `DefaultDurationProvider`：用于单测和结构验证的固定/mock duration。
- `MirCostModelDurationProvider`：把 MIR event 转成 `TileOpEntity`，调用现有 `tile_op_dispatch` 的真实 tile op costmodel。

当前已接入第一批生产 duration：

- `ts.copy`
- `ts.add/sub/mul/div/exp`
- `ts.reduce_sum/reduce_max/reduce_min`
- `ts.broadcast`
- `ts.mmad`
- `ts.gemm`

接口按生产 eval 设计：

- 输入：`FuncOp` + 确定的 `ExecutionPlan`。
- 策略：eval 不接收策略对象，只 replay `ExecutionPlan`。
- 求值：只展开被选中 subtask 的 body，并通过 provider 调用 costmodel。
- 输出：`OperatorResult`，包含 latency、component latency、trace、subtask order。
- trace event 保留 predecessor 列表，`tuning_result["channel_actions"]` 保留 channel push/pop/release 记录。

执行计划由 `core/backend/planning/` 生成：

- `DefaultExecutionPlanner`：默认 planner，生成 placement 和合法 order。
- `by_index(lambda i, j: ...)`：用户按 task index 定义分核。
- 内置排序策略在 planning 层使用：

- `LexicographicPolicy`

## 7. Mock Backend

TS-MIR 保留 mock/default duration 作为测试工具。生产入口 `dsl_to_mir_eng_sim` 默认使用 `MirCostModelDurationProvider`，不再静默退回 mock。

mock backend 的职责：

- 验证 Event View 足以被调度。
- 验证 `ResourceId` 能表达 AIC/AIV lane 并行与串行。
- 验证 RAW/WAR/WAW/resource predecessor 影响 timing。
- 给后续真实 eval 提供接口样板。

mock backend 不负责：

- 真实 tile op latency。
- pipeline overlap 精细建模。
- memory capacity / bank conflict。
- optim task mapping 搜索。

真实 eval 接入时，可以复用 ResourceId、predecessor kind、SubTaskGraph 和 EventEvaluator 框架，但替换 duration model 与更精细的 pipeline/resource tracker。
