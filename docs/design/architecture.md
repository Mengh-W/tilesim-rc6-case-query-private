# Lightweight DSL + IR Architecture

## 1. 目标

TileSim 的 DSL + IR 不是为了生成机器码，也不是为了做复杂图优化。它服务于算子性能建模，需要轻量表达：

- task / subtask 的 tile 粒度计算。
- tensor slice / region 的读写关系。
- AIC/AIV/MTE/FIXPIPE 等资源占用。
- pipeline、sync、layout、placement 等性能相关提示。
- 延迟展开，避免大算子生成海量静态 op。

## 2. 推荐架构

```text
Python DSL
  -> TS-MIR
  -> SubTaskGraph
  -> SchedulingPolicy + Incremental EventEvaluator / CostModel
  -> OperatorResult
```

`TS-MIR` 是唯一权威建模 IR，保留结构化 `Task/For/If`。`SubTaskGraph` 只展开 task grid 和 channel token 依赖，用来服务 ready queue 与调度寻优。`SchedulingPolicy` 从 ready subtasks 中选择下一步，Event 不再要求先全量生成，而是在 `EventEvaluator` 选择 subtask 时局部生成、局部求值。

## 3. 核心取舍

保留：

- Python embedded DSL。
- AST lowering 作为唯一权威编译路径。
- 结构化 `Task/For/If`。
- `QueuePipe/BroadcastPipe` 作为生产者/消费者依赖的显式建模对象。
- `TensorRegion + effects`。
- 轻量 attrs 表达 placement/pipeline/layout/sync。
- 增量 event/predecessor trackers。

暂缓：

- 强制用户手写 Schedule IR。
- 完整 CFG 和 block argument。
- 完整 Memory SSA。
- 复杂 layout algebra。
- 文本 IR parser。

## 4. NPU CV 核组原则

`1 AIC + 2 AIV` 的 CV 核组会影响 Event View 和 eval 资源模型，不应侵入 DSL 计算语义。

DSL 层用户继续写 `T.gemm_v0`、`T.tile.add`、`T.copy`、`T.Task`。TS-MIR 的 `TaskOp.attrs["core_type"]` 表达 `AIC/AIV/MIX`，不再引入单独 `Scope` 层。SubTaskGraph/Eval 负责把 subtask 绑定到 `cv_group` 和 `aiv_lane`。Event 使用层级 `ResourceId`，避免用 flat `core_idx` 同时表示 AIC 和 AIV。

广播同步使用 `BroadcastPipe(fanout=2, bind="same_cv_group")` 表达“一次 AIC push，两条 AIV lane pop”。一个 token 只有在 fanout 内所有 consumer 完成后才可释放容量。

## 5. 延迟展开原则

TS-MIR 必须保持结构化，不能预先把大 task grid 或 loop 全量展开成静态 op。展开分两层：

- `SubTaskGraph` 阶段：求值 task grid、subtask index、channel token 依赖。
- `EventEvaluator` 阶段：当 subtask 被 ready queue 选中时，才局部展开其 body 内 for/if/op 并调用 costmodel。

predecessor 构建优先增量化，由 resource tracker、tensor region registry、sync/channel tracker 维护最小必要状态。这让 optim 可以一边选择 subtask 顺序，一边获得局部评估反馈。

第一版内置三种策略：

- `LexicographicPolicy`: 默认稳定顺序。
