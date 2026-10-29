# Evaluation 模块

本目录按 `ExecutionPlan` 对 TS-MIR 做事件级时延评估，输出 `OperatorResult`。
它消费 planner 给出的静态顺序，不重新决定全局 subtask 调度策略。

主入口是 `engine.evaluate`，其内部创建 `EventEvaluator`。主 evaluator 只保留
执行计划驱动、跨 subtask 依赖和单 event 的时序调度；其余领域逻辑按文件拆开：

- `event_builder.py`：MIR 遍历、region/workspace alias 绑定和 Event 构造。
- `channel_runtime.py`：pipe token、capacity、fanout 的运行时约束。
- `cache_effects.py` 与 `cache_tracker.py`：cache 占用 effect 和容量生命周期。
- `subtask_profiles.py`：fast-mode 的 profile/signature/topology 复用。
- `event_recording.py`：trace 与增量统计。
- `result_builder.py`：把统计组装为稳定的 `OperatorResult`。
- `duration_provider.py`：将 Event 交给 TileOp/VF costmodel 估时。

运行时状态仍只保留在 `EventEvaluator`，拆出的模块函数通过同一个 evaluator
访问该状态。这是有意保持的轻量边界：避免为了分文件而建立多层状态对象和
转发接口。`_timings`、`_resource_ready`、RAW/WAR/WAW 账本、同步状态和
cache 等待共同构成不可分的调度核。

pipe push/pop 只表达同步 token；数据搬运必须通过显式 `T.copy` 产生 Event。
完整 diagnostics 与 runtime profile 仅在 `OutputOptions.export_diagnostics=True`
时导出，结果层保留最小摘要。
