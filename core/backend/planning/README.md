# Planning 模块

本目录把已经验证过的 MIR Task 展开为可执行的静态计划。它不估算时延，
也不模拟运行时资源竞争；这些工作由 evaluation 完成。

入口是 `DefaultExecutionPlanner.build_func`：先从 `SubTaskGraph` 取得
subtask 和 pipe 边，再用 mapping 为每个 subtask 指定 core/lane，最后由
policy 产出合法的静态顺序，结果写入 `ExecutionPlan`。

主要职责如下：

- `subtask_graph.py`：把 Task、channel push/pop 展开为 subtask 图。
- `mappings/`：只解决“放在哪个 core/lane”，不决定执行顺序；其 `registry.py` 负责 mapping 的注册和构造。
- `policies/`：只从当前 ready 集合选择下一个 subtask；其 `registry.py` 负责 policy 的注册和构造。
- `execution_plan.py`：保存 placement、ordering 及其元数据。
- `default_planner.py`：串起上述薄组件并验证计划完整性。

边界约束：跨 Task 的先后关系只能来自 pipe；RAW/WAR/WAW 的事件级依赖、
resource ready time、cache 容量等待和真实时延调度都属于 evaluation。

当前 planner 仍生成完整静态 ordering。是否改为仅生成 placement、由 evaluator
动态选择 ready subtask，见 R-015 的后续设计，不在本模块内隐式改变语义。

新增策略时，在所属目录的实现类上使用对应的 `@register_mapping` 或
`@register_policy`。构造时直接调用同目录导出的 `build_mapping` 或
`build_policy`，不经过额外的通用分派函数。
