# Evaluation API Design

本文记录 TileSim 新 Evaluation API 的设计结论。目标是把旧版 `eval/optim/backend_config` 混杂的职责拆开，形成轻量、清楚、可扩展的后端评估接口。

## 1. 设计目标

TileSim 的评估链路需要支持：

- 工程可达模型：基于 SubTask/Event/TileOp CostModel 模拟实际执行。
- 理论极限模型：基于 LogicalGraph/Roofline 估算性能下界。
- 后续 Optim：通过不同分核、task 顺序、tiling 方案搜索最优执行计划。
- 多前端接入：DSL、tilelang/adaptor、外部 IR、算子库等。

因此，Evaluation API 必须满足：

1. `evaluate` 不直接接收 DSL，不负责前端 lowering。
2. `evaluate` 不解析用户原始输入，不理解算子属性语义。
3. `evaluate` 不执行优化搜索。
4. `evaluate` 只消费一个已经准备好的后端 program 和一个确定的 execution plan。
5. Optim/Planner 的产物必须是固定数据结构，而不是可变策略对象。

## 2. 总体边界

```mermaid
flowchart LR
    U["User API<br/>op.run / predict_operator / model"] --> F["Frontend / Adaptor<br/>DSL, external IR, operator class"]
    F --> P["EvaluatableProgram<br/>TS-MIR / LogicalGraph / future backend IR"]
    F --> I["EvalInputs<br/>SymbolEnv"]
    BC["BackendConfig<br/>HardwareTarget + costmodel + eval config"] --> RB["resolve_backend"]
    RB --> B["ResolvedBackend<br/>ResolvedHardware + costmodel + eval config"]
    P --> PL["Planner / Optim"]
    I --> PL
    B --> PL
    PL --> EPLAN["ExecutionPlan<br/>Placement bindings + SubTask order list"]
    P --> EV["evaluate(program, request)"]
    I --> EV
    B --> EV
    EPLAN --> EV
    O["EvalOptions"] --> EV
    EV --> R["OperatorResult<br/>latency / trace / summary"]
```

核心边界：

| 层级 | 职责 | 不应该做 |
| --- | --- | --- |
| User API | 提供易用入口 | 不暴露后端细节 |
| Frontend / Adaptor | 解释用户参数、算子属性、lowering | 不做后端 event 求时 |
| Planner / Optim | 生成分核绑定和 subtask 顺序 | 不调用 TileOp costmodel 解释事件 |
| Evaluation | 按确定 plan 执行并计时 | 不做搜索、不理解调度策略语义 |

### 2.1 名词和类职责速查表

| 名词 / 类 | 所属层 | 是什么 | 谁产生 | 谁消费 | 备注 |
| --- | --- | --- | --- | --- | --- |
| `EvaluatableProgram` | 后端 program | 已经 lowering 后、可被后端评估的程序对象 | Frontend / Adaptor | Planner / Evaluation | 不是 DSL；工程可达可对应 TS-MIR，理论极限可对应 LogicalGraph。 |
| `EvaluationRequest` | Evaluation API | 一次评估请求的总入口对象 | User API / Pipeline | `evaluate` | 包含 `inputs/backend/execution/options`。 |
| `EvalInputs` | 输入绑定 | 后端求值需要的符号环境 | Frontend / Adaptor | Planner / Evaluation | 只包含 `SymbolEnv`，不放算子属性语义。 |
| `SymbolEnv` | 输入绑定 | 符号化参数到具体值/表达式的映射 | Frontend / Adaptor | Planner / Evaluation / CostModel adapter | 可以保存 shape、layout、dtype 等符号，但 eval 不理解其业务含义。 |
| `BackendConfig` | 公开后端输入 | `HardwareTarget`、costmodel 和评估选项的未解析描述 | User API / Pipeline | `resolve_backend` | 不包含已加载 YAML，也不作为内部评估输入。 |
| `ResolvedBackend` | 内部后端状态 | 已解析硬件、costmodel 和评估选项的唯一组合 | `resolve_backend` / operator pipeline | Planner / Evaluation / CostModel adapter | 内部只读交接对象，不从 `tilesim` 顶层导出。 |
| `CostModelSelection` | 后端画像 | TileOp costmodel suite 和 fallback suite | User API / Pipeline | CostModel adapter | 只做 `suite -> fallback_suite -> error`。 |
| `ExecutionPlan` | Planner/Eval 交接 | 确定的执行计划 | Planner / Optim | Evaluation | 包含 placement bindings 和完整 subtask order。 |
| `PlacementPlan` | 执行计划 | `subtask_id -> CoreBinding` 的确定映射 | Planner / Optim | Evaluation | eval 不再接收 `core_id = func(i, j)`。 |
| `OrderingPlan` | 执行计划 | 完整 `subtask_order` list | Planner / Optim | Evaluation | eval 不接收 policy、priority key 或 enum mode。 |
| `CoreBinding` | 执行计划 | 某个 subtask 绑定到哪个 CV/lane/core | Planner / Optim | Evaluation | 表达 1 AIC + 2 AIV 等资源绑定关系。 |
| `SubTask` | 调度单元 | Task grid 展开后的一个可调度实例 | SubTaskGraph builder | Planner / Evaluation | body 内 op 可延迟展开。 |
| `SubTaskGraph` | 依赖图 | subtask 节点和 subtask 级依赖 | SubTaskGraph builder | Planner / Evaluation | 必须是 DAG。 |
| `SubTaskAccessSummary` | 依赖分析 | 每个 subtask 的 reads/writes/channel/sync 摘要 | Dependence analyzer | SubTaskGraph builder / Verifier | 用于构建 RAW/WAR/WAW/channel/sync 依赖。 |
| `Event` | 计时单元 | 一个可计时 TileOp 或同步依赖节点 | Evaluation | Evaluation / Trace / Result | 真正参与 start/end 计算。 |
| `ResourceId` | 资源标识 | event 使用的硬件资源 | Evaluation | Evaluation / Trace | 如 `CUBE:cv0`、`VEC:cv0:lane1`。 |
| `Predecessor` | event 依赖 | event 级前驱边 | Evaluation | Evaluation / Trace | 包括 resource、RAW、WAR、WAW、sync 等。 |
| `OperatorResult` | 结果 | latency、component time、trace、summary | Evaluation | User API / Debug / Optim | Optim 可读取结果比较 candidate。 |

## 3. evaluate 的定位

`evaluate` 是后端内部 API，不作为主要用户 API。

推荐内部接口：

```python
def evaluate(
    program: EvaluatableProgram,
    request: EvaluationRequest,
) -> OperatorResult:
    ...
```

其中：

- `program` 是已经转换好的后端可评估对象，不是 DSL。
- `request` 包含符号环境、后端画像、确定执行计划和输出选项。

`evaluate` 做：

- 绑定 symbolic 环境。
- 基于 program 构建或读取 SubTask/Event 结构。
- 按 `ExecutionPlan` 检查并执行 subtask。
- 调用 TileOp CostModel。
- 输出 `OperatorResult`、trace、summary。

`evaluate` 不做：

- 不解析 DSL。
- 不调用 adaptor。
- 不解析用户原始 dict。
- 不理解 `causal/top_k/axis/epsilon` 等算子属性语义。
- 不执行优化搜索。
- 不接收开放 policy 对象。

## 4. EvaluationRequest

```python
@dataclass(frozen=True)
class EvaluationRequest:
    inputs: EvalInputs
    backend: ResolvedBackend
    execution: ExecutionPlan
    options: EvalOptions = EvalOptions()
```

字段含义：

| 字段 | 含义 |
| --- | --- |
| `inputs` | 后端求值需要的符号环境。 |
| `backend` | 本次评估使用的硬件与 TileOp costmodel suite。 |
| `execution` | Planner/Optim 产出的确定执行计划。 |
| `options` | verify、trace、summary 等非语义选项。 |

## 5. EvalInputs

最终收敛为只包含 `SymbolEnv`：

```python
@dataclass(frozen=True)
class EvalInputs:
    symbols: SymbolEnv = SymbolEnv()
```

### 5.1 为什么不单独设计 BufferBindings

不引入 `BufferBindings` 的原因：

- TS-MIR/Event 中已有 `TensorRegion`，eval 应直接读取 region。
- 外部 adaptor 如果需要补 shape/dtype/layout/stride，应在 lowering 阶段写入 IR，而不是让 eval 再理解一套 buffer spec。
- 理论极限模型如果需要接口 tensor 信息，应由 LogicalGraph 或 theoretical program 自身携带。
- eval 不应该根据 buffer spec 推导算子语义，否则会再次形成前后端耦合。

### 5.2 SymbolEnv 的含义

`SymbolEnv` 表示“符号化参数与具体值/表达式的映射关系”，而不是简单的静态 shape 字典。

```python
@dataclass(frozen=True)
class SymbolEnv:
    values: dict[str, Any] = field(default_factory=dict)

    def resolve(self, value: Any) -> Any:
        ...

    def require_int(self, value: Any, *, context: str = "") -> int:
        ...
```

支持的值包括：

- `int / float / bool / str`
- tuple/list/dict
- 简单表达式字符串，例如 `T.ceildiv(S, block_m)`
- TileSim 内部枚举，例如 `DType`、`MemLoc`、`ArchName`、`TileOpCode`、`CoreType`、`CoreUnit`

示例：

```python
EvalInputs(
    symbols=SymbolEnv({
        "B": 1,
        "S": 128,
        "H": 1,
        "D": 512,
        "block_m": 64,
        "block_n": 64,
        "Q_shape": ("B", "S", "H", "D"),
        "Q_dtype": DType.FP16,
        "Q_layout": "BSHD",
    })
)
```

eval 不理解 `Q_shape/Q_dtype/Q_layout` 的业务含义。它只提供符号解析能力。真正使用这些符号的位置由后端 program 的 region/op attrs 决定。

### 5.3 分阶段求值规则

不同阶段对 symbolic 的要求不同：

| 阶段 | 必须可求值的内容 |
| --- | --- |
| SubTaskGraph 阶段 | task ranges、channel token、subtask id 所需 index |
| Planner/Optim 阶段 | placement/order 需要的 index、range、task name |
| SubTask Eval 阶段 | body 内 for/if、region offset/size、workspace slot |
| CostModel 阶段 | tile shape、dtype、mem path、data bytes |

如果一个表达式直到 CostModel 阶段仍无法解析，应抛出带上下文的错误。

## 6. BackendConfig 与 ResolvedBackend

公开输入与内部运行态分成两层，硬件信息只在边界解析一次：

```python
@dataclass
class BackendConfig:
    target: HardwareTarget
    costmodel: CostModelSelection
    eval_config: EvalConfig

@dataclass(frozen=True)
class ResolvedBackend:
    hardware: ResolvedHardware
    costmodel: CostModelSelection
    eval_config: EvalConfig
```

含义：

- `BackendConfig.target`：调用方明确传入 `BuiltinHardwareTarget` 或 `CustomHardwareTarget`。
- `resolve_backend(config)`：加载并校验配置文件、补齐核数和评估默认值，生成一次 `ResolvedBackend`。
- `ResolvedBackend.hardware`：唯一的已解析硬件状态，包含配置路径、`ArcConfig`、架构族和有效核数。
- Planner、Evaluation、DurationProvider 和 artifact export 均消费同一个 `ResolvedBackend`，不再各自加载配置或重新推导架构。

`ResolvedHardware` 和 `ResolvedBackend` 都是内部类型；公开 API 只接收 `HardwareTarget` 或 `BackendConfig`。

## 7. CostModelSelection

TileOp CostModel 选择按“套”配置，但查找是 tileop 粒度。

```python
@dataclass(frozen=True)
class CostModelSelection:
    suite: CostModelSuite = CostModelSuite.PLAIN
    fallback_suite: CostModelSuite = CostModelSuite.DEFAULT
    version: int | Literal["latest"] = "latest"
```

查找逻辑只有两层：

```text
1. 对当前 tileop，按 suite 查找：
   (tileop_name, arch, suite, version)

2. 找不到，则对同一个 tileop，按 fallback_suite 查找：
   (tileop_name, arch, fallback_suite, latest)

3. 还找不到，报错。
```

不引入：

- `strict`
- `DEFAULT_TILEOP`
- arch fallback
- per-op 手写 override

fallback 不能静默发生，必须记录到结果摘要：

```python
result.tuning_result["costmodel_fallbacks"] = [
    {
        "tileop": "exp",
        "requested_suite": "ascend_c_api",
        "used_suite": "plain",
        "arch": "N910B1",
        "version": "latest",
    }
]
```

备注：TileOp CostModel registry 的第一版已收敛到 `core/backend/tile_op_costmodel/tile_op_registry.py` 和 `core/backend/tile_op_costmodel/dispatcher.py`，eval 侧不再手写 suite fallback；详细边界见 `TILEOP_COSTMODEL_REGISTRY.md`。

## 8. ExecutionPlan

`ExecutionPlan` 是 Planner/Optim 和 Eval 的交接接口。

```python
@dataclass(frozen=True)
class ExecutionPlan:
    placement: PlacementPlan
    ordering: OrderingPlan
```

它必须是确定的数据，不是策略对象。

也就是说：

- Optim 可以用任意算法生成 plan。
- Planner 可以用函数、heuristic、search 生成 plan。
- Eval 只消费 plan，不理解算法。

## 9. PlacementPlan

`PlacementPlan` 表达每个 subtask 跑在哪个硬件资源上。

```python
@dataclass(frozen=True)
class PlacementPlan:
    bindings: dict[str, CoreBinding]
```

```python
@dataclass(frozen=True)
class CoreBinding:
    cv_group: int | None = None
    lane: int | None = None
    physical_core: int | None = None
```

含义：

```text
subtask_id -> CoreBinding
```

示例：

```python
PlacementPlan(
    bindings={
        "qk(0,)": CoreBinding(cv_group=0),
        "softmax(0,0)": CoreBinding(cv_group=0, lane=0),
        "softmax(0,1)": CoreBinding(cv_group=0, lane=1),
    }
)
```

注意：

- `core_id = func(i, j, ...)` 属于 Planner/Optim，不属于 Eval。
- Planner 可以接收用户自定义函数。
- Planner 展开 subtask 后生成 `bindings`。
- Eval 只消费 `bindings`。

这样可以避免 eval 直接理解分核函数。

## 10. OrderingPlan

`OrderingPlan` 直接使用完整 subtask 顺序 list。

```python
@dataclass(frozen=True)
class OrderingPlan:
    subtask_order: tuple[str, ...]
```

含义：

```text
subtask_order 是 Planner/Optim 产出的完整 SubTask 执行顺序。
eval 只按这个顺序检查并执行。
```

示例：

```python
OrderingPlan(
    subtask_order=(
        "qk(0,)",
        "qk(1,)",
        "softmax(0,)",
        "pv(0,)",
        "update(0,)",
        "qk(2,)",
    )
)
```

eval 的行为固定：

```text
for subtask_id in subtask_order:
    1. 找到 subtask。
    2. 检查 producer dependency 是否满足。
    3. 检查 channel token/capacity 是否满足。
    4. 满足则执行该 subtask。
    5. 不满足则报 InvalidExecutionPlan。
```

这样，任意复杂的 task 顺序都可以由 Planner/Optim 表达，而 eval 不需要新增 enum 或 policy 实现。

## 10.1 Evaluation 计算逻辑

本节描述工程可达 eval 的核心计算逻辑。原则是：

```text
eval 不搜索、不改 order、不理解策略。
eval 只验证 ExecutionPlan 是否合法，然后按确定 plan 进行事件级求时。
```

整体流程：

```text
1. 根据 program + SymbolEnv 构建 SubTaskGraph。
2. 基于 subtask access summary 建立 subtask 级依赖。
3. 检查 SubTaskGraph 必须是 DAG。
4. 校验 ExecutionPlan 覆盖所有 subtask，且 ordering 是 DAG 的合法拓扑序。
5. 按 subtask_order 逐个 issue subtask。
6. subtask 被 issue 后，延迟展开 body 内 for/if/op，生成 event。
7. 为 event 建立 resource / RAW / WAR / WAW / sync predecessor。
8. 调用 TileOp CostModel 得到 event duration。
9. 用 resource_ready 和 predecessor end time 计算 event start/end。
10. 汇总 OperatorResult。
```

伪代码：

```python
def evaluate(program: EvaluatableProgram, request: EvaluationRequest) -> OperatorResult:
    symbols = request.inputs.symbols
    backend = request.backend

    graph = build_subtask_graph(program, symbols)
    access_summary = summarize_subtask_accesses(graph, symbols)
    graph.dependencies = build_subtask_dependence_graph(graph, access_summary)
    verify_dag(graph.dependencies)

    validate_execution_plan(graph, request.execution)

    state = EvalState()
    for subtask_id in request.execution.ordering.subtask_order:
        subtask = graph.subtasks[subtask_id]
        binding = request.execution.placement.bindings[subtask_id]
        bound_subtask = bind_subtask_resource(subtask, binding)

        state.check_subtask_ready(bound_subtask, graph.dependencies)
        state.check_channel_runtime(bound_subtask)

        eval_subtask(bound_subtask, symbols, backend, state)
        state.commit_subtask(bound_subtask)

    return build_operator_result(state)
```

### 10.2 subtask_order 的语义

`subtask_order` 是 issue order，不是强制完成顺序。

例如：

```text
QK0, QK1, Softmax0
```

表示 eval 按这个顺序解释并发射 subtask。真正的 event start/end 仍由：

```text
resource_ready
predecessor end time
TileOp duration
```

决定。因此，两个没有依赖、使用不同资源的 subtask，即使在 list 中一前一后，也可以在时间线上重叠。

不采用“前一个 subtask 全部结束后才能执行下一个 subtask”的语义，否则会把流水过度串行化。

### 10.3 生产消费与反向依赖

SubTask 之间不能只依赖 channel producer/consumer。必须同时考虑 region hazard：

| 依赖类型 | 场景 | 依赖方向 | 含义 |
| --- | --- | --- | --- |
| RAW | 后一个 subtask 读前一个 subtask 写的 region | writer -> reader | 读必须等待写完成。 |
| WAR | 后一个 subtask 写前一个 subtask 读过的 region | reader -> writer | 写不能覆盖尚未完成的读。 |
| WAW | 两个 subtask 写同一 region | old writer -> new writer | 写写顺序必须稳定。 |
| Channel | consumer pop producer push 的 token | producer -> consumer | 显式生产消费同步。 |
| Sync | barrier/flag 等显式同步 | sync-defined | 按同步语义建边。 |

典型例子：

```text
C1 write X
V1 read  X
C2 write X
```

必须得到：

```text
C1 -> V1    RAW
V1 -> C2    WAR
C1 -> C2    WAW
```

因此合法顺序至少要满足：

```text
C1 before V1 before C2
```

这说明 eval 需要在 SubTaskGraph 阶段构建完整的 SubTask Dependence Graph：

```text
SubTask dependence =
  channel dependency
  + RAW
  + WAR
  + WAW
  + explicit sync
```

然后强制检查：

```text
SubTaskGraph must be DAG.
OrderingPlan.subtask_order must be a valid topological order of that DAG.
```

如果发现环，说明 task 划分、buffer 复用或同步设计存在矛盾，eval 直接报错，不尝试自动修正。

### 10.4 SubTaskAccessSummary

为了在 subtask 级别建立 RAW/WAR/WAW，需要先生成每个 subtask 的访问摘要：

```python
@dataclass(frozen=True)
class SubTaskAccessSummary:
    subtask_id: str
    reads: tuple[TensorRegion, ...]
    writes: tuple[TensorRegion, ...]
    channel_pushes: tuple[ChannelAccess, ...]
    channel_pops: tuple[ChannelAccess, ...]
    syncs: tuple[SyncAccess, ...]
```

摘要来源：

- 扫描 subtask body 中的 op effects。
- 对 task index 和可静态求值的 loop/token 做 `SymbolEnv` 绑定。
- 对不能在 SubTaskGraph 阶段展开的 body 内部 for/if，可以采用保守摘要。

保守摘要原则：

```text
宁可多加依赖，不允许漏掉必要依赖。
```

但如果摘要过于不确定、会导致无法判断 DAG 合法性，应报 verifier/eval 错误，而不是静默忽略。

### 10.5 Event 级 op 依赖

SubTask DAG 解决“哪个 subtask 必须先于哪个 subtask”。Event predecessor 解决“具体 event 的 start/end 怎么算”。

每个 event 的 predecessor 来源：

| 依赖类型 | 来源 | 作用 |
| --- | --- | --- |
| `RESOURCE` | 同一 `ResourceId` 上一个 event | 同一硬件 pipe 串行。 |
| `RAW` | 当前读 region overlap 历史写 region | 等待数据生产完成。 |
| `WAR` | 当前写 region overlap 历史读 region | 防止覆盖尚未完成的读。 |
| `WAW` | 当前写 region overlap 历史写 region | 保持写入顺序。 |
| `SYNC` | channel/barrier/flag 等同步语义 | 表达显式同步。 |

event 时间公式固定：

```python
event.start = max(
    resource_ready[event.resource],
    max(pred.end for pred in event.predecessors),
)
event.end = event.start + costmodel(event)
```

其中 `costmodel(event)` 通过 `ResolvedBackend.costmodel` 选择 TileOp CostModel。

### 10.6 计算 op 之间的关系

计算 op 之间不通过 program order 默认串行，而通过资源和 region hazard 建依赖。

示例：

| 场景 | 依赖 |
| --- | --- |
| `copy GM -> L1` 后 `mmad read L1` | `mmad` RAW 依赖 `copy` |
| `mmad write L0C` 后 `fixpipe read L0C` | `fixpipe` RAW 依赖 `mmad` |
| `vec read UB` 后 `vec write same UB` | 后写 WAR 依赖前读 |
| 两个 `vec` 写同一 UB region | 后写 WAW 依赖前写 |
| 两个独立 region、不同 resource 的 op | 不加依赖，可重叠 |

不建议默认添加全局 program-order 依赖。只有当前几类依赖无法表达但语义必须保序时，才使用显式 `TASK_ORDER` 或 `SYNC` 边。

### 10.7 同步 op 之间的关系

同步 op 可以是零耗时 event，也可以只生成 dependency edge。第一版建议按“依赖语义优先”实现：

| 同步类型 | 建议处理 |
| --- | --- |
| `channel_push` | producer 相关 event -> token live；只表达同步，不产生数据搬运 event。 |
| `channel_pop` | token live -> consumer 相关 event；fanout 满足后释放 token。 |
| `barrier_all` | barrier 前相关 event -> barrier -> barrier 后相关 event。 |
| `set_flag/wait_flag` | set flag event -> wait flag event -> wait 后相关 event。 |

channel runtime 维护：

```python
live_tokens[(channel, token, cv_group)] = RuntimeToken(
    produced_by={...},
    consumed_by={...},
)
```

规则：

```text
pop:
  token 必须存在；
  producer 数量必须满足 channel.producers；
  同一 consumer 不能重复 pop；
  consumed_by 达到 fanout 后释放 token。

push:
  不能超过 channel.producers；
  channel live token 数不能超过 capacity。
```

这样可以表达：

```text
AIC push 一次；
AIV0 pop 一次；
AIV1 pop 一次；
fanout=2 后 token 释放。
```

## 11. Planner / Optim

Planner/Optim 负责产出 `ExecutionPlan`。

```python
class ExecutionPlanner:
    def build(
        self,
        program: EvaluatableProgram,
        inputs: EvalInputs,
        backend: ResolvedBackend,
    ) -> ExecutionPlan:
        ...
```

默认 Planner 可以做：

- 展开 SubTask skeleton。
- 默认 round-robin placement。
- 默认 lexicographic subtask order。

Optim 可以做：

- 自定义 `core_id = func(i, j, ...)`。
- 搜索或生成 task order list。
- 生成多个 candidate `ExecutionPlan`。
- 反复调用 `evaluate` 比较结果。

```mermaid
flowchart LR
    P["EvaluatableProgram"] --> Planner["Default Planner / Optim"]
    I["EvalInputs"] --> Planner
    B["ResolvedBackend"] --> Planner
    Planner --> EP["ExecutionPlan<br/>bindings + subtask_order"]
    EP --> Eval["evaluate"]
    Eval --> Result["OperatorResult"]
    Result --> Optim["Optim compare / next candidate"]
    Optim --> Planner
```

关键点：

```text
optim 的产出就是 list + placement bindings，直接丢给 eval。
```

## 12. EvalOptions

`EvalOptions` 只控制校验和输出，不影响性能语义。

```python
@dataclass(frozen=True)
class EvalOptions:
    verify: bool = True
    trace: bool = False
    summary: bool = True
```

后续可扩展：

- `chrome_trace`
- `dump_intermediate`
- `debug_level`
- `fail_on_unresolved_symbol`

但不要把 costmodel、placement、ordering、算子属性放进 options。

## 13. Engineering Evaluation 执行流程

```mermaid
sequenceDiagram
    participant API as User API / Operator
    participant FE as Frontend or Adaptor
    participant PL as Planner or Optim
    participant EV as Evaluation
    participant CM as TileOp CostModel

    API->>FE: raw operator request
    FE->>FE: parse attributes, lower DSL or external IR
    FE-->>API: EvaluatableProgram + EvalInputs
    API->>PL: program + inputs + backend
    PL-->>API: ExecutionPlan(bindings, subtask_order)
    API->>EV: evaluate(program, request)
    loop subtask_order
        EV->>EV: check dependencies and channel runtime
        EV->>EV: expand selected subtask body
        EV->>CM: estimate event duration
        CM-->>EV: latency / transfer / cycles
    end
    EV-->>API: OperatorResult
```

## 14. 与当前实现的对应关系

当前代码中：

- `SubTaskGraph.from_func(..., core_mapping=...)` 同时做了 task 展开和 placement。
- `EventEvaluator` 同时做了 ready queue、policy choose、event eval、result summary。
- `SchedulingPolicy` 是开放策略对象。
- `CoreMappingFn` 是开放分核函数。

新方案中：

| 当前实现 | 新方案 |
| --- | --- |
| `core_mapping` 传入 eval | Planner 使用 mapping function，产出 `PlacementPlan.bindings` |
| `SchedulingPolicy.choose()` | Planner/Optim 产出 `OrderingPlan.subtask_order` |
| `EventEvaluator ready queue + policy` | Eval 按固定 order replay，并做合法性检查 |
| 多处独立加载/解析硬件 | 公开 `BackendConfig` 在边界解析一次，内部统一传递 `ResolvedBackend` |
| `BackendProfile.arch` 与 `BackendConfig.hardware` 双硬件来源 | 删除 `BackendProfile`，硬件只来自 `ResolvedBackend.hardware` |

## 15. 后续落地阶段

建议分阶段实现，不一次性重写所有 eval 代码。

### Phase 1: 新数据结构

新增：

```text
core/backend/evaluation/
  request.py
  symbols.py
  execution_plan.py
core/common/backend_config.py
```

先不移动现有 `EventEvaluator`。

当前已落地第一版：

```text
core/backend/evaluation/
  __init__.py
  dependence.py
  engine.py
  execution_plan.py
  planner.py
  request.py
  symbols.py
```

已包含：

- `SymbolEnv`
- `BackendConfig`
- `ResolvedBackend`
- `CostModelSelection`
- `ExecutionPlan`
- `PlacementPlan`
- `OrderingPlan`
- `EvaluationRequest`
- `evaluate(program, EvaluationRequest)`
- `SubTaskAccessSummary`
- `build_subtask_dependencies`

### Phase 2: Default Planner

新增默认 planner：

```text
DefaultExecutionPlanner
  -> build SubTaskGraph skeleton
  -> generate PlacementPlan.bindings
  -> generate OrderingPlan.subtask_order
```

第一版默认行为对齐当前 round-robin + lexicographic。

当前已落地第一版：

- `DefaultExecutionPlanner` 会生成完整 `PlacementPlan.bindings`。
- `DefaultExecutionPlanner` 会生成完整 `OrderingPlan.subtask_order`。
- 默认 order 保持 channel capacity/fanout 约束，对齐原默认执行行为。

### Phase 3: Eval 消费 ExecutionPlan

改造 `EventEvaluator`：

- 不再接收 `core_mapping`。
- 不再接收 `scheduling_policy`。
- 接收 `ExecutionPlan`。
- 按 `subtask_order` replay。
- 使用 `placement.bindings` 设置 `cv_group/lane/physical_core`。

当前已落地第一版：

- `EventEvaluator(execution_plan=...)` 可按固定 `subtask_order` replay。
- replay 前会校验 order 覆盖所有 subtask、无重复、无未知 id。
- replay 前会校验 placement 覆盖所有 subtask。
- 执行时会检查 producer dependency 和 channel runtime。
- `SubTaskGraph.from_func(..., placement_bindings=...)` 支持按 bindings 绑定资源。
- `EventEvaluator` 已新增 SubTask 级 RAW/WAR/WAW 依赖增强和 DAG 检查。
- SubTask 依赖分析已拆到 `core/backend/evaluation/dependence.py`。
- `SymbolEnv` 已接入 task range、channel token、for/if、region offset/size 等求值路径。
- `ts.barrier_all` / `ts.barrier` / `ts.set_flag` / `ts.wait_flag` 已作为零耗时同步 event 参与 predecessor 计算。

### Phase 4: CostModelSelection 接入

新增 suite/fallback suite 查找逻辑：

```text
suite -> fallback_suite -> error
```

记录 fallback 到 `OperatorResult.tuning_result["costmodel_fallbacks"]`。

当前已落地第一版：

- `MirCostModelDurationProvider` 接收 `CostModelSelection`，并转换成 `TileOpModelSelection`。
- event duration 通过 `predict_tileop_with_selection(...)` 查询 registry；registry 先按 `suite` 查询，再按 `fallback_suite` 查询。
- 两层都找不到时抛出 `No TileOp costmodel` 错误。
- fallback 会记录到 `OperatorResult.tuning_result["costmodel_fallbacks"]`。
- event trace 会携带 `costmodel` 字段，方便定位某个 event 是否使用 fallback。
- `CostModelSuite.DEFAULT` 已接入当前 registry。过渡期内它复用 legacy plain adapter；后续仍需要继续整理 legacy plain / default 的真实覆盖范围。

### Phase 5: 清理旧配置耦合

逐步替换旧的重复硬件解析和 eval 内部策略输入。

当前已落地第一版：

- 默认 `tilesim.simulate_operator(...)` 路径先把 `BackendConfig` 解析为 `ResolvedBackend`，再生成或接收 `ExecutionPlan` 并调用 `evaluate(...)`。
- `core/pipeline/tilesim_eng/dsl_to_mir_eng_sim.py` 已切到 `EvaluationRequest + ExecutionPlan` 路径。
- `execution_plan` 可由外部 Planner/Optim 直接传入，eval 只 replay 完整 `subtask_order` 和 `placement.bindings`。
- `BackendConfig` 是公开的未解析输入；`evaluate(...)`、Planner、DurationProvider 和 artifact export 统一使用内部 `ResolvedBackend`。
- `SchedulingPolicy` / `core_mapping` 仅作为兼容和默认 planner 输入存在，不再是 eval 的正式交接接口。
- `MappingConfig` 已从 `tilesim.build_backend_config(...)` 和 `EngineeringOperator.run()` 工程可达主路径移除。

`BackendProfile` 和 `evaluate_with_backend_config(...)` 已删除，不再保留双后端入口。

## 16. 运行模式与输出开关

工程可达 eval 默认以“正确性优先”为目标：完整构建 SubTaskGraph，按 `ExecutionPlan.subtask_order` 执行所有 subtask，并保留事件 trace。大算子调参时，这会带来明显的 Python 运行成本，因此新增两类轻量开关：

- 输出开关：只在需要时计算 trace、debug timeline、pipeline utilization、chrome trace 等诊断数据。
- 快速模式：只评估静态最重的 CV group，并在关闭详细 trace/debug timeline 时复用重复 subtask 的事件 profile。

### 16.1 OutputOptions

`OutputOptions` 是用户侧和 `EngineeringOperator.run()` 侧的统一输出配置。

```python
from core.pipeline.basic_operator import OutputOptions, OperatorExtraParam

# 最轻量：只返回 latency/component/data_transfer，不构建 result.trace，
# 不统计 pipe_utilization，也不导出任何文件。
param = OperatorExtraParam(
    output=OutputOptions(retain_trace=False),
)

# 只导出 pipe utilization CSV。eval 会统计 pipe busy/util，
# 但不会构建完整 event trace。
param = OperatorExtraParam(
    output=OutputOptions(
        output_dir="output/my_case",
        retain_trace=False,
        export_pipe_utilization=True,
    ),
)

# 导出 chrome trace / event trace，用于精度调试。
param = OperatorExtraParam(
    output=OutputOptions(
        output_dir="output/my_case",
        export_chrome_trace=True,
        export_event_trace=True,
        export_pipe_utilization=True,
    ),
)
```

开关语义：

| 字段 | 作用 | 代价 |
| --- | --- | --- |
| `retain_trace` | 是否保留内存中的 `OperatorResult.trace` | 大 case 会增加内存和 Python dict 构造时间 |
| `retain_debug_timeline` | 是否保留 channel/subtask debug timeline | 主要用于依赖排查 |
| `collect_pipe_utilization` | 是否强制统计 pipe utilization | 为 `None` 时由 `export_pipe_utilization` 自动决定 |
| `export_chrome_trace` | 导出 Chrome trace JSON | 需要 `trace` |
| `export_event_trace` | 导出原始 event JSON | 需要 `trace/debug timeline` |
| `export_pipe_utilization` | 导出 msprof 风格 pipeline CSV | 需要 pipe utilization 统计 |

当某类输出关闭时，eval 不应提前计算该类数据；例如关闭 `retain_trace/export_event_trace/export_chrome_trace` 后，不构造每个 event 的 trace dict。

### 16.2 Fast Mode

`fast_mode=True` 面向大规模离线扫描和 tiling 初筛，不用于最终精度验收。

```python
from tilesim import ArchName, BuiltinHardwareTarget, simulate_operator
from core.pipeline.basic_operator import OutputOptions

result = simulate_operator(
    my_kernel,
    dynamic_shape={"S": 8192, "D": 128},
    target=BuiltinHardwareTarget(
        ArchName.N910B3,
        aic_core_num=24,
        aiv_core_num=48,
    ),
    fast_mode=True,
    output_options=OutputOptions(retain_trace=False),
)
```

快速模式当前包含两件事：

1. `critical_core_only`：先基于完整 SubTaskGraph 估计每个 CV group 的静态事件负载，只保留最重 CV group 执行。CostModel 仍使用完整 active core count，因此带宽/并发参数不会退化成单核。
2. `subtask_profile_cache`：当 `cache_mode=OFF` 且未请求 trace/debug timeline 时，相同签名的 subtask 只精确评估一次，后续 replay duration、component time 和数据搬运统计。

限制：

- 快速模式结果是近似值，适合候选排序，不适合和 CAModel/msprof 做最终精度对比。
- 如果算子存在明显跨 CV 不均衡或非局部同步，必须回到全量模式确认。
- 如果开启详细 trace/debug timeline，会自动绕开 profile replay，以保证 event id、前驱边和 timeline 可检查。

### 16.3 推荐模式

| 场景 | 推荐配置 |
| --- | --- |
| 最终精度校验 | 默认全量模式，必要时打开 `export_chrome_trace/export_pipe_utilization` |
| 日常 latency 快速回归 | `OutputOptions(retain_trace=False)` |
| 大 shape tiling 初筛 | `fast_mode=True + OutputOptions(retain_trace=False)` |
| pipe 精度排查 | `retain_trace=False + export_pipe_utilization=True` |
| 依赖关系排查 | `export_event_trace=True` 或 `export_chrome_trace=True` |

本地 FA Ascend C case 的一次参考耗时显示，最大 case `c4_s2_8192` 从全量最小输出约 17.5s 降到快速最小输出约 3.8s；完整事件和 pipe 导出仍保留给精度调试使用。

## 17. 最终结论

最终接口边界：

```text
evaluate:
  输入：EvaluatableProgram + EvaluationRequest
  输出：OperatorResult
  职责：按确定执行计划求性能

planner/optim:
  输入：program + inputs + backend
  输出：ExecutionPlan(bindings + subtask_order)
  职责：决定分核和顺序

frontend/adaptor:
  输入：用户 DSL / 外部 IR / 原始算子请求
  输出：EvaluatableProgram + EvalInputs
  职责：解释算子语义并 lowering
```

这使得 eval 保持简单、确定、可验证，也让 Optim 可以自由生成任意复杂的 task 顺序 list，而不需要 eval 理解各种调度策略。
