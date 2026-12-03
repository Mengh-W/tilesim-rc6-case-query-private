# 瓶颈分析接口与负载均衡

本文定义分析请求、摘要和详情文件的协议。按搬运区间查效率时见[小包搬运](small_packets.md)，按 AIC 核查 HiVM 工作量时见[逐核工作量](hivm-aic-workload.md)。

## 范围与调用入口

本版本实现统一协议及真实的 load_balance、small_packets 分析器，提供逐核负载、独立任务重分配及候选策略仿真比较。原有 query/analysis 性能预测和 trace 输出继续使用；只有 analysis 执行瓶颈诊断。负载均衡会按保留的原始请求重放基线和候选计划；额外开销只发生在分析模式。

hanguang 的分析 API 新增可选的关键字参数，对当前批次内每个算子使用相同配置。不同算子需要不同配置时分别调用；原有 `analyze_performance(requests)` 调用保持有效。

```python
from hanguang.api.performance_analysis import analyze_performance

results = analyze_performance(requests, bottleneck_analysis={
    "bottleneck_types": ["load_balance"],
    "options": {},
})
report = results[0].bottleneck_analysis
```

配置对象不是 workload.attrs：前者是分析任务选项，后者描述算子语义/IR 运行参数。也不增加 implementation 参数。输入 JSON 文本由调用方用 json.loads 解析后传入。

## hanguang → tilesim

worker 的 JSON 请求增加 `bottleneck_analysis`，结构如下：

```json
{"bottleneck_types": ["load_balance"], "options": {}}
```

- bottleneck_types 是字符串列表，不固定枚举，便于后续扩展；省略、null 或 [] 均表示执行全部已注册分析器。
- options 是预留的 JSON 对象，省略时为 {}。框架原样传给每个分析器，不解释扩展字段。
- 重复类型、空类型名称、非列表类型、非对象 options 以及非有限浮点数不允许。未知顶层字段拒绝，扩展信息放入 options。
- 显式指定未知类型不会悄悄执行其他分析器，通过 unsupported_types 返回。

hanguang 的 Service 校验并复制配置，经 DispatchRequest → TileSimEngine → worker JSON 传递。hanguang 不需要导入 tilesim，也不维护支持的瓶颈类型列表。

worker 将适配后的原生模型实例交给 TileSim 公共预测入口：

```python
result = tilesim.predict_operator(
    operator,
    bottleneck_analysis={"bottleneck_types": [], "options": {}},
    source_path=original_ir_path,  # 读取临时快照时保留原始路径；DSL 可省略
)
report = result.bottleneck_analysis
```

`predict_operator` 接受 `BasicOperator` 类/实例（包括 DSL、TTIR、HiVM），也支持裸 DSL 函数。`simulate_operator` 直接运行 DSL 时支持相同的分析选项。`bottleneck_analysis=None` 表示关闭，结果字段为 None；`{}` 表示执行全部已注册分析器。配置在预测前校验，分析器异常继续向上传播。

TileSim 根据选项保留 MIR，在预测完成后构造 `BottleneckContext` 并调用分析器。上下文包含 prediction、input_type、source_path、operator、原生输入 metadata 和 mir_inputs，只在进程内使用，不属于 JSON 协议。hanguang 不构造上下文、不控制 MIR 保留，也不直接调用分析器；它负责 workload 适配、透传选项及返回报告。调用类/实例时，TileSim 对本次分析使用独立的输出选项，不修改调用方实例的选项。类/实例预测在分析前统一计入 kernel launch overhead，已有完成标记避免重复计账。

禁止将 worker 临时快照路径作为用户源码位置返回。小包分析已建立 TTIR/HIVM 行号映射，并根据 source_path 将临时快照位置还原为原始文件位置。

### TS-MIR 静态分析输入

`BottleneckContext.mir_inputs` 保存 `MirAnalysisInput` 列表，每项包含：

- `module`：本次仿真使用的 TS-MIR 模块。
- `backend`：该模块实际使用的 `ResolvedBackend`，供分析器读取硬件配置及阈值。
- `symbols`：该模块实际使用的 `SymbolEnv`，供分析器求值动态尺寸等表达式。前端已折叠的输入保留在 MIR 中，不保证全部原始 input_dict 都出现在 symbols 中。

使用列表是为了覆盖多段 DSL；不能把不同模块的符号表直接合并。模块及配置按引用保留，分析器必须只读访问，不修改后续分析器看到的输入。

原生调用通过 `OutputOptions(retain_analysis_inputs=True)` 开启保留，结果位于 `OperatorResult.mir_inputs`；直接调用 MIR/DSL 仿真函数时也可传同名关键字参数。默认关闭，与是否保存 trace 独立。公共预测入口收到非 None 的瓶颈分析配置时内部开启保留并构造上下文；hanguang 的 analysis 模式传分析配置，query 传 None。这些 Python 对象不经过 JSON 序列化；跨进程请求保持不变；内部详情由导出器转换为逐点列表及独立文件。

小包搬运分析通过 context.mir_inputs 重放完整工程仿真，比较当前带宽与标准参考值，并检查 COPY 的区间和依赖。TTIR/HIVM 来源沿 MirOp.loc 传到事件；没有可靠映射的位置仍省略。具体输出、状态和 hanguang 脚本命令见 [小包搬运设计](small_packets.md)。

## 分析器内部协议（不直接作为 hanguang 响应）

内部报告经过导出器转换后，经 worker 的 analysis.bottleneck_analysis 返回逐点列表，最终位于 hanguang AnalysisResult.bottleneck_analysis。对外格式见文末。Source 只记录预测来源。

以下是分析器内部 findings 协议示例，位置仅作格式演示：

```json
{
  "status": "completed",
  "requested_types": ["load_balance"],
  "analyzed_types": ["load_balance"],
  "unsupported_types": [],
  "findings": [
    {
      "bottleneck_type": "load_balance",
      "locations": [
        {"source_type": "ttir", "file": "operator.ttir", "line": 12, "end_line": 18}
      ],
      "suggestion": "建议重新分配相互独立的任务，使各核预计工作量更接近；需先确认任务依赖与数值精度约束。"
    }
  ]
}
```

每个 finding 包含 bottleneck_type 和非空文字 suggestion。locations 可省略，框架规范化为 []；一个问题也可对应多个位置。source_type 为 ttir/hivm_ir/dsl；file 标识原始文件，行号从 1 开始，end_line 可省略且不能小于 line。没有可靠映射时应省略位置，不能猜测。

| status | 含义 |
|---|---|
| completed | 所选分析器完成调度；具体是否完成检查必须查看阶段结论，不能仅凭 findings=[] 判断 |
| partial | 支持的类型已执行，部分请求类型不受支持 |
| unsupported | 显式请求的类型全部不受支持 |
| no_analyzers | 请求全部类型，但当前没有已注册分析器 |

本版本默认执行 load_balance 和 small_packets，显式请求未知类型仍返回 unsupported。内部报告使用 analyses.load_balance；hanguang 对外按分析点返回列表及独立详情文件，格式见文末。unsafe_to_repartition/budget_exceeded/not_applicable 不代表没有瓶颈，no_improving_candidate 也不代表全局最优。其他后端尚未提供诊断时，hanguang 字段为 null。分析器执行异常传播为 analysis 执行失败，不转换成“未发现瓶颈”。普通 query 不增加该响应字段，也不调用诊断入口。

## 后续只在 tilesim 中增加分析器

在 TileSim 模块初始化时导入并注册真实分析器（不使用函数内延迟 import）：

```python
from tilesim.bottleneck_analysis import bottleneck_analyzers
from your_analyzer_module import analyze_load_balance

bottleneck_analyzers.register("load_balance", analyze_load_balance)
```

分析器签名为 `analyze_load_balance(context, options) -> list[dict]`，每项遵循 finding 格式，问题类型必须与注册名一致。一次可返回多个问题；实际检查完成且没有问题才返回 []。不能分析的输入可以通过结构化返回值 `{findings: [], details: {...}}` 明确报告 not_applicable/unsafe_to_repartition；实际执行错误仍需抛出。相同类型重复注册拒绝；注册应在开始处理请求前完成。框架对不同分析器分别复制 options，防止扩展参数相互污染。

当前负载均衡实现从各核负载出发，验证任务可迁移性，再比较原策略与候选策略的仿真耗时；涉及归约顺序、共享写入、原子操作或跨核依赖时，必须先证明数值精度及确定性约束满足要求。当前 suggestion 只是建议文本，不自动修改 IR/DSL、分核策略或算子实现，也不代表精度验证已经通过。

## 部署与验证

需要同步部署支持 `predict_operator(..., bottleneck_analysis=...)` 且能接收 IR 模型的新版 tilesim 源码或 wheel。hanguang 的 query/analysis 均使用统一预测入口，不能继续使用缺少这些能力的旧 wheel。

测试使用仅存在于测试代码中的合成分析器验证选择、扩展参数、行号及建议文本回传。生产注册表已有 load_balance 和 small_packets。真实 DSL/TTIR/HiVM 联调验证报告透传、query/analysis 性能一致和 trace 正常。TileSim 的 tests/ut/test_load_balance.py 另验证优化算法、安全拒绝和可重放的改进计划。

## 负载均衡实现

详见 TileSim 仓库 `core/performance_analysis/README.md`；示例为 `examples/api/bottleneck_analysis/causal_attention.py`。算法的最优性仅针对固定可加任务负载模型，最终建议必须通过候选计划的完整仿真比较；不保证事件仿真全局最优。原生内存报告的 `analyses.load_balance.stages[].candidate_bindings`（导出文件根部 `candidate_bindings`）给出每个任务的目标核，只有该 stage 状态为 `improvement_found` 时才建议应用。

负载均衡安全检查可通过 `options.load_balance.max_safety_operations` 配置预算（默认 100000）。报告的 `safety_check` 提供实际展开与重叠比较次数；`budget_exceeded` 表示未完成证明，`unsafe_to_repartition` 表示发现跨任务内存冲突，`not_applicable` 表示当前证明器不支持该输入。


完整独立任务的寻优默认最多比较 3 个方案（`options.load_balance.max_candidate_evaluations`，包含原方案），缓存一次基线的任务负载，从原方案与可加负载模型种子出发进行最多 16 轮低成本迁移/交换（max_surrogate_rounds），并受 `max_surrogate_neighbors=100000` 的邻居总预算限制。代理评分只更新 move/swap 影响的两个核，然后完整验证少量候选，始终保留已仿真且不比基线差的最好结果。`search` 返回每次评估耗时和选中来源；`candidate_bindings` 是最终选择，`solver.assignment` 只是种子。微小收益未达到建议阈值时返回 `below_improvement_threshold`，不生成 finding；这与完全未找到更快方案的 `no_improving_candidate` 区分。


## 摘要与详情文件

hanguang 的 `bottleneck_analysis` 为分析点列表，每项固定包含以下五个字段；不再使用 `analyses` 包装：

```json
[
  {
    "type": "load_balance",
    "status": "below_improvement_threshold",
    "has_better_strategy": true,
    "optimization_description": "MIR module 0: Current max_to_mean_load: 1.12032. 按详情中的 candidate_bindings 迁移完整独立任务；收益低于建议阈值。",
    "details_file": "/server/output/analysis-unique/bottleneck_analysis_0.json"
  }
]
```

每个 MIR 阶段是独立分析点，允许多项具有相同 type。MIR 模块编号从 0 开始，写入描述和详情的 mir_module_index 字段。status 直接采用该分析点的最终状态，不再保留外层 completed/evaluated 状态包装：improvement_found、below_improvement_threshold、no_improving_candidate、budget_exceeded、unsafe_to_repartition、not_applicable；不支持的请求类型单独返回 unsupported 项。

has_better_strategy 为 true 表示已仿真验证存在更快方案，即使未达到建议阈值；完成比较无改善为 false；未能完成比较为 null。max_to_mean_load 不再是列表项字段，而写入 optimization_description，无法测量时不编造数值。

small_packets 使用相同的 has_better_strategy 语义；可证明连续的一维 COPY 在私有 MIR 上合并并重放，optimization_description 给出优化前后 kernel-body 耗时及收益。不能证明可执行的拼包方案时说明缺失条件，保留 null，不推测收益。小包详情文件在 optimization_description 后新增 candidate_solution，列出原始 IR 位置、具体事件、可重放合并组及最终选中的组；未验证的依赖候选单独标记。五字段摘要协议不变。详见 [小包搬运诊断](small_packets.md)。

每项 details_file 指向独立 JSON，其中只有本分析点的数据：type/status、mir_module_index、candidate_bindings、subtask_order、前后耗时、逐核/逐任务负载、安全检查、搜索记录等。最终映射位于文件根部 candidate_bindings，优先展示；不要使用 solver.assignment 替代。文件不包含 analyses/stages 外层包装。摘要与详情使用相同的最终 status。

核绑定采用全局逻辑编号：AIC 为 {"aic_core_id": 5}，AIV 为 {"aiv_core_id": 11}；两类核分别从 0 编号。AIV 编号等于 cv_group * aiv_lanes_per_group + lane，不输出旧的组内编号或 physical_core。

TileSim 指定 bottleneck_output_dir 时返回上述列表及逐点文件；未指定目录时保留原生完整内存报告（内部 analyses 协议），以便调试。hanguang 默认指定目录，并在 worker 退出前将每个文件分别保存为 bottleneck_analysis_<序号>.json，更新为持久目录的绝对路径。目录由 HANGUANG_TILESIM_OUTPUT_DIR 控制，默认 logs/tilesim；文件生命周期由部署方管理。hanguang 与 TileSim 应一起更新，旧字典式导出会被明确拒绝，避免错误解析。


分析专用执行预算：options.load_balance.max_simulation_steps（默认 200000）及
max_simulation_seconds（默认 60 秒）用于 DSL 等已有完整任务的候选重放，不改变普通性能预测。

HiVM 的 load_balance 改用轻量 AIC 矩阵工作量分析：解释实际控制流，统计每核 GEMM/MMAD 次数与 2MNK，不构建事件图。其预算为 max_workload_steps（默认 5000000）和 max_workload_seconds（默认 60 秒）。成功状态 estimated_only，has_better_strategy=null；未知控制/尺寸返回 not_applicable，预算耗尽返回 budget_exceeded。

摘要的 max_to_mean_load 明确指 AIC 矩阵工作量；详情保留各核计数和计算特征，不声称实际提速或计算独立性。现有五字段列表协议不变，普通 MatMul 寻优保持原路径。详见 [HiVM AIC 工作量](hivm-aic-workload.md)。


## TTIR 负载均衡支持范围

当前 TTIR 前端生成代表性的混合任务，没有完整 launch grid、逐核绑定及独立逻辑任务边界，不能可靠统计每核负载或搜索分核策略。请求 `load_balance`（包括未指定类型而调用全部分析器）时，返回 `status: "unsupported"`、`has_better_strategy: null`，通过 `optimization_description` 说明上述原因；详情文件也保存原因。不输出负载比或候选策略，不额外进行分析用的仿真重放。

该限制不影响正常 TTIR 性能预测。通过 `input_dict` 绑定 `%39`、`%53` 等具体标量值可以执行预测，但不会补齐调度信息。可以选择支持的 DSL 模型，或使用 HiVM 的分析路径；HiVM 的轻量工作量建议仍不等于已验证实际提速。原始内存报告在 `analyses.load_balance` 中返回不支持状态，导出的五字段列表协议保持不变。

已验证的更优方案不会因后续候选超预算而丢失：保留 `status=improvement_found`，以 `search.stop_reason=simulation_budget_exceeded` 记录停止原因。`search.surrogate_stop_reason` 单独报告代理搜索是否耗尽邻居预算。

HiVM 保留的分析输入借用本次预测的参数和控制数据，不对整份参数深拷贝。公共预测与瓶颈分析同步完成；直接保留 `mir_inputs` 后延迟分析的调用方，应保持参数和控制数据不变。
