# 负载均衡分析与优化建议

## 目录与接口

`core/performance_analysis/` 放置可复用的瓶颈分析功能，当前实现为：

- `load_balance/analyzer.py`：逐核/逐任务测量、安全检查、候选计划仿真及报告。
- `load_balance/search.py`：保留原方案的、由完整仿真评分的任务迁移/交换搜索。
- `load_balance/solver.py`：最长任务优先（LPT）和有预算的精确分支定界搜索。
- `load_balance/safety.py`：完整任务迁移的静态独立性检查。

后续小包搬运等功能在同级目录新增，不放入负载均衡分析器。`tilesim/bottleneck_analysis.py` 负责注册、选择及协议校验；`tilesim/api.py` 构造上下文并调用分析器。hanguang 只透传选项和报告，不需要实现调度算法。

```python
result = tilesim.predict_operator(
    operator,
    bottleneck_analysis={
        "bottleneck_types": ["load_balance"],
        "options": {"load_balance": {
            "max_tasks": 256,
            "max_search_nodes": 100000,
            "max_candidate_evaluations": 3,
            "max_surrogate_rounds": 16,
            "max_simulation_steps": 200000,
            "max_simulation_seconds": 60.0,
            "max_safety_operations": 100000,
            "min_improvement_us": 1e-6,
            "min_improvement_ratio": 0.01,
        }},
    },
)
report = result.bottleneck_analysis
```

省略瓶颈类型/空列表执行所有已注册分析器，目前包括 load_balance 和 small_packets。整个 `bottleneck_analysis=None` 则关闭分析。分析器仍在仿真后调用；query 不增加分析重放。只提供建议，不自动改写代码或应用映射。

## 数据与负载口径

`MirAnalysisInput` 增加原始 `evaluation_request`，保留真实分核、发射顺序、硬件、符号和仿真选项。每个 MIR 模块独立分析，避免多段 DSL 的任务 ID 和符号互相混淆。

每个模块先以原始计划做完整事件仿真，关闭 critical-core/fast/profile-replay，收集 trace。任务负载采用该任务所有事件时间区间的**并集长度**（微秒），核负载采用该核所有任务事件时间区间的并集；不将重叠流水线耗时简单相加。报告包含所有该类物理核，空闲核负载为 0，另给 completion_us、相对整个模块结束时间的 idle_us、最大/平均负载比。任务表保留任务 ID、逻辑索引和当前核绑定。

这是模型内的忙碌时间，不是硬件计数器采样。比较只针对模块 kernel body，启动开销不变。存在多模块时不把单个模块的收益冒充整个算子的收益。单代表核 IR 无法推导所有真实核的工作量，会明确标为不支持重分核。

## 算法与最优性边界

优化目标为固定任务耗时模型的 `min max(sum(task_weights_on_core))`。任务不可拆分，候选核属于同一类型。

1. LPT 降序任务贪心提供可行上界。
2. `max(max_task, total/core_count)` 提供下界。
3. 不超过 24 个任务时，进行有节点预算的分支定界搜索，跳过对称核负载。
4. 搜索完成，或上下界相等（浮点容差内），才标记 `solver.optimal=true`。超过任务数/搜索预算时保留贪心/搜索已找到的解，`optimal=false` 并返回下界。

这证明的是**固定可加任务负载**下的最优分配。缓存、带宽、流水线交叠及核占用可能让真实仿真时间依赖分配；因此不宣称事件仿真全局最优，显式返回 `simulator_global_optimality_proven=false`。

原方案始终作为保底解。一次完整基线重放按展开任务顺序提取 active_us，校验任务 ID 唯一后，全部候选复用同一份 weights。权重不跨请求复用，也不凭 shape 相同就假定任务成本相同。LPT/分支定界生成种子；从原方案与种子出发进行低成本 move/swap，最多 max_surrogate_rounds=16 轮，期间不调用仿真。搜索结束后才验证种子及少量按可加负载排序的候选。禁止按代理评分直接决定优化收益；相同耗时不替换原方案。

默认最多评估 `max_candidate_evaluations=3` 个方案（含原方案）。设为 1 时只返回原方案。预算用尽后返回已经评估的最好结果，保证耗时不高于基线；不宣称全局最优。`search` 包含评估历史、选中来源、是否原方案及停止原因。`solver` 仍描述固定负载求解器的种子结果，其 assignment 不代表最终选中的映射；最终使用 `candidate_bindings`。

候选映射生成 `PlacementPlan`，保持原 `OrderingPlan` 和任务内部全部操作顺序，在相同硬件和成本模型下完整重放。只有 kernel body 耗时降低超过绝对及相对阈值，才输出 `load_balance` finding；没有更快方案时保留原方案并返回 `no_improving_candidate`；找到微小收益但未超过建议阈值时返回 `below_improvement_threshold`，保留最好映射但不生成 finding。均不报告“已证明没有更优策略”。

## 精度与确定性

首版只处理单个 AIC 或 AIV 任务模板的独立子任务。展开静态循环及条件，解析符号和 GM 访问范围，按 TS-MIR storage_key/alias_set 契约检查任意不同任务间的 RAW/WAR/WAW 重叠。访问按存储身份和读/写类型分组，只比较同一存储对象上至少一方写入的区域；单个任务中相同具体区域与访问类型去重。所有当前任务访问检查完毕后才加入索引，避免把任务内部正常的 RAW/WAR/WAW 当成跨任务冲突。

以下不支持的情形不给可执行重分核建议，而返回 `not_applicable` 及原因：跨任务通道/依赖、MIX/共享状态、多任务模板、原子或未知操作、数据依赖控制流、不能解析的索引、非普通 GM 寻址、范围不明确的指针式 copy，等情况。已发现跨任务读写/写写重叠时返回 `unsafe_to_repartition`；安全检查预算耗尽则返回 `budget_exceeded`，不能将检查未完成归类为已确认不安全。

整个任务迁移不拆归约、不改变内部浮点运算顺序。独立性证明成立时，在 MIR 的无隐藏别名/副作用契约内保持计算语义；它不是对实际生成硬件代码的数值验证。部署建议仍需对真实实现做数值对比，禁止以预测收益替代精度验证。

## 返回信息

原有 `findings` 仍只包含类型、可选位置、文字建议。新增 `analyses.load_balance` 存放结构化数据，即使没有 finding 也返回检查状态：

- `stages[].current_cores`、`tasks`：当前逐核/逐任务负载。
- `current_latency_us`、`candidate_latency_us`、`improvement_ratio`：完整仿真比较。
- `solver`：算法、上/下界、搜索数、固定负载模型的最优性证明状态。
- `candidate_bindings`：任务 ID 到全局核编号的映射。AIC 任务为 `{"aic_core_id": 5}`，AIV 任务为 `{"aiv_core_id": 11}`，仅输出适用字段。AIC/AIV 分别从 0 编号；`aic_core_id = cv_group`，`aiv_core_id = cv_group × aiv_lanes_per_group + lane`。同样的表示用于 `tasks[].binding`、`current_cores` 和 `candidate_cores`，不再输出 `cv_group`、`lane` 或 `physical_core`。编号是当前 TileSim 硬件配置中的全局逻辑编号，不是设备物理拓扑 ID。
- `subtask_order`：保留的任务发射顺序。
- `safety_proof`、`precision_scope`：安全边界。
- `safety_check`：节点展开数、重叠比较数、唯一/重复访问数及安全检查预算。
- `status`：`improvement_found`、`below_improvement_threshold`、`no_improving_candidate`、`unsafe_to_repartition` 、`budget_exceeded` 或 `not_applicable`；未完成或未支持的检查不表示不存在瓶颈。

原始源码行号不可靠时仍返回空 locations。默认最多分析 256 个任务，安全展开与有效重叠比较共享 `max_safety_operations`（默认 100000）步预算；超预算明确报告 budget_exceeded，不能作为平衡结论。候选绑定只有 `improvement_found` 时才是优化建议。

## 示例与验证

```bash
PYTHONPATH=. python examples/api/bottleneck_analysis/causal_attention.py
python -m pytest -q tests/ut/test_load_balance.py
```

示例模拟 causal attention 的三角形 QK GEMM 阶段：8 个 query tile 分配到 4 个 AIC，query row i 处理 i+1 个 key tile。初始连续行分配造成后几个核更重。它不是完整 FlashAttention，不包含 softmax、PV 或块内逐元素 mask。

当前 910B1 成本模型下，原计划约 3.224 us，候选约 2.041 us，降低约 36.7%；这是仿真结果，不是实机加速承诺。测试验证小规模精确解与穷举相符、预算耗尽不虚报最优、均衡输入无虚假建议、候选可重放，以及共享写入/原子/依赖/未解析地址被拒绝。


### hanguang MatMul 回归

通过 hanguang 分析 API 运行 `tests/fixtures/tilesim/matmul_request.json`，默认预算下完成 64 个任务、24 个 AIC 的检查和候选重放。安全检查为 3008 次 MIR 节点展开、2016 次同存储写写比较，共 5024 步；不同输入存储及只读输入之间不再产生无效比较。

当前模型下，原计划 body 为 13.783906 us，LPT 候选为 13.992936 us（约慢 1.52%），故返回 `no_improving_candidate` 且 findings 为空。64 个不可拆任务分配到 24 核产生 2/3 个任务的离散差异；核负载不完全相等不等于存在可获益的重分配。候选任务权重可加模型也不能替代完整仿真，因为流水线交叠/缓存会随放置变化。这一结果不证明原计划全局最优，仅表示本轮候选无收益。


### 保底寻优的 MatMul 验证

在上述 64 任务/24 核 MatMul 上，历史版本使用 12 次完整仿真（含原方案），原方案 13.783906 us，单独 LPT 方案 13.992936 us；迁移/交换搜索找到 13.717372 us 的方案，约改善 0.483%。默认建议阈值为 1%，因此状态为 `below_improvement_threshold`，findings 仍为空，但 candidate_bindings 已是本轮最快方案。既不会退化到较慢的 LPT 方案，也不会将微小收益误报为显著瓶颈。性能预测值仍对应原始算子，建议映射不会自动应用。


## 对外报告文件

通过 hanguang 使用时，bottleneck_analysis 为分析点列表，每项仅包含 type、status、has_better_strategy、optimization_description、details_file。每个 MIR 模块独立成项，详情以 mir_module_index 标识从 0 开始的模块编号，描述使用 MIR module <编号>；max_to_mean_load 写入描述；每项对应独立详情 JSON，根部优先展示 candidate_bindings，无 analyses/stages 包装。详情导出由 report.py 完成，hanguang 负责持久保存每个文件。未指定输出目录的原生内存报告仍采用前文结构。具体协议见[瓶颈分析接口](../../docs/analysis/bottleneck-analysis.md)。

## 小包搬运分析

已新增统一带宽判定、COPY 拼包候选检查、TTIR/HIVM 原始位置及注释副本输出。
使用说明、参考带宽口径、能力边界和验证命令见 [小包搬运设计](../../docs/analysis/small_packets.md)。

## HiVM 轻量 AIC 工作量分析

HiVM 输入现走独立轻量路径：按实际控制流累计 GEMM/MMAD 次数与 sum(2MNK)，不运行分析用的全 grid 事件仿真。普通预测仍保留原路径。

默认返回 estimated_only、has_better_strategy=null。详情包括每个 AIC 的 matrix_instruction_count、matrix_scalar_ops 和计算特征计数。该负载比不是耗时比。默认不生成分核映射；显式指定 workload_task_index 时，可实验性输出基于原分核和 LPT 的 move/swap 工作量分配建议，不运行安全检查，不自动修改 IR，也不表示已验证实际提速。

轻量解释预算使用 max_workload_steps=5000000、max_workload_seconds=60.0。控制数据、维度或 launch 数缺失时明确报告不适用；超限不输出部分负载冒充完整统计。

上述替代了 HiVM 先做全核事件重放再收集负载的旧流程。DSL MatMul 继续采用已有任务缓存、代理搜索和少量完整验证，max_simulation_steps/seconds 仍适用于该路径。

完整说明及字段见 [HiVM AIC 工作量](../../docs/analysis/hivm-aic-workload.md)。
