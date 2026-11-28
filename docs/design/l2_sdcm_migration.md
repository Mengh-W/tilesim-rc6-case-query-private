**L2 SDCM 实现分析与迁移记录**

更新日期：2026-09-11。SDCM 已接入目标分支工作区；第 1–6 节保留来源分析，第 7 节起记录实现、使用方式与验证结果。

| 项目 | 本次检查的本地 Git 快照 |
|---|---|
| 目标分支 | `dev_zsh/l2_cache`，`c8a140001213a790dcf9353532ab86cdd3950d26` |
| 来源分支 | `dev_wzb/L2_SDCM`，`6f08e7e3c6d02d94e2493edc06f2406a00894b2d` |
| 共同祖先 | `c920189a0b53886ebdb419c7d724be17618a5963` |

本次按“纯算法移植 → MIR 访存适配 → 逐次访存耗时接入 → 回归”完成接入。来源分支依赖已经被目标分支移除的 classic engineering 后端，整分支合并会混入旧算子改造、硬件配置及大量测量原始文件。应按功能提取，不恢复 `Section/Tile/InterCorePipeline`。

**1. 原模型到底计算什么**

它以访存块的复用距离估算组相联缓存的命中概率。它不维护真实 cache line 的 tag/set，也不模拟物理地址 hash、slice、MSHR 或替换过程。这里的“tile”是建模访问单元，不能等同于硬件 cache line。

核心代码是来源分支的 [`cache_hit_caculator.py`](https://github.com/tilesim/tilesim/blob/6f08e7e3c6d02d94e2493edc06f2406a00894b2d/core/backend/engineering_costmodel/core/cache_hit_caculator.py)。其中同时存在三条不同路径：

| 函数 | 含义 |
|---|---|
| `calculate_classical_l2_hit_rate` | 保留旧 master 行为：整 tile key、0/1 命中、元素数加权、包含输出；容量不足只淘汰一次 |
| `calculate_l2_hit_rate` | 改进的确定性 LRU 对照：canonical key、按字节计量、支持部分命中、容量不足连续淘汰 |
| `calculate_l2_hit_probability` | 本次要迁移的 SDCM：按复用距离计算概率 |

虽然队列名为 `FixedFIFOQueue`，命中后执行 `move_to_end`，实际使用的是 LRU 式更新。当前来源分支的正常关闭路径调用第一项；第二项主要用于对照测试，不能把两者混称为同一个 legacy 模型。

**2. 原调用链与访问流构造**

```mermaid
flowchart TD
    R[工程 YAML l2_cache.model] --> C[检查硬件 l2_model_sdcm 参数]
    C --> T[算子生成 Section 与输入输出 Tile]
    T --> A[按 section 依赖统一 canonical 区域]
    A --> O[batch 顺序作为优先级并执行稳定拓扑排序]
    O --> L[逐核计算 L1 命中并过滤未到达 L2 的访问]
    L --> D[GCD 字节单位与 Fenwick 复用距离]
    D --> P[每个访问块的 SDCM 命中概率]
    P --> H[按字节聚合 tile 概率及整体读命中率]
    H --> M[AIC 与 AIV 的 MTE2 期望耗时]
    M --> S[原有流水线耗时与统计]
```

入口见来源分支 [`inter_core_pipeline.py:394`](https://github.com/tilesim/tilesim/blob/6f08e7e3c6d02d94e2493edc06f2406a00894b2d/core/backend/engineering_costmodel/core/pipeline/inter_core_pipeline.py#L394)。

1. 工程 YAML 的 `l2_cache.model` 默认 `sdcm`。开启时必须有架构 `l2_model_sdcm` 参数，运行策略独立于硬件参数。
2. 每个 tile 初始访问 key 为 `cache_key`，否则使用 `tile_name`；大小为元素数乘 dtype 字节数。
3. `assign_canonical_cache_tiles` 收集同一生产者输出及所有消费者输入的二维边界，用边界并集切成共同小矩形。生产者和消费者用 `section_output_<producer>_r..._c...` 共享 key；转置输入先映射回生产者坐标。
4. 该统一分块只针对 section 依赖连接的中间张量，并未为所有外部输入建立通用物理地址映射。单输入 AIV 的历史编号不一致另有兼容分支。
5. `order_tiles_by_dependencies` 增加同一计算事件的 input→output 边，以及 canonical key 对应的 producer→consumer 边；使用原访问序列位置作为堆排序优先级，检测循环依赖。
6. L1 命中由旧模型逐核计算。只有 `l1_hit == 0` 的 tile 才进入 SDCM，避免 L1 复用刷新全局 L2 历史。

原顺序是遵守依赖的合成序列，并非由完整多核时序推导的访存顺序。

**3. GCD 单位、复用距离和概率公式**

设所有 canonical 访问大小为 `b_i`，有效容量为 `C_eff`，配置相联度为 `A`：

```text
u = gcd(所有正的 b_i)                 # 字节
C = C_eff / u                        # 归一化容量，不是硬件 cache line 数
A_eff = min(A, max(floor(C), 1))
p_set = min(A_eff / C, 1)
```

每个 key 在 Fenwick 树中只保留最近一次访问位置，位置权重为 `b_i/u`。再次访问 key 时：

```text
d = prefix_sum(序列末尾) - prefix_sum(该 key 的上次位置)
```

因此 `d` 是上次访问之后出现的**不同 key 的字节权重之和**，不是访问次数。相同 key 被多次访问只计最近一次。对于等大小序列 `A,B,C,B,D,A`，末尾 A 的距离是 3，而不是 4。

每个计算 tile 内的全部 canonical 子块先读取同一份旧状态，再统一更新历史；这些子块不会因枚举次序相互造成距离增长。迁移必须保留该分组语义，也必须保证组内 key 去重、同 key 大小恒定。

SDCM 的核心是假设每个距离单位独立、均匀映射到 set，冲突数服从二项分布：

```text
X ~ Binomial(d, p_set)
P_hit = P(X < A_eff)
      = sum(comb(d,k) * p_set^k * (1-p_set)^(d-k), k=0..A_eff-1)
```

代码的分支为：首次访问或非正大小→0；`C<1` 或无效相联度→0；`d<A_eff`→1；`p_set=1` 且超过前述阈值→0。`d<64` 使用二项式求和，`d>=64` 使用连续性修正的正态近似：

```text
P_hit ≈ Φ((A_eff - 0.5 - d*p_set) / sqrt(d*p_set*(1-p_set)))
```

最后裁剪到 `[0,1]`。Fenwick 部分复杂度约为 `O(M log N)`，`N` 是访问组数，`M` 是 canonical 子块访问总数；此外还有分块、排序及概率计算开销。不能忽略多维边界交叉形成大量子块的成本。

**4. 统计和耗时如何受影响**

每个 tile 的概率为 `sum(b_i * P_i) / sum(b_i)`，同时写入 `l2_hit_prob` 和 `l2_hit`。全局默认只统计到达 L2 的读访问：

```text
read_hit_rate = sum(weight_i * bytes_i * P_i) / sum(weight_i * bytes_i)
```

写访问仍更新历史，相当于默认 write allocate，但默认不计入读命中率。`include_write_in_stats=True` 才把写纳入总体分母；独立读写统计由测量脚本自行计算。绕过 L2 的写在 microbenchmark 脚本里被预先过滤，尚不是核心算法内的策略接口。

`cache_stat_weight` 只放大统计，不会把访问重新执行多次，因此不等价于真实重复访问流。

来源分支的 AIC MTE2 计算为：

```text
T_miss = 0.014 us + bytes / B_GM
T_hit  = 0.003 us + bytes / B_L2
T      = P_hit*T_hit + (1-P_hit)*T_miss
```

AIV 也进行命中/未命中耗时混合，且将命中概率加入 tile 耗时缓存 key。读命中收益主要反馈到 MTE2；写虽然影响后续命中，不能据此认为所有写回耗时都已接入 SDCM。旧 `_cache_stat` 的 `L2_cache` 统计的是带未命中权重的访问量，并非 L2 驻留峰值。

FA 的改动还包括：真实 Q/K/V 的 batch/head 身份、GQA 的共享 KV head 映射、中间 dtype 修正、大规模输入保留全部 head 与真实核数、S1 最多取 512 行，第二个 256 行窗口使用统计权重，最终按 S1 比例放大时间。部分改动未受 SDCM 开关保护。因此即使挑选算法提交，也需要剥离这些旧算子行为变化。

**5. 标定证据与已经验证的局限**

来源 910B3 配置的物理 L2 为 192 MiB，有效容量为 218 MiB，相联度为 24。218 MiB 是补偿粒度和访问交织误差的拟合参数；24-way 在原说明中也属于暂定参数，不能把两者写成已经验证的物理硬件事实。

下表来自来源分支保存的结果，本次没有重新运行硬件采集。pp 为命中率绝对误差的百分点。

| 既有验证 | 数量 | SDCM MAE | 对照或限制 |
|---|---:|---:|---|
| microbenchmark 读指标 | 112 个指标 | 2.24 pp | 最大误差 63.18 pp |
| G4 多核共享 | 12 个指标 | 13.33 pp | 原说明明确指出各核访问流串行拼接的偏差 |
| GEMM | 36 cases | 3.77 pp | 改进 LRU 对照 9.23 pp |
| FA | 31 cases | 4.40 pp | 改进 LRU 对照 5.05 pp；超 L2 组仍为 12.44 pp |

证据：[microbenchmark 说明](https://github.com/tilesim/tilesim/blob/6f08e7e3c6d02d94e2493edc06f2406a00894b2d/910B3_test/microbenchmark/README.md)、[GEMM 汇总](https://github.com/tilesim/tilesim/blob/6f08e7e3c6d02d94e2493edc06f2406a00894b2d/910B3_test/full_gemm/results/summary_three_way.json)、[FA 汇总](https://github.com/tilesim/tilesim/blob/6f08e7e3c6d02d94e2493edc06f2406a00894b2d/910B3_test/full_attention/results/summary_three_way.json)。这些命中率结果不等于端到端耗时精度。

初始分析阶段的本地验证：仅把旧 `Tile` 注解替换为 `object`，调整测试导入路径后，原 `test_cache_hit_calculator.py` 的 **20 个测试全部通过**。当时尚未改动生产代码。额外探针确认：

| 输入 | 实际结果 | 含义 |
|---|---|---|
| 容量 8B；访问 `small(1B), A(16B), A(16B)` | 最后 A 命中概率 1 | 大块自身大小未进入命中条件，不能作为严格容量仿真 |
| 容量 16B、2-way；`A(4B),B(4B),A(4B)` | 最后 A 概率 1 | 全局 GCD 为 4B |
| 上一序列末尾增加 `tail(1B)` | 前面 A 的概率变为 0.921142578125 | 全局 GCD 降为 1B，未来的小块会改变已有访问的建模粒度 |
| `d=64,A=1,C=128` | 正态近似 0.5；精确值约 0.60534 | 只按 `d>=64` 选择近似，在小均值场景存在误差 |

验证文件：原测试结果（外部归档 `l2-sdcm-analysis-20260911/reference-tests.xml`）、边界探针结果（外部归档 `l2-sdcm-analysis-20260911/probes.json`）。这些是算法行为检查，不是完整旧后端或迁移后集成测试。

**6. 目标分支现状与迁移边界**

| 原实现位置 | 目标位置 | 迁移判断 |
|---|---|---|
| `core/config/arc_spec.py` | [core/arch/config.py](../../core/arch/config.py) | 增加类型化 SDCM 参数；保持现有配置加载流程 |
| 请求开关写入 `ArcConfig` | [EvalConfig](../../core/common/backend_config.py) 和 [EvalOptions](../../core/backend/evaluation/request.py) | 模型策略放 EvalConfig；EvalOptions 继续管理执行和输出开关 |
| 旧 Section/Tile | [TensorRegion](../../core/frontend/ir/mir/effects.py) 与 Event | 从实际 GM 搬运提取身份和范围 |
| `InterCorePipeline` | [engine.evaluate](../../core/backend/evaluation/engine.py) 与 [EventEvaluator](../../core/backend/evaluation/evaluator.py) | 增加访存分析/回放流程，保留既有 ExecutionPlan |
| `tile.l2_hit_prob` | 每个 event/transfer 的 L2 分析结果 | 不给已删除的 Tile 类补字段 |
| AIC/AIV MTE2 混合 | [duration_provider](../../core/backend/evaluation/duration_provider.py)、TileOp 与 [BandwidthRequest](../../core/arch/performance/bandwidth.py) | 传入逐次访存概率，使用现有 HIT/MISS 曲线 |
| 旧 ResultKey | [result_builder](../../core/backend/evaluation/result_builder.py) 与 OperatorResult | 补读写字节计数和命中率聚合 |

已有 `CacheTracker` 处理 L1/UB/L0 的容量 reserve/commit/release；L2 不参与容量阻塞。SDCM 是共享缓存命中分析，应作为独立状态，不改变 `cache_mode=off/record/enforce` 的现有含义。

目标已有两种人工命中干预：`EvalConfig.l2_hit_pipeline_roles` 把选定 COPY 的 GM 端点临时改为 L2；`ConfiguredBandwidthPredictor.set_l2_hit_rate` 使用全局概率混合 GM/L2 曲线。后者只接受 `(0,1)`，默认关闭，且不是每事件状态。两者都不能直接替代 SDCM。

目标 910B3 使用 1800 MHz 和 YAML 带宽模型，来源配置是 1650 MHz 和 CSV。只能追加 SDCM 标定字段，不能覆盖时钟、核配置、启动开销或带宽文件。

**7. 已实现的配置入口**

默认关闭，每次 kernel 评估 cold start。Python 入口：

```python
from tilesim import L2CachePolicy, OperatorExtraParam
extra = OperatorExtraParam(l2_cache=L2CachePolicy(model="sdcm"))
# 将 extra 传给 OperatorInput.param；直接 MIR 入口使用 EvalConfig(l2_cache=...)。
```

服务请求：

```json
{
  "op_name": "FlashAttentionAscendC",
  "backend_type": "eng",
  "target": {"type": "builtin", "arch": "910B3"},
  "input_dict": {"b": 1, "n": 1, "s1": 4, "s2": 1104, "d": 64, "dtype": "fp16"},
  "extra_param": {"l2_cache": {"model": "sdcm"}}
}
```

服务 API 不再包含顶层 L2 开关，也不进行模型选择；工程默认值与底层显式覆盖统一由 EvalConfig 解析。THEO、缺少模型参数、人工 role 命中或全局命中率混用均拒绝。实际读路径必须同时存在 GM/MISS 与 L2/HIT 带宽曲线。

910B3 与 910B1 均配置以下 SDCM 参数。910B1 按用户要求直接沿用 910B3 的参数，不重新标定；两者保留各自时钟（1800/1850 MHz）、核数、带宽曲线和启动开销：

```yaml
l2_model_sdcm:
  effective_capacity_kb: 223232  # 218 MiB，有效拟合容量
  associativity: 24
```

910B1 请求将 `target.arch` 设为 `910B1`，同样使用 `extra_param.l2_cache.model="sdcm"`。其现有 `bandwidth_910B1.yaml` 已提供 GM/L2→L1、UB、L0A、L0B 的 MISS/HIT 曲线；模型默认仍为 off。

910B1 配置移植验证：架构加载与 SDCM 现有单测 **85 项通过**；另在 910B1 上完成重复 COPY、显式 GEMM、BSND/BNSD FA 服务请求验证，检查 cold start、trace/fast 开关一致性及启动开销只计一次。配置对照确认除 `l2_model_sdcm` 外，910B1 YAML 与目标 HEAD 内容一致。结果：单测 XML（外部归档 `l2-sdcm-migration-20260911/b1-config-tests.xml`）、910B1 集成摘要（外部归档 `l2-sdcm-migration-20260911/b1-integration.json`）。

**8. 实现与物理地址契约**

| 层 | 文件 | 职责 |
|---|---|---|
| 算法 | `core/backend/evaluation/l2_sdcm.py` | 独立 `AccessGroup/CacheAccess`，全局 GCD、Fenwick、同组先查询后更新、来源概率公式 |
| 地址 | `core/backend/evaluation/l2_access.py` | `(event_id, transfer_index)`、allocation/slot、字节区间、实际字节数和完整搬运几何；按存储统一边界 |
| 访问准备及在线调度 | `l2_evaluation.py`、`l2_scheduler.py`、`engine.py` | 准备物理访问与依赖图，按最早开始时间全核调度，逐搬运查询并更新共享历史 |
| 耗时 | `BandwidthRequest`、plain COPY、Ascend C CCE | 每次读按相同完整几何混合 HIT/MISS 耗时；保留计算段、写耗时和原启动开销 |
| 结果 | `core/common/l2_cache.py`、`OperatorResult` | 原始字节计数、按字节加权组合及服务输出 |

普通输入使用共享 `storage_key`，不加 core id。地址使用 `raw_shape` 行主序，或显式 `physical_strides`（元素单位）/`byte_strides`（字节单位）。DSL 的 `T.Tensor(..., strides=(...))` 声明物理步长；COPY 支持 scalar GM 起始地址和 `valid_shape`。

固定槽数据 pipe 由生产者用 `push(token=t, slot=s)` 指定槽号，消费者从匹配的 token 继承。普通 workspace 搬运可用 `workspace_slot` 或 `gm_slot` 描述槽，或用 `gm_allocation` 声明共享的物理分配；涉及 pipe 端点的 `T.copy` 会拒绝这些参数及 `slot`，读写都使用 pipe 上声明的 workspace。`gm_strides` 描述 GM 视图的物理元素步长。`same_cv_group` 的物理身份包含 CV group，lane 私有 allocation 可编码到 slot。

FA 的地址注解来自本地 Ascend C 内核 `cann/ops-transformer/attention/flash_attention_score/op_kernel/arch22/flash_attention_score_s1s2_bn2gs1.h` 的 `InitInput`、`Process` 和 `SetExtraInfo`：

- BSND/BNSD 的 Q/K/V/O 采用各自物理行/头步长。
- 当前 ROW_MAJOR GM 路径的 QK/P 共用 `fa_mm1_stage1` allocation；P 使用 FP16/BF16 元素字节数。
- 按现有 core mapping 区分 AIV lane，slot 包含 taskId 双缓冲和 query 状态缓冲；不同 token 可复用同一物理 slot。
- 尾 KV 块 workspace 行距使用实际 `k_count`。FIXPIPE 分段写与 DataCopy/ND2NZ 读按同一字节区间相交。
- 保留目标 DSL 现有显式 GM 搬运、tiling、任务依赖和计算，不引入来源 FA 的采样或改写。

DataCopy 的 blockLen/stride 按 32B 单位，ALIGN/DataCopyPad 的 GM stride 按字节；DataCopyPad 仅统计实际 GM 数据，不计本地 padding。支持已明确描述的 ND→NZ、NZ→ND 和 ROW_MAJOR Fixpipe；GM→UB/NZ→GM 的多指令 lowering 提供各段 GM 偏移。LOAD_DATA、本地计算、分配和 HardEvent 不更新 L2。

以下输入明确报包含 event id 的错误：无法定位的隐藏 GM 搬运、未声明物理 slot、未知布局、未组合的嵌套切片、当前 DSL 不支持正确 extent 的 stepped slice、未支持的缓存控制/原子操作、多矩阵 Fixpipe、无法定位有效 GM extent 的 Fixpipe padding，以及超有效容量的原子 transfer/canonical 块。规则 stride 使用上述显式步长或 DMA 几何表达。每次评估的 canonical 子访问展开上限为 1,000,000，超过时拒绝，避免无界内存展开。

**9. 在线事件调度与耗时语义（2026-09-14）**

SDCM 分为准备阶段和一次按时间推进的调度，不再执行无命中收益的完整调度，也不回放固定概率。

1. 准备阶段沿 ExecutionPlan 展开事件、下沉 API，保留依赖图和 GM 物理访问。静态 costmodel 结果与下沉指令按语义 key 复用；此阶段没有模拟开始/结束时间，也不更新缓存历史。
2. barrier、状态同步、channel push 保留依赖前沿；WAR 保留不同资源上的未消费读者。不能依赖尚未计算的 max-end 选择单一前置事件。push 之后的事件不加入该 push 的生产者边界。
3. 对完整物理范围进行 canonical 分块并确定 gcd-v1 的单位。这仍是准备步骤；地址几何和概率公式不变，保留默认 1,000,000 条访问展开保护上限。
4. 使用后继邻接表、未满足依赖计数和 `(earliest_start, event_id)` 最小堆调度。事件出队时所有前置事件已确定结束时间；同资源事件已通过资源依赖串行化。候选事件不会更新缓存。
5. 在 `EventEvaluator._schedule_event()` 的 `_before_event_duration()` 钩子处，按 transfer_index 对当前事件各条搬运计算命中率并写入 event，然后计算最终 duration/end，释放后继。历史跨核共享，计算与更新顺序是实际在线开始顺序。
6. 已下沉的 CCE 指令直接按概率重新计算耗时；普通 COPY 复用已绑定的 TileOp。非 GM 读复用准备结果。最终 trace 按调度顺序记录，时间单调不减。启动开销沿用原 pipeline，只添加一次。

读搬运仍使用 `T = h*T_L2→dst + (1-h)*T_GM→dst`，参数、带宽曲线、原启动开销均未修改。写更新历史但不享受读命中收益。保留开始时原子访问、write allocate 的近似：同一分组先查询全部子块再更新，不模拟 MSHR 或 fill 完成。它是在线 SDCM 访问模型，不是逐硬件请求的缓存填充仿真。

默认 off 路径继续使用原 streaming evaluator；SDCM 使用独立 `SDCMEventEvaluator`，强制全核评估并关闭 critical-core/subtask-profile 加速。SDCM 不与旧 local cache occupancy 调度组合，显式请求该组合会报错。统计独立于 trace 开关。

SDCM 摘要改为 `order_model="online_start_v1"`、`passes=1`、`fill_model="atomic_at_start"`。不再输出失去意义的 `order_changed_count`。运行时 profile 保留准备循环 `execution_loop_s`、地址分块和初始化 `l2_prepare_history_s`、在线耗时调度 `l2_online_schedule_s`、事件与去重依赖边数。准备阶段仍包含静态成本计算，不能将其误读成纯建边时间。

**10. 输出契约**

- `OperatorResult.l2_access_rate` → 服务 `l2_hit_rate`，定义为 `read_hit_bytes/read_access_bytes`；无读时为 0。
- `OperatorResult.l2_statistics` 保存 read/write access bytes 和 read/write hit bytes；`to_dict()` 另提供 read miss bytes 与读命中率。
- `tuning_result["l2_cache"]`（服务 `tiling_info`）包含版本、参数、GCD `unit_bytes`、transfer/canonical 数量、顺序模型、执行模式及全部统计；diagnostics 的 `l2_cache.runs` 保存每次评估摘要。
- 逐事件 trace 的 `l2_cache` 列表包含 transfer_index、方向、概率、访问/命中/未命中字节。关闭 trace 仍输出聚合统计。
- `append_result` 先加原始字节再重算比例；配置与模型记录保存在 runs 列表，不经通用数字相加逻辑。逻辑 `data_transfer` 保持原值，不再次乘核数。
- 默认 off：`l2_statistics is None` 且无 SDCM 摘要；开启空流：摘要 `status="no_accesses"`。

**11. 原始迁移验证记录（2026-09-11，两次评估版本）**

验证环境：`python`。结果目录：`<external-test-results>/l2-sdcm-migration-20260911`。

SDCM 专项目前 **60 项通过**：迁入来源 20 个用例（旧 Section/L1/FIFO 帮助代码仅保留为测试 oracle），其中 SDCM 调用逐项对比迁移算法；另含 80 个固定 seed 的随机分组流，共 6378 次分组访问；最大概率误差与最大读字节加权命中率误差均为 **0**，绝对误差阈值为 `1e-12`（关闭 pytest 默认相对容差）。覆盖重复 key、大小差异、部分命中、写污染、分组、空流、stride/padding、跨核共享、转置视图、workspace slot、scalar GM/valid_shape、多 transfer、几何回放校验、概率 memo 隔离、冷启动、trace/fast 开关、资源耗时、组合统计和服务入口。

集成用例包含连续 COPY、显式 GM→L1→MMAD GEMM、FA 两种布局及 QK/P 尾块生产消费范围检查。FA 保留既有向量计算和搬运链。硬件重新采集、参数拟合及迁移后硬件准确率测量不属于本次完成前提；第 5 节的历史测量不能视作新 MIR 后端的精度结果。

受影响回归：**1615 passed、12 failed、3 skipped**，覆盖架构、TileOp、evaluation、DSL/MIR、pipeline、全部 API、工程算子与现有 TileOp ST。新增实现引入的 schema 默认值与无 shape Pipe 的 `raw_shape` 兼容问题已修复并复测。12 个剩余失败在隔离的目标 HEAD 副本上全部复现，且失败信息完全相同（`baseline-comparison.json`）：

| 既有失败类别 | 数量 |
|---|---:|
| 910B1 外部校准输入与 YAML 拟合结果不一致 | 1 |
| 910B1 LOAD_DATA 的旧启动/服务率断言 | 2 |
| 910B1 UB→UB 硬件基线逐项与 MAPE 门限 | 7 |
| FA component 的既有 LOAD_DATA 硬件门限 | 1 |
| 工作区遗留的无 operator.py 目录触发结构检查 | 1 |

3 个跳过项来自现有 PyPTO 依赖、系统 Python 缺少 YAML 的文档检查，以及目标分支未保留的 classic 后端。另运行 `n=3, s1=4, s2=2560, d=64` 的三 KV 块、跨 head FA，两种布局均完成两次评估；模拟摘要保存在 `fa-integration.json`。

验证命令：

```bash
python -m pytest -q \
  tests/ut/core/arch tests/ut/core/backend/tile_op_costmodel \
  tests/ut/core/backend/evaluation tests/ut/core/frontend/dsl \
  tests/ut/core/frontend/ir/mir tests/ut/core/pipeline tests/ut/api \
  tests/ut/ops/engineering_model tests/st/tile_op_accuracy
```

可核对的结果：专项测试 XML（外部归档 `l2-sdcm-migration-20260911/sdcm-tests.xml`）、完整回归 XML（外部归档 `l2-sdcm-migration-20260911/final-affected-tests.xml`）、来源算法对照（外部归档 `l2-sdcm-migration-20260911/algorithm-comparison.json`）、基线失败对照（外部归档 `l2-sdcm-migration-20260911/baseline-comparison.json`）、FA 集成摘要（外部归档 `l2-sdcm-migration-20260911/fa-integration.json`）。

**12. 在线调度验证（2026-09-14）**

本次将默认 SDCM 路径切换为准备依赖图后按开始时间在线调度。回归 **267 passed、1 skipped**（既有 classic backend 跳过），其中包含原有 SDCM/独立参考算法测试和 17 个新增在线测试。覆盖时间倒退导致的未来缓存、命中加速后的访问顺序变化、缓存污染、barrier 多资源前沿、push 后事件排除、所有独立消费者根等待输入边界、WAR 多资源读者、逐指令不同概率，以及复用下沉结果与常规 costmodel 的数值一致性。

六组 FA 均验证：关闭 L2 的 latency 不变；事件工作量、逐事件搬运字节数不变；在线 trace 的开始时间单调不减；只有 MTE2 的逐事件耗时发生变化。small/d64/full/tail_q 的整算子结果与旧版一致，long 与 batch 的关键路径随在线访问顺序改变。全局命中率接近相同不代表每条搬运的命中率相同。

| 用例 | 两次评估时间 s | 在线时间 s | 原峰值 MiB | 在线峰值 MiB |
|---|---:|---:|---:|---:|
| small | 1.80 | 1.50 | 40.7 | 44.1 |
| d64 | 11.80 | 8.33 | 117.3 | 156.7 |
| full | 37.78 | 28.20 | 321.9 | 465.0 |
| long | 77.50 | 54.02 | 592.1 | 890.4 |
| tail_q | 3.89 | 2.89 | 59.1 | 69.3 |
| batch | 33.83 | 22.85 | 254.3 | 393.8 |

这些是同机独立进程的单次观测，不是重复统计的性能门限。wall time 包含算子创建和 run，排除 trace 序列化；RSS 包含解释器。long 新旧两边都仅在实验脚本中将访问展开上限提高至 3,000,000，默认实现仍保留 1,000,000 的保护限制。没有重采 NPU 或拟合参数。

验证报告（外部归档 `l2-online-20260914/report.md`）、回归 XML（外部归档 `l2-online-20260914/regression.xml`）、完整数据（外部归档 `l2-online-20260914/report.json`）。冻结的运行时代码、SHA256、复现脚本和新旧逐项数据均保存在同一结果目录。

以上历史验证归档不随仓库分发；它们用于说明迁移来源，不作为运行依赖。HiVM GM 地址契约与当前限制见 [HiVM 地址与共享状态](../reference/hivm_address_and_shared_state.md)。
