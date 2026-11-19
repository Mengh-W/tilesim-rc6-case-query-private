# 工程模型的小包搬运诊断

本功能查找搬运效率偏低的位置，并给出有依据的拼包候选。它不会自动改写计算程序，也不会把预测时延直接改成大包时延。

## 1. 小包怎么判断

统一计算：

`带宽比例 = 当前搬运带宽 / 标准参考搬运带宽`

比例 **严格小于 0.9** 时标记为小包，恰好 0.9 不标记。这里的“小包”是带宽效率标签；数据量本身不是额外的判定条件。

当前带宽仍由原来的硬件模型计算。统一入口是 `ConfiguredBandwidthPredictor.predict()`，因此常量、反幂饱和、分段、查表等现有 15 类带宽模型都经过相同判定。常量模型如果对大小包给出相同带宽，比例就是 1，不会仅因字节数少而被标记。

默认参考带宽来自同一个模型的 **每核 1 MiB 连续搬运**：burst=1、burst_len=1048576、两端 stride=0；保持搬运路径、核数、指令选择、L2 命中概率和带宽缩放不变。它是可复现实验基准，不等于芯片宣传的全局理论峰值，也不保证正好是某条非单调曲线的最大值。

可以在性能 YAML 的 bandwidth 层或路径/指令配置层设置 `small_packet_reference_bytes`，例如：

```yaml
bandwidth:
  small_packet_reference_bytes: 1048576
  paths:
    GM->UB:
      model: percore_inverse_power_saturation_v1
      # 保留原有拟合参数
      small_packet_reference_bytes: 2097152
```

该字段必须是正整数。实际带宽与参考带宽使用相同单位 B/us（参与核的聚合值）；记录的 bytes 则是当前事件每核的物理搬运量。参考请求缓存，避免每次重复计算。

## 2. 怎样寻找可拼包的 COPY

在 TS-MIR 经过地址绑定后、事件执行阶段检查真实区域及依赖。单看未经绑定的 MIR 形状，无法可靠判断循环展开后的写入位置。

候选组需满足：

- 同一子任务、同一搬运资源、同一路径、同一同步阶段。
- 每个成员已触发小包，且具有明确的读区间和写区间。
- 任意两个成员的写区间不重叠。
- 读取区间可以重叠。
- 成员之间没有直接或间接的数据、同步等依赖；还检查跨成员的读写冲突。
- 单纯的 RESOURCE 串行和 ISSUE 发射顺序不作为数据依赖；屏障、标志同步和硬件状态改变会隔开候选组。

复用调度器的区域重叠判断，包括 HIVM 的底层存储身份和物理依赖区间。不同 GM 指针名不代表绝对不别名；无法证明安全时不给拼包候选。不同子任务、不同模块不混组。

目前每组最多 16 个事件，最多保留 1024 个小包事件，并在 100000 个事件后停止继续做依赖诊断。报告通过 truncated_events 和 dependency_budget_exceeded 明确说明截断。候选搜索是有界的保守搜索，不是全局最优拼包算法；没有候选不等于所有实现都无法优化。字节数统计继续由原来的累计逻辑维护。

## 3. 候选不等于可以直接变成一条 DMA

无依赖、写入不重叠，是合并的必要条件。还需要检查布局和缓冲区：

1. 两端地址连续且布局兼容，可以考虑合并 COPY 或扩大 tile。
2. 读取相同数据，可以考虑只搬一次并复用，避免重复读取。
3. 小包分散，需要显式打包/拆包或硬件支持的搬运方式，并计入额外拷贝、同步、缓冲区空间及流水线影响。

检测阶段的候选组使用 opportunity_requires_layout_and_buffer_validation。分析模式另外在独立 MIR 副本上验证并合并相邻的、无掩码、静态一维 COPY：两端须分别位于相同存储中且区间连续，类型相同，没有中间操作，不扩大原有存储范围，也不需要额外打包空间。以原始 placement、ordering、硬件和完整执行选项重放候选，比较整个模块 kernel-body 耗时。原始 MIR 和正常预测结果不变。

不同分配、非连续布局、掩码及尚不支持的多维搬运仍只列为待验证机会，不假设存在 scatter/gather，不将参考带宽替换成候选时延。默认最多评估 12 个方案，可通过 options.small_packets.max_candidate_evaluations 设置；先比较全部可合并组，再按预算比较单组。保留原方案或已评估的最快方案，不宣称全局最优。

## 4. 结果在哪里看

- 旧 API：在 `extra_param.output` 中设置 `collect_small_packets: true`，即可让 `op_latency_predict()` 收集小包明细并生成优化提示。为 IR 请求同时指定 `output_dir` 时会写出注释文件。普通 query 只保留累计小包搬运量，不收集事件明细或生成瓶颈报告。
- 结构化数据：`tiling_info.small_packets`，底层 OperatorResult 对应 `tuning_result["small_packets"]`。
- 统一分析 API：`bottleneck_analysis={"bottleneck_types": ["small_packets"]}`。按模块完整重放，关闭 fast/critical-core/profile replay，结果进入 `analyses.small_packets.stages`。省略类型列表会运行全部已注册分析器，包括 load_balance 和 small_packets。
- 每阶段包含 records、batch_candidates、阈值、截断信息。事件 trace 关闭时，诊断与 hints 仍然可用。
- 多模块结果保留独立 stages，每项用从 0 开始的 mir_module_index 标识 MIR 模块；事件 ID 只在所属模块内有效。
- 导出统一瓶颈报告时，每阶段输出独立详情 JSON。has_better_strategy 与负载均衡语义一致：存在已仿真更快方案为 true，完成比较但无改善为 false，没有可重放方案为 null。optimization_description 对比基线与选中方案的 kernel-body 微秒数、节省微秒数及比例；无法比较时明确说明原因，不编造优化后性能。

TTIR/HIVM 原始行号通过 OpNode.loc → MirOp.loc → Event.source 传递。原始 IR 以插入 `// TileSim SMALL_PACKET` 注释的副本展示，内容保存在 annotated_ir；指定 output_dir 时另外写出 `原文件名.small_packets.annotated.mlir`，不覆盖原始文件。注释副本的行号会因插入注释而变化，报告位置始终指向未插入注释的原文件。

HIVM 行号在清理空行、注释及 SSA 区域重命名时保留。其他前端只要提供 MirOp.loc，就能复用来源提示；如还提供 module.attrs["source_ir"]（text、file、kind），就能生成带注释的原始 IR。缺失或无法可靠恢复的位置计入 unlocated_records，不虚构源码行号。

## 5. 调试用例

在项目根目录、激活 TileSim 的 Python 环境后执行：

```powershell
python -m examples.api.operator_api.ttir_examples.small_packets_example --output-dir .\small_packets_output
```

用例文件是 `examples/api/operator_api/ttir_examples/ttir_code/small_packets.ttir`。读取两个 8 元素 FP32 向量，求和后写回。它包含两次独立的 32 B 读取和一次依赖计算结果的 32 B 写回。

910B1、单 AIV 核的当前模型中：

- 第 10、11 行读取各为 32 B，带宽约为参考值的 3.49%。
- 第 13 行写回为 32 B，带宽约为参考值的 0.14%。
- 两次读取形成一个独立拼包候选组；写回不与读取拼组。
- 总搬运 96 B，其中小包搬运 96 B。
- 输出 prediction.json、optimization_hints.csv，以及带注释的原始 TTIR 副本。

这里两个输入是独立参数，示例不会假设它们在物理内存中相邻。候选用于指导布局调整和显式打包评估。

新增测试位于 `tests/ut/test_small_packets.py`：模型入口全覆盖、90% 边界、重叠读取、写入冲突、直接/间接依赖、同步边界、缺失来源、TTIR 全流程、HIVM 重复指令行号及多阶段隔离。


## 6. 与 causal_attention 相同的瓶颈分析输出

新增原生示例使用相同的 `result.bottleneck_analysis` 入口：

```powershell
python -m examples.api.bottleneck_analysis.small_packets
python -m examples.api.bottleneck_analysis.small_packets --output-dir .\small_packets_analysis
```

不指定目录时，返回完整的原生报告，详细数据位于 `analyses.small_packets.stages`。指定目录时，与负载均衡相同，返回摘要列表，每项只含五个字段：

```json
[
  {
    "type": "small_packets",
    "status": "batching_opportunity_found",
    "has_better_strategy": null,
    "optimization_description": "MIR module 0: Detected 3 small-packet events (<90% reference bandwidth); 1 independent batching candidates. ...",
    "details_file": "/persistent/output/bottleneck_analysis_1.json"
  }
]
```

详情文件根部直接包含 `mir_module_index`、`small_packet_event_count`、`small_packet_bytes`、`batch_candidate_count`、`records`、`batch_candidates`、`optimization_hints`、`source_file` 和 `annotated_ir`；没有 analyses/stages 包装。无源码映射的 DSL 不伪造 source_file 或行号。

`small_packet_event_count` 包括已截断的小包事件，`small_packet_bytes` 为完整仿真累计的小包物理字节数；`retained_small_packet_event_count` 和 `retained_small_packet_bytes` 是保留的明细范围。候选组只基于保留且完成检查的事件。

小包阶段状态：

| 状态 | 含义 |
|---|---|
| batching_opportunity_found | 检测到小包，并找到满足依赖/区间条件的拼包候选 |
| small_packets_detected | 检测到小包，但尚无已证明的拼包伙伴 |
| no_small_packets_detected | 完成当前范围分析，未触发阈值 |
| partial | 明细或依赖分析预算被截断 |
| not_applicable | 没有可用的完整仿真请求等 |

已重放的方案返回 improvement_found、below_improvement_threshold 或 no_improving_candidate；收益建议阈值与负载均衡默认一致，为 max(1e-6 us, 基线的 1%)。正收益即 has_better_strategy=true，即便低于建议阈值。partial 优先保留，另以 comparison_status 表示已完成的局部性能比较。

详情 JSON 在 optimization_description 后紧接 candidate_solution，其中 small_packet_locations 列出原始位置、可用的原始 IR 行、事件 ID、子任务、搬运路径及区域；merge_groups 给出可重放方案的原始行、事件 ID、合并后两端区间和替换方法。仅 selected_merge_group_ids 是最后选中方案，其余为备选。unverified_batch_candidates 是尚未证明布局和打包成本的依赖候选，不应直接应用。无可靠源映射时保留空位置，不能把 MIR 行号伪装成原始 IR 行号。

没有可重放方案时 has_better_strategy=null，candidate_solution.reason 说明原因；摘要与详情的 status 一致。两个独立 GM 指针的 TTIR 示例仍属于这种情况：不能仅凭指针名不同就把两次读取当作连续大包。

## 7. hanguang 实际脚本联调

已使用 hanguang PR #33 的脚本和本地合入后的仓库验证，无需修改 hanguang 的生产代码。合入提交为 `1d5abbee204a5aa545c005910e7b67484fd8db8b`；本地验证 HEAD 为 `64e022e2810c39eeffa606cca7f3e3facbc9c658`，包含该提交，且相关分析脚本和 worker/worker_client 与合入提交无差异。

在激活 TileSim Python 环境后配置以下变量，再执行原脚本：

```powershell
$env:PYTHONPATH = "D:\RemoteDev\hanguang\src"
$env:HANGUANG_TILESIM_ROOT = "D:\RemoteDev\tilesim"
$env:HANGUANG_TILESIM_PYTHON = (Get-Command python).Source
$env:HANGUANG_TILESIM_IR_ROOT = "D:\RemoteDev\tilesim\examples\api\operator_api\ttir_examples\ttir_code"
$env:HANGUANG_TILESIM_OUTPUT_DIR = "D:\RemoteDev\hanguang\logs\tilesim"
$env:PYTHONIOENCODING = "utf-8"

python D:\RemoteDev\hanguang\examples\analyze_performance.py --input D:\RemoteDev\tilesim\examples\api\bottleneck_analysis\hanguang_small_packets_request.json
```

上面的请求文件与原脚本的 `--input` 参数兼容，明确指定了真实 tilesim 引擎和小包 TTIR。IR_ROOT 必须指向实际文件目录。原脚本默认的另一份 MatMul 请求依赖调用方另外提供 matmul.ttir.mlir，不能拿缺失文件后返回的 Mock/fallback 结果当作小包功能验证。

原脚本默认执行全部已注册分析器，因此返回的 bottleneck_analysis 通常同时含 load_balance 和 small_packets；按 type 查找小包项，而不是固定取列表第一个元素。

hanguang 会在 worker 退出前，将每项详情分别复制到持久目录，并更新 details_file。小包详情中的 annotated_ir 内嵌了注释后的原始 IR，无需保留 worker 临时目录。TileSim 按公共接口传入的 source_path 将事件、拼包组及 hints 的位置映射回原始文件，不返回 worker 的 model.ttir/model.hivm.mlir 路径。

三类真实脚本回归位于 `tests/ut/test_small_packets_hanguang.py`，覆盖 TTIR、HIVM 和内置 DSL；检查真实引擎（is_mock=false）、小包统计、五字段摘要、独立详情文件、原始 IR 路径，以及 worker 退出后文件仍然可读：

```powershell
$env:HANGUANG_SOURCE_ROOT = "D:\RemoteDev\hanguang"
python -m pytest tests/ut/test_small_packets_hanguang.py -q
```

### 重放预算与失败处理

`options.small_packets` 支持 `max_candidate_evaluations`（默认 12）、`max_simulation_steps`（每次仿真默认 200000）和 `max_simulation_seconds`（每次仿真默认 60 秒）。原请求更严格的预算会被保留；普通性能预测不启用这些分析预算。时间限制为解释器检查点上的协作式限制，不能中断单个正在执行的原生调用。

基线超限返回 `budget_exceeded`，不输出未完成的耗时。候选超限停止后续重放；不支持的候选记录在 `candidate_failures` 中并继续检查其他候选。已完整验证的最好方案始终保留，`search.stop_reason` 单独记录停止原因。没有候选验证成功时，`has_better_strategy` 为 null，检测结果仍保留。内部非预期异常继续向上传播。

while 的 before/after 区域分别搜索 COPY 合并，禁止跨条件判断边界，合并 before 区域后同步修正 `before_count`。
