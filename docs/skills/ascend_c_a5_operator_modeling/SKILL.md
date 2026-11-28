---
name: ascend_c_a5_operator_modeling
description: 在 TileSim 中建立、审计和修复 A5/Ascend 950 算子工程性能模型。用于源码可达分支建模、VF 工作量与编译边界核对、placeholder 覆盖审计和预测偏差分析；按任务范围与可用证据实现 DSL、Wrapper、测试及性能对比。
---

# 构建 TileSim 算子性能仿真模型

## 目标

以用户指定或按下文规则定位的源码中的 host tiling 和目标架构 kernel 为事实来源，在任务约定范围内建立可解释、可运行的工程性能模型。模型必须表达计算、搬运、同步、资源映射和可计时事件；不得把尚未验证的硬件行为或实测性能写成事实。

先区分固定 case 建模、通用分支实现、已有模型审计和性能校准。下文“全分支”均指本次声明支持的范围；固定 shape 任务不自动扩展为整个算子族，也不覆盖同名通用模型。源码模型不以编译器或设备可用为前提；编译对齐、数值验证和硬件精度分别按实际证据验收。

开始建模前，读取 [建模检查清单](references/modeling_checklist.md) 的仓库地图、分支表和本次涉及的检查项。凡涉及 Vector/VF 建模、公开 Vector API 展开或预测精度，必须先读取 [VF 语义与编译边界验收](references/vf_semantic_alignment.md)，建立工作量账本后再写 DSL。

## VF 建模的四项验收

1. **工作量完整**：逐阶段列出分块/尾块、归约层级、dtype 转换、逐核行数、每次调用处理量和动态调用次数；核对公式与实际数据流，不能只检查 mnemonic 是否存在。
2. **编译边界有证据**：源码 API/helper 边界不等于机器码 VF 边界。建立源码调用到编译后 VF 的多对多映射，核对融合、保留的存储、消除的重读、屏障和寄存器依赖。没有编译证据可以继续完成源码模型，但必须标为 `source-only`，不能宣称编译对齐。
3. **后端覆盖可审计**：以本次实际加载的 VFSim 包、Catalog、operand form 和真实运行验证能力。已支持计算不能用 copy 或描述性 placeholder 代替；VF 外 Vector 指令同样计入覆盖。确认后端缺失的工作保留 placeholder 与覆盖诊断，仿真继续运行；局部 cycles 不得作为完整 Vector 精度结论。
4. **性能对比可复现**：开展修复前后对比时冻结源码、VFSim 版本、case、目标配置与指标口径，分别报告成对精度、新增可预测、失败与退化。用户指定历史报告为 before 时保留原值和版本差异，不能冒称同版本消融实验；无独立参考不计算准确率。禁止用启动开销固定扣减或改参考值掩盖结构差异。

四项验收的证据模板、反例与测试方法见 [VF 验收流程](references/vf_semantic_alignment.md)。语法合法、lowering 成功、`mainline` 和正 latency 都不能替代这些验收。

## Loop engineering 闭环

把算子建模视为反复收敛的工程循环，而不是一次性交付：

```text
固定证据与 case
  -> 建立分支契约
  -> 实现最小可运行模型
  -> L0-L6 分层验证
  -> 定位首个主导偏差
  -> 提出可证伪假设并做最小修正
  -> 回归全部已覆盖分支
  -> 更新证据、限制和下一轮目标
  -> 重复
```

每轮记录 `baseline`、`hypothesis`、`change`、`expected_delta`、`observed_delta`、`decision`。一次只优化一个主导偏差；保留上一轮 trace 和指标，确保变化能归因。先对齐输入、分支、任务拓扑、指令阶段和内存路径，再校准 overlap、cycles 和 latency。若低层级仍不一致，不通过调整带宽、固定耗时或 golden 值掩盖问题。

## 核心约束

1. 优先使用用户给出的或本会话已确认的源码地址与 revision，不重复请求确认；未提供时，在本地与官方远程候选仓（如 `ops-transformer`、`ops-nn`、`ops-math`、`ops-cv`）中搜索目标算子。有多个无法消歧的候选时再向用户确认；除非用户明确要求，不主动更新或改写源码仓。
2. 以 host tiling 的校验、tiling key 生成和 kernel 入口分派共同判定分支是否可达。不要把源码中存在但当前 host 路径无法选中的模板当作已支持分支。
3. 先完成分支矩阵，再写代码。矩阵必须覆盖输入条件、目标架构、tiling key、kernel/template、数据流差异、DSL 符号和测试 case。
4. 覆盖每个可达的计算分支。可以在 Wrapper 中归一化等价 layout，但必须分别校验公开输入语义，并用测试证明归一化没有丢失分支行为。
5. 保持算子命名通用。架构目录内使用 `dsl.py`、`operator.py`、`tiling.py`，公共函数使用 `<op>` 等名称；仅当实现本身不可共享时才添加硬件后缀。通过架构配置、静态符号或内部分派表达硬件差异。
6. 先列出可达 kernel 中的 Ascend C API 调用，再逐项确认 `DSL -> MIR -> TileOpCode -> ASCEND_C_API A5 handler` 或 `Reg::/MicroAPI -> VF VInst` 的完整映射，最后使用对应 DSL。缺失支撑时明确报错或记录限制，不得靠相似名称猜测、静默落入 generic costmodel、使用任意常数耗时或伪造实测参数。
7. 没有硬件实测时，只声称完成结构和模型内一致性验证。把 latency、Chrome trace 和单调性结果标为 TileSim 预测，不作为硬件精度结论。
8. 把设备总容量、kernel 启动核心和实际执行主计算的核心分开记录。不得用测试中的最小 `OperatorInput` 核数冒充硬件规格，也不得从 YAML 最大核数推断实际 blockDim。
9. 对比 TileSim 与 CAModel/实测时保持两端数据独立。严格断言失败是有效验证结果；不得为了通过测试而改写实测 golden、混用统计口径或把缺失字段填成 TileSim 数值。
10. 把每次偏差归属到 DSL 数据流、Wrapper/分支、架构配置、costmodel、scheduler 或 trace 表达层；只修改有证据指向的层。
11. `T.QueuePipe`/`T.BroadcastPipe` 的 `push/pop` 只表达跨 task 依赖 token，不搬运或携带数据。跨 task 数据通过 pipe 定义处声明的 workspace tensor，并在 task 内用 `pipe[...]` 表达共享存储；真实搬运由 `T.copy` 或具备对应内存流水 costmodel 的 TileOp 表达。
12. 不得遗漏 task 间依赖。对所有跨 task 的 RAW、WAR、WAW、共享 workspace tensor 和最终输出覆盖逐条建立 `push/pop`；同一 task 实例对同一 pipe 最多直接执行一次 `push` 和一次 `pop`，不得把重复 channel 访问放进 `T.serial` 或运行时条件分支。

## 工作流

### 1. 固定分析基线

记录以下信息：

- 算子公开名称、目标架构和用户指定的分支或提交。
- TileSim 工作树和已确认源码工作树的绝对路径。
- 已确认源码仓当前 branch、commit SHA 和工作树状态。
- 目标架构在 TileSim 中的配置文件、`spec_name`、CUBE/VEC 数量、频率、存储和带宽配置。
- 可用的硬件实测、CAModel、msprof、参考 trace、case 元数据和逐核指令统计；没有则明确写“无实测基线”。
- 设备容量、case 启动核心、实际主计算核心及各自证据。
- 当前迭代的固定输入、分支、预期变化指标和产物路径。

用户未要求更新时，不要为了获取新版本而自动执行 `git pull`、切换分支或覆盖本地修改。若用户提供了分析文档或会话结论，把它作为线索，并重新用当前源码验证。

配置必须按 SoC/arch 身份核对，而不是按熟悉的文件名猜测。至少比对 `spec_name`、SoC 标签、CUBE/VEC 容量、频率、带宽表覆盖范围和 CAModel case；若这些字段冲突，先记录配置缺口，不继续做 latency 校准。

### 2. 从已确认源码仓还原可达分支

按以下顺序读取目标算子：

1. README、API/graph 定义、infer shape 和 dtype 约束。
2. `op_host` 的参数校验、tiling 注册、tiling key 生成和 workspace/blockDim 计算。
3. `op_kernel` 入口的 tiling key 分派与目标架构目录。
4. CUBE、Vector、MTE、同步等 service/module 的实际循环和 tile 大小。
5. host UT、kernel test、pytest 参数集和 golden，用于补充边界值与典型 shape。

沿“公开参数 → host guard → tiling key → kernel 入口 → 目标架构实现”逐级保留证据。区分三类结果：

- `reachable`：当前 host 路径可生成并进入目标 kernel。
- `rejected`：host 明确拒绝，Wrapper 也应拒绝。
- `unreachable`：源码有实现，但当前 host tiling 不会选择；测试应证明不误接入，除非用户要求扩展 host 支持。

按数据流而不是仅按宏名称划分分支。对 shape 条件的笛卡尔积进行合并时，只有计算阶段、搬运量、调度拓扑和输出语义均等价才能共用 DSL 路径。

### 3. 建立分支契约

在修改 TileSim 前形成分支矩阵，并逐项回答：

- 哪些 dtype、layout、attention/mode、可选输出和退化输入合法？
- 哪些 shape 阈值改变数据块数、跨核切分与结果合并、核数、流水或算法？
- 每个分支包含哪些 CUBE、Vector/VF、copy/fixpipe 和同步阶段？
- BMM/MMAD 和 VF 是一个高层阶段还是会按 tile、lane 或源函数动态展开？
- tile/task 数量如何由 shape 推导？
- 连续与分页存储、前缀和累计长度如何归一化？
- 单数据块/多数据块、初始化块/循环主体块/收尾块、预取、跨数据块状态更新、双缓冲/多缓冲、可选输出和退化路径如何处理？

在具体 SparseFlashAttention 示例中，Split-G 归入“跨核切分与结果合并”，`next` 归入“预取下一数据块”，`update` 归入“跨数据块状态更新”。

为每行分配稳定的 `branch_id`，并绑定至少一个正向 case；为每条拒绝或不可达规则绑定负向 case。实现完成后逐行勾选 DSL、Wrapper 和 E2E 覆盖，不允许只覆盖“主分支”。

### 4. 检查目标架构和后端能力

读取 `core/config/arc_config/<arch>/`，再检查相关 bandwidth、TileOp costmodel、mapping 和 VF 后端。确认：

- 架构别名与 `spec_name` 一致。
- task 使用 AIC、AIV 还是 MIX，以及每个 CV group 的 AIV lane 数。
- 所需内存层级和搬运路径均有后端语义。
- 所需计算指令能 lowering 并有对应 costmodel。

当目标为 A5/Ascend 950 时，搜索当前 checkout 中标识为 A5/Arch35 且与目标 SoC 匹配的配置。不要把历史示例的 `950PR_9599` 默认用于其他 SoC，也不要在模型代码里写死 `A5_ARCH35` 这类历史别名。执行以下额外要求：

- 先按下文映射规则区分公开 Tensor API 与源码直接实现的 Reg/MicroAPI VF。默认复用已覆盖公开 API 的 `T.compute.<api>`；显式 VF 使用稳定 `vf_id`。最终还要核对 API handler 生成的 VF 分组，不能把源码 API 数或 `vf_id` 数当作动态 VF 调用数。编译融合的处理见下文例外。
- VF 只能位于 AIV 或 MIX task；寄存器必须使用 `T.alloc.reg`。VF 内使用 `T.vinst.*`、`T.membar` 和结构化 `T.serial`；允许 lowering 能求值的编译期条件分支，不允许运行期条件伪装成静态分支。不得使用 `T.copy`、`T.compute.*` 或 Python `range`。
- 按源码保留 loop/tail、dtype、LoadDist/StoreDist、reduce/rstd 和特殊同步语义，不要把源码中的融合 VF 拆成多个高层 API，也不要用近似 compute 或常数 TileOp 替代它。
- 先验证当前 VFSim 的原生支持，不能沿用旧 placeholder 的 `reason` 判断能力。确认不支持后用 `vplaceholder` 记录 `source_op`、`source_api`、`reason`，但必需计算/同步缺失时不得输出完整性能结论；应保留覆盖诊断，不因 placeholder 报错。未知非 placeholder 指令必须在 lowering 阶段失败。
- 排序需同时检查 TileSim 的 VF 外模型，不能仅因 VFSim Catalog 缺少 VBS32/VMS4V2 就保留排序 placeholder。MoE 的交错 key/index 队列使用 VF 外的 `T.compute.sort_pairs` / `merge_pairs`；其他 Sort API 按实际算法与数据布局选择。核对目标配置的 `external_sort`、repeat、归并树和 UB 依赖，不额外收取 VF 开销。详见 [排序处理规则](references/vf_semantic_alignment.md#31-vf-外排序的处理)。
- 确认每个 `with T.vf` lowering 为单个 `ts.vf`/`VfSegment`，外部 effects 只有 UB live-in/live-out、没有内部 REG，并产生 `VfInstOp`/`VfLoopOp` 交给外部 `vfsimulator`。
- 确认每个 subtask 的局部 DAG 无环；有输入搬运、Vector 计算和写回的路径保留 `MTE2 -> VF/VEC -> MTE3` 依赖，其他路径按源码审计，不虚构不存在的阶段。
- 结构单测可用确定性的 vfsimulator adapter stub 验证 lowering 和 adapter；任何 VF 性能、CAModel 或实测对比必须使用真实 `vfsimulator`，确认 `costmodel.model=mainline` 且未触发 fallback。
- 为每个 placeholder 保留源指令名，同时统计静态节点数和动态次数、缺失的数据流与受影响分支。没有可信周期模型就标明影响未知，不编造低估量；`mainline` 不证明完整覆盖。VF 外 Vector 工作也必须进入这份清单。

#### Ascend C API 到 DSL TileOp 的映射门禁

在把已确认的 CANN kernel 改写为 DSL 前，为每个可达分支建立 Ascend C 调用清单。必须解析命名空间、模板参数、dtype、输入输出内存位置、overload、循环和调用到的 helper；不能只按函数短名做字符串替换。按下列规则逐项分类：

1. 源码直接调用公开 Ascend C Tensor API，且 TileSim 已有完整前后端链路：使用对应的 `T.compute.<api>`。逐项打开并核对 `core/frontend/dsl/language.py`、`core/frontend/ir/mir/op_defs.py`、`core/common/tile_op_enum.py`、`core/backend/tile_op_costmodel/ascend_c_api/<api>.py` 及 registry import，确认最终按 `(TileOpCode, TileOpType.ASCEND_C_API, ArchFamily.A5, version)` 命中目标 handler；把影响 overload 的参数原样传入 DSL attrs。
2. 源码调用 operator-local/helper 封装：先展开 helper。源码模型默认按控制流、循环和顺序发出已有 API TileOp；不要因为 helper 名称像 API 就映射为一个近似 TileOp。进入编译对齐验收时，继续核对这些 TileOp 的独立 VF 是否符合实际机器码，按下述例外处理跨 API 融合。
3. 源码进入 `__VEC_SCOPE__`/`__simd_vf__`，或使用 `RegTensor`、`MaskReg`、`Reg::`/`AscendC::MicroAPI`：这是 VF 内部实现，不映射为公开 `T.compute` TileOp。使用 `with T.vf` 和 `T.vinst.*`，并按 [A5 MicroAPI Mapping](../a5_microapi_mapping/SKILL.md) 展开 helper、LoadDist/StoreDist、mask 和末级指令。
4. 源码中的队列、buffer 生命周期、task 同步和普通索引/赋值不是同名计算 API：分别用 task、storage、pipe/token 或控制依赖表达，不虚构 TileOp。
5. 若公开 Ascend C API 缺 DSL/MIR/TileOpCode/A5 handler，先按 [Ascend C API TileOp Costmodel](../ascend_c_api_tileop_costmodel/SKILL.md) 补齐链路。只有用户明确允许临时代替时才可使用其他 TileOp，并在映射表、模型说明和交付总结中标为 `substitute`，说明语义/周期差异；不得把 fallback 结果标成精确映射。

每个源码调用至少记录：`source location`、完整 API 名、overload/template 参数、DSL 调用、MIR op、`TileOpCode`、suite/type、A5 handler/version、映射状态（`exact`/`expanded`/`vf`/`semantic`/`substitute`/`unsupported`）及独立的预测支持状态（`supported`/`partial`/`unsupported`）和证据。`docs/reference/tileop_costmodel_coverage.md` 只能用于发现候选；最终结论必须由当前代码中的 DSL/MIR/enum/registry/handler 和目标架构源码共同确认。

被引用的映射文档可能包含旧版本的 placeholder 或“mask 仅元数据”建议。本流程中，以当前包实跑及目标编译证据为准：有实际 PLT/PSET 等指令就核对其操作与依赖，原生支持的行为不沿用旧占位规则。

已覆盖的 A5 vector API 由现有 handler 按 dtype、overload、count/tail 等参数展开 Reg API/VF 模板，转换成后端 `VfSegmentEntity` 后交给 VFSim；这不是自动编译任意 Ascend C 源码。默认无需在算子 DSL 中重复手写该 API 的 VF。搬运和 Cube API 按各自 handler 求值，不要求经过 VFSim；显式 `T.vf` 仍直接走 VF 路径，不会因切换 suite 而变成高层 API 调用。

**编译对齐例外**：若目标二进制证明相邻 API 融合、寄存器转发或不同 VF 划分，而独立 handler 无法表达，可实现有明确 dtype/tiling/编译配置适用范围的组合 VF。保留源码 API 映射、编译后指令证据和原有路径，避免重复计费；只删除已证实消除的重读，保留真实存储和内部屏障。不能仅拼接独立 VF、按 API 名或 `PIPE_V` 推断融合，更不能将一个 case 的分组推广到其他分支。公共 handler 的改动需覆盖其所有受影响调用方。

使用 Ascend C API TileOp 的 EngineeringOperator 必须选择 `CostModelSuite.ASCEND_C_API`。允许设置 generic fallback 以承载确实不是 Ascend C API 的 `gemm`、普通 `copy` 等 TileOp，但测试必须检查 `result._diagnostics["costmodel"]` 的 `fallbacks`、`placeholders` 和 `status`（随当前接口核对）：所有标为 `exact` 或 `expanded` 的 Ascend C API 都不得落入 fallback。

### 5. 实现 DSL functional model

在 `ops/eng/<op>/a5/dsl.py` 中实现数据流：

- 用静态 shape 符号选择分支，避免把 Wrapper 的 Python 运行时判断泄漏到 DSL lowering。
- 用 `T.task` 和 `grid` 表达任务与分核，用 `T.serial` 表达 task 内串行 tile 循环。
- 用 `T.alloc.l1/l0a/l0b/l0c/ub` 表达局部存储。
- 源码明确调用且已建模的 `DataCopy`、`DataCopyPad`、`Fixpipe`、`LoadData` 等 Ascend C API，使用各自的 `T.compute.<api>` 以进入正确 handler；只有源码表达普通数据移动、没有对应公开 API 调用，或该事件明确采用 generic costmodel 时才使用 `T.copy`。两者都不表达 task 间依赖；CUBE、其他公开 Ascend C API 和非 VF 计算同样按已确认映射使用对应 TileOp。
- 按源码的真实缓冲定义数据 pipe。分别记录存储层级、每槽分配的 shape/dtype、尾块的有效范围、共享该缓冲的核或 lane，以及缓冲深度。例如 GM 搬入 L1 后供两个计算阶段复用，应各自读取同一份 L1 数据。
- `push/pop` 同步同一块数据的生产和消费。一个读者用 `T.QueuePipe`，多个读者共用一份数据用 `T.BroadcastPipe(fanout=n)`，每个读者显式指定不同的 `consumer`，即使它们在同一 AIC 上执行。多个任务分片写出一份数据时设 `producers=m`，用实际写切片覆盖有效范围；m、n 都不表示缓冲深度。不要用没有对应数据缓冲的完成计数 pipe 补偿遗漏的读写。
- 从数据流反向审计依赖：每个跨 task 读、覆盖写、共享 workspace tensor 和最终输出 WAW 都必须有匹配 token；终止 writer 没有消费者时不得制造悬空 token。
- 同一 task 实例对同一 pipe 最多一次 `push`、最多一次 `pop`，并直接位于 task 层。状态转换 task 可以 pop 一次旧 token 再 push 一次新 token；若 task 内循环需要多个 token，调整 task grid/token 域以匹配源逻辑 tile，不得在 `T.serial` 或运行时 `if` 中重复 channel 访问。
- 原生 kernel 用固定槽时，设置 `fixed_slots=True`。同一 token 的所有生产者用 `push(token=t, slot=s)` 指定同一槽，首次写入前取得该槽。消费者独立 `pop` 后从 token 继承槽号，通过 `pipe[...]` 读有效范围。`capacity` 限制绑定范围内存活的 token 数。默认按就绪顺序取得空槽；仅当原生循环要求同槽按整数 token 升序复用时，设置 `ordered_tokens=True`。用实际事件核对各组的槽号、有效字节和时间，确认最后一个读者结束后才复用整槽。
- 禁止使用 `push(value=...)`、把 `pop(...)` 赋值给数据变量，或用隐式物化代替显式 copy。同步 token 与 memory event 必须分别可见。
- 详细模式、A5 FIXPIPE/GM workspace 示例和测试断言见[建模检查清单的 Data Movement And Synchronization](references/modeling_checklist.md#数据搬运和同步)。
- 为单/多数据块、初始化/循环主体/收尾块、跨核切分与合并、预取、状态更新、双缓冲/多缓冲、可选输出和退化路径保留正确的任务数、流量和依赖。
- 对无需进入主流水的空输入使用语义明确的退化 DSL，例如只初始化输出；不要让非法的零维缓冲进入正常 kernel。

优先抽取各分支共用的 task 和缓冲定义，但不要为了减少代码而合并性能行为不同的路径。

### 6. 实现 EngineeringOperator Wrapper

在 `ops/eng/<op>/a5/operator.py` 或算子所属目录中实现 Wrapper：

- 采用 `ops/eng/<op>/<arch>/` 布局，将 DSL、Wrapper 和 tiling 放在同一架构目录，并提供包导出。通用单实现算子在架构 Wrapper 注册 `OpType` 与 `BackendType.ENG`；多实现算子仅在 `ops/eng/<op>/operator.py` 注册架构分发入口，各架构实现不重复注册。用户提供的固定 shape 自定义工程优先使用显式入口，不覆盖同名通用 OpType。
- 同时解析测试用的 `input_dict` 和框架传入的 formal shapes/dtypes/attrs。
- 精确实现已确认源码仓的合法域、拒绝域和不可达条件。
- 把 BSND/TND、连续/分页等公开布局归一化为 DSL 所需的稳定形状，同时保留 batch 长度、累计长度和输出 shape 语义。
- 在 `_dynamic_shape_assign()` 中生成 tile 数、分支 flag、dtype、缩放值和容量等编译期符号。
- 通过 `operator_dsl` 选择正常、退化或真正不同的 DSL 入口。
- 通过 `core_mapping` 把 task index 映射到 CV group 和 AIV lane；映射必须随 shape 和可用 core 数稳定变化。

不要把目标硬件名称写入通用类名、文件名或函数名。架构特有的约束可以写入校验信息和内部注释。

### 7. 编写分层测试

在 `tests/ut/ops/engineering_model/test_<op>_functional.py` 中至少覆盖：

1. 分支矩阵：每个 `reachable` 分支的动态符号和归一化结果。
2. 拒绝矩阵：每个 `rejected`/`unreachable` 条件的明确异常。
3. Formal API：至少覆盖一个 formal shapes/dtypes/attrs case，不只测 `input_dict`。
4. MIR/图结构：task 数量、task 名、channel producer/fanout、依赖和 core mapping；从共享 workspace tensor、跨 task 读写和输出覆盖反向断言 RAW/WAR/WAW 依赖无遗漏；对所有 channel 断言 `ts.channel_push` 没有数据输入、producer/consumer token 匹配，并检查每个 task 实例对同一 pipe 最多一个直接 `push` 和一个直接 `pop`，channel 访问不位于 `ForOp` 或运行时 `IfOp` 内，且真实内存路径由 copy/TileOp 事件覆盖。
5. 指令 lowering：关键 TileOp；A5 还要核对逐阶段工作量账本、动态 VF 调用数、operand dtype/方向、predicate、LoadDist/StoreDist、跨指令状态和边界。编译对齐路径使用独立二进制解码 fixture；只断言 `vf_id`/mnemonic 存在不足以验收。
6. E2E：所有可达计算分支均调用 `op.run()`，使用能保持该分支语义的最小 shape。
7. 退化与边界：空输入、单/多数据块、初始化/循环主体/收尾块、跨核切分与合并、预取、状态更新和可选输出中实际存在的项。
8. 入口：通用模型检查 registry 分派；独立自定义模型检查显式入口及不覆盖通用 OpType。
9. 迭代回归：当前主导偏差的定向断言，以及上一轮已对齐指标；若语义修复后个别误差变差，应如实报告并调查，不能撤销正确工作量来追平总时间。

没有实测基线时，按以下 L0-L6 层次断言：

- L0：输入、shape、dtype 和分支条件一致。
- L1：tiling mode/key、tile 大小、循环因子、blockDim/useCoreNum 和动态 tiling 符号一致。
- L2：task、CV group、AIV lane 和 active core 拓扑一致。
- L3：关键 op/VF 和分阶段指令数量可解释。
- L4：各内存路径的对外搬运量和内部各层读写/复用量可由 shape 公式复算。
- L5：RAW/WAR/WAW、resource 和 channel/sync 依赖存在且方向正确。
- L6 代理：latency 为正、架构标签正确、shape 增大时 latency/流量/指令数满足预期单调性。不要给出硬件误差百分比。

### 8. 用验证结果反向优化模型

有 CAModel、msprof 或实测时，固定同一 case，按 L0、L1、L2、L3、L4、L5、L6 的顺序比较。先处理最早出现的主导偏差：

先按[建模检查清单](references/modeling_checklist.md)的“数据采集子流程”建立结构化参考包，并明确各采集入口的产物：

- TileSim：从 `EngineeringOperator.run()` 结果、`write_tilesim_trace` 原始 events/summary 和 `write_chrome_trace` 时间线提取 task/core、op/VF、memory bytes、依赖、cycles 与 latency。
- CAModel：从 case 输出目录的配置/summary、逐核 `*_instr_exe.csv`、`instr_log.dump`、`popped_instr_log.dump` 和 trace 提取动态指令、引擎区间、单 VF cycles 与 kernel cycles；只使用本次实际生成的文件。
- `msprof`：采集整网/整进程的 host-device 时间线、kernel/task 列表、内存和可用性能计数，用于定位目标算子上下文。
- `msprof op`：在有测试环境时采集单算子硬件实测，得到该 case 的 kernel/task 时间线、总时延和可用逐核/性能计数，作为实测参考端。
- `msprof op simulator`：采集单算子模拟结果，得到 CAModel case、逐核指令/trace/summary 与 cycles；它属于模拟参考，不是硬件实测。

根据本次验证目标和可用环境选择采集入口，不强制同时采集硬件与 CAModel。已有可比参考可直接复用；没有编译器、模拟器或设备时完成源码及可用后端验证，将缺失证据标为未验证。各版本具体文件名可能不同，先记录命令、版本和实际产物清单，再建立字段映射。

- L0 输入或分支不同：修正 case、Wrapper、shape 归一化或 host-reachable 判断。
- L1 tiling 不同：修正 tiling mode/key、tile 大小、循环因子、blockDim/useCoreNum 或动态 tiling 符号。
- L2 核与任务拓扑不同：区分设备容量、launch cores 和 active compute cores，再修正 core mapping 或空闲核路径。
- L3 MMAD/VF/MTE 阶段不同：回到目标架构源码，按真实 tile、lane、源函数和动态调用次数展开；不要直接把 TileSim 高层 `copy` 数等同于 CAModel MTE 指令数。
- L4 路径或 bytes 不同：按 GM/L1/UB/L0A/L0B/L0C/FIXPIPE 重建真实内存路径，对比对外搬运与内部各层读写/复用量，删除虚假 workspace，并验证复用、尾块和物化点。
- L5 依赖或 overlap 不同：核对 prefetch、ping-pong/triple buffer、Set/Wait、CrossCore 和 RAW/WAR/WAW。区分资源发射与完成；MTE 需要分别建模 `issue_interval`、`completion_latency`、`max_outstanding` 和 fence，不能简单删除同资源依赖。
- L6 latency 不同：只有 L0-L5 足够对齐后，才校准频率、带宽、启动开销、VF cycles 和流水参数。

每轮只提交能解释预期变化的最小修正，然后重跑目标 case、全部可达分支 E2E 和受影响公共层回归。若指标反向变化，保留结果并否定或收窄假设，不通过同时改多个参数追平总时延。

VF 校准优先比较 cycles，避免混入时钟差异。先建立源码阶段到机器码 VF 的多对多映射，再按 core、函数地址和动态调用序号配对。核实 dump 字段是准备、入队、开始还是完成后才计算差值；入队到完成包含排队等待，不能直接当成纯执行时间。分别检查每个 VF、相邻 VF 准备重叠和 VEC 活动区间，不只比较总量。详细步骤见 [VF 语义与编译边界验收](references/vf_semantic_alignment.md)。

MTE/VEC 总工作时间按目标引擎事件区间的并集计算，去除同引擎并行重叠和完全空闲区间；MTE1/MTE2/MTE3 是可重叠流水计数，不能直接相加当作算子 latency。把 active-core 主流水、idle-core/prologue 和 kernel total 分开报告。

严格校准用例必须把 `tilesim_metrics` 与只读的 `reference_metrics` 分别构造并直接比较。字段不可比或实测缺失时标记 `N/A`，不要伪造等价关系。未对齐时允许测试失败，并在常规回归与严格校准命令中明确区分运行方式。

### 9. 输出典型分支 Chrome trace

从分支矩阵选择一个能同时经过主要 CUBE、Vector/VF、搬运和同步阶段的非退化分支。存在多数据块分支时通常优先选择它；若跨核切分与结果合并是关键独立路径，再在测试中覆盖，但只需按用户要求输出一个典型 trace。

运行模型后调用：

```python
from core.common.trace_export import write_chrome_trace

result = op.run()
trace_path = write_chrome_trace(
    result,
    "<OperatorName>",
    path="output/<OperatorName>/<branch_id>_trace.json",
)
```

验收产物优先显式写入 `output/<OperatorName>/<branch_id>_trace.json`，避免连续运行多个分支时覆盖默认的 `output/<OperatorName>/trace.json`。断言文件存在、顶层包含 `traceEvents`，并确认 metadata 的 latency/event count 与 `OperatorResult` 一致。Chrome trace 用于 Perfetto 或 Chrome tracing 可视化；机器分析需要内部事件时另用 `write_tilesim_trace`，不要混淆两种 schema。除非用户明确要求，不提交 `output/` 下的运行产物。

单数据块 trace 只能证明单数据块主链路；若多数据块会引入预取、状态更新、跨核切分与合并、多缓冲或不同同步，必须在测试或额外分析 trace 中覆盖，不能据单数据块结论声称全流程已对齐。

### 10. 验证与交付

先运行目标测试文件和 `tests/ut/ops/engineering_model/test_ops_structure.py`，再运行受影响的 DSL、MIR、VF、registry 和 trace 测试。若修改公共 IR、verifier、costmodel、TileOp 或枚举，扩大到对应单测、结构检查、TileOp coverage 检查和相关算子回归。

交付时报告：

- 已确认源码仓的基线路径、branch 和 commit。
- 目标硬件配置与架构别名。
- 支持的可达分支条件，以及明确拒绝/暂不支持的条件。
- DSL、Wrapper、测试和 trace 的路径。
- 实际运行的命令和结果。
- 每轮 loop 的假设、预期变化、实际变化、结论和剩余最大偏差。
- 无实测时的准确性边界、placeholder、缺失 costmodel 或 vfsimulator 依赖。

分别声明完成范围和证据等级，不用一个成功标签替代全部验证：`functional complete` 要求声明支持的全部分支有完整数据流、E2E 和相关测试，没有必需计算占位；`structurally validated` 要求同 case 的 L0-L5 有独立证据。Vector 路径另标 `source-only` 或 `compiled-aligned`；后者必须有编译后 VF 边界/指令证据及覆盖缺口清单。CAModel 验证标为 `simulator-validated`，只有硬件实测对比和独立回归阈值才能称为 `hardware calibrated`。

无法预测的可达分支标为 `unsupported`，只能声明其余分支的完成范围。没有编译环境或实测仍应完成可做的源码、功能和后端检查，明确缺口，不能把缺少证据变成额外审批流程。
