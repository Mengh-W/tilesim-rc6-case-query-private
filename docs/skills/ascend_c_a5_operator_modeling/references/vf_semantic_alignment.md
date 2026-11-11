# VF 语义与编译边界验收

用于新建或修复 A5 Vector 模型，也用于检查公开 Vector API handler 的组合。目标是让交给 VFSim 的程序描述实际执行的工作。DSL 语法正确、桥接成功和运行得到 cycles，只证明程序可执行，不证明程序与目标算子相同。

## 1. 固定证据和比较口径

开展前后对比时，在修改前保存可重放的源码快照、case 清单及预测结果；同时保存命令、失败输出和环境。不能用修改后的工作树补跑“修改前”。若用户指定历史报告作为 before，原样保留并记录其版本、配置和缺失信息；另做同版本重跑时并列报告，不替换用户指定基线。新建模型没有 before 时标为 N/A，不制造前后准确率。

| 证据 | 至少记录 |
| --- | --- |
| 源码 | 算子/TileSim revision、dirty diff 或快照哈希、host tiling、kernel 分支 |
| 编译 | CANN/CCEC 版本、目标、优化/fusion/misched flags、实际命令、目标 ELF 哈希 |
| VFSim | 版本、实际 import 路径、wheel SHA256；若安装内容可能被改写，再核对 RECORD/包文件哈希 |
| case | shape、dtype、layout、attrs、tiling、launch/active core 数、频率 |
| 运行控制 | fast mode、L2、拟合项、fallback 等实际开关；前后保持一致 |
| 参考 | 原始报告/PMU/trace 的路径和哈希、来源、指标定义、核间聚合方式 |

“最新 VFSim”先解析为一个明确版本，再固定到两侧；源码 checkout 不等于已安装包。换版本要作为单独实验。`predict_from_program()` 的 Python 路径不执行 CCEC，仅设置编译器环境变量不能改变其指令程序。

明确参考是实际测量的 wrapper ELF、安装库 kernel 还是重建二进制；不能默认三者相同。缺少编译工具时继续源码核对，标为 `source-only`。不同 SoC 的 trace 可支持经过核对的指令/机制假设，但不能直接用于目标 SoC 的周期校准。

## 2. 先建立工作量账本

对每个 reachable 分支、正常核/尾核、初始化/主体/尾块分别填写。逐阶段关联源文件/符号、DSL 和独立期望值：

| 阶段/源位置 | 每次处理元素/行数 | 完整块与尾块 | dtype/转换/操作链 | 归约层级与 powerSplit | 每核动态调用公式 | 输出/消费者 |
| --- | --- | --- | --- | --- | --- | --- |

先回答以下问题，再实现 VF：

- 每行所有块的有效元素数之和是否等于行宽？每个块是否都进入归约和最终输出？padding 与有效 lane 分开记。
- 核内行数是否有正常核/尾核区别？一条向量指令处理的是一个元素、一行数据还是多个行结果？不要把向量处理行结果误写成逐行重复整套指令。
- Cast 的两端 dtype、舍入/饱和、Add/Mul、Newton/Rstd 和归约树是否完整？`copy` 不能替代 Cast/Add；placeholder 描述中的箭头不会生成指令或依赖。
- 循环在 VF 内还是 VF 外？同一个函数符号可被调用多次，函数数量、静态 `vf_id` 数和动态调用数分别记录。
- 多级归约的局部累积、块间合并与广播分别在哪一阶段发生？初始化与尾块不能靠主循环的总元素数替代。
- VF 外是否还有 Vector 指令，例如排序/合并？计入完整 Vector 覆盖清单，不能因其不在 `__simd_vf__` 中而遗漏。

用 host tiling/源码公式建立独立期望，再与 DSL 展开结果核对。不要从待测 DSL 生成期望值。最小 case 必须保留所验证分支、归约层级和尾块；缩小后换了分支的 smoke 不覆盖原 case。

## 3. 核对当前后端能力

按顺序检查 `T.vinst` → lowering 的 src/dst/config → VF program → 本次加载包的 Catalog/form → canonical program → 真实 `predict_from_program()`。enum 有名字不代表参数、状态和周期模型完整。

- 核对 dtype、源/目的方向、单/双目的寄存器、显式 predicate、标量来源、LoadDist/StoreDist、unaligned append/flush 状态及内存偏移。
- 对照过滤前的 VF IR 与实际提交的 canonical program，核对动态指令计数和关键生产者。尤其检查 PLT/PSET、比较生成的 predicate、Cast 和存储依赖；不能只对已经过滤 placeholder 的列表断言“没有占位”。公开 API handler 生成的 VF 同样检查，算子 DSL 没写 placeholder 不等于底层没有漏算。
- DSL 与 Catalog 的位置参数约定可能不同。先查 adapter 的拆分结果，不把原始 Catalog 的调用顺序直接抄进 DSL；例如现有 DSL 的 `vsts(dst_ub, src_reg)` 不等于 Catalog 原始签名顺序。
- 不依据旧 `reason` 判断“不支持”：BF16 cast、整数比较、DINTLV、Interleave、FP4 和非对齐存储等均需以当前包实跑确认，不把这份例举当成永久能力表。
- 原生支持而桥接缺失时修复桥接并补针对性回归；保持 dtype/predicate/state，不能转成近似浮点指令求一个 cycles。
- 确认不支持的指令/form 记录为能力缺口，相关预测标为 `partial`，列出动态次数、影响分支和原因。工作量及依赖仍可表达时保留 diagnostic placeholder 并继续仿真，不因占位报错；局部 cycles 不计入完整准确性统计。无法构造可信图、缺必需输入或非 placeholder 的非法程序仍需明确失败，不能用此规则吞掉错误。
- `mainline` 只说明已送入后端的程序走了哪个模型。验收还需检查 placeholder、dtype/instruction fallback、警告及 VF 外遗漏。任何缺口若有独立模型补足，必须记录该模型的证据与计费边界。

相关接口细节见 [VF 建模指南](../../../reference/vf_modeling_and_validation_guide.md)。指令支持表和源码示例都是查找入口，不替代当前环境验证。

### 3.1 VF 外排序的处理

VBS32/VMS4V2 在 VFSim Catalog 中缺失，不代表 TileSim 没有排序计时。先检查
`ascend_c_api/cce_costmodel.py` 的 VF 外分派和目标配置的 `external_sort`。
当前接口、公式、配置位置及限制见 [A5 VF 外排序模型](../../../reference/a5_external_sort_model.md)，
建模时以当前 checkout 的实现为准。

- 区分 `Sort32` 的每 32 元素局部排序、完整排序的归并树及 RADIX_SORT；不能把一个
  VBS32 的周期当作完整 TopK，也不能用输出分离 values/indices 的 API 代替交错 pairs。
- 对 MoE 的 32-bit key/index packed 队列，在 `T.task` 内、`T.vf` 外使用
  `T.compute.sort_pairs(scores, indices, dst=pairs, count=...)`；count 包含源码 padding，
  为 32 的倍数，pairs 至少容纳 `2 * count` 个 32-bit word。已有有序队列的选择归并使用
  `T.compute.merge_pairs(pairs, selection, dst=merged, queue_count=..., queue_length=...)`，
  显式保留 selection 输入和前后 VF 的 UB RAW/WAR/WAW 依赖。Hash 路径不添加排序。
- 使用后端的指令展开及 repeat 计费，不在算子 DSL 写固定周期。当前 VBS32 的
  repeat=1 为 51 cycles，但 repeat=2 为 67 cycles；完整排序还需计归并。
  同层相同源长度和参与组数可合批，超过 255 repeat 则拆指令；不跨归并层合批，
  不为单路 carry 虚构归并指令。每条指令的固定项只收一次，不叠加 VF 启动/结束费用。
- 已有独立计时覆盖的排序应替换旧排序 placeholder，并删除仅用于模拟排序成本的
  VF 包装，保留真实存在的前后处理 VF；不得同时收取 placeholder 代理费用和外部排序费用。
  其他真正不支持的 VF 工作仍保留诊断。配置缺失或未支持的 suspension 模式按后端契约
  明确报告不支持，不套用 51 cycles 或 VFSim 的未知指令默认耗时。
- 验收 trace 中独立的 `sort` / `mrgsort` 事件及 `external_sort_instructions`：核对
  动态调用数、repeat、归并层、队列长度、有效组数和 VEC 周期归属，并验证排序未调用 VFSim。
  参考回归为 `test_a5_external_sort.py` 和 `test_moe_gating_topk_functional.py`。
- 当前模型只计排序指令；保留 `timing_scope` / `unmodeled_work`，说明标量地址准备、
  SDK 工作区拷贝等缺口。逻辑归并树不等于已验证的编译指令序列，移除 placeholder
  不等于完成数值执行或机器码对齐。9579 当前复用 9599 周期公式，并非独立硬件校准；
  按各自 AIV 频率换算耗时，不把跨型号复用写成新实测结论。

## 4. 从实际二进制确定 VF 边界

先收集目标 ELF 的 VF 符号、地址、指令字及编译配置，再用反汇编/解码和符号器建立 PC → 指令 → 源位置关联。需要动态调用和顺序证据时再结合完整 trace。

编译成功或仅有符号表不足以证明指令、融合和边界已对齐。反汇编无法解码时可记录编译及符号证据，但状态仍为 `source-only`；不能以静态 VF 符号数代替实际分支的动态调用数。

| 源码 API/helper 序列 | 机器码 VF 地址/符号 | 每 tile/行调用数 | 指令/依赖差异 | live-in/out、保留 store、barrier | DSL vf_id 与适用条件 |
| --- | --- | --- | --- | --- | --- |

这是一张多对多表：多个 API 可融合为一个 VF，同一个 VF 函数也可在一个 tile 内调用多次。遵循以下规则：

1. 公开 API 默认复用 handler，但不能默认多个 handler 的独立 VF 能代表编译结果。证实分组不符后，选择有边界条件的组合 VF 或修复共用 lowering；不要按名称猜融合。
2. 对融合后的数据流逐条核对：被消除的 reload、仍保留的 FP32 store、寄存器复用、predicate/标量来源和内部 `VST_VLD` 等屏障。删除 reload 不等于删除 store；简单串接原指令列表也不等于编译融合。
3. 源码 `PIPE_V`、API 返回、helper 结束不自动构成机器码 VF 边界。反过来，也不能跨真实 VF 边界移动循环来制造跨行重叠。
4. 源码保证语义工作量；编译结果决定已验证配置的分组、展开、消除和顺序。允许按机器码调整源码 loop/unroll 表达，但必须证明有效工作和依赖不变。
5. 适用条件至少覆盖影响代码生成的 dtype、tiling/shape 分支、单行/双行/尾块和编译配置。一个分支的融合结论不能复制到另一算子或其他行宽。
6. 未建模的标量/地址/循环控制、发送或退出指令单独列出。只核对向量子集时写明范围，不称为完整二进制仿真。

如果用缩短执行路径采集 trace：

- 保留原实测二进制；验证缩短版本与原版本的**全部相关 VF 函数指令字**一致，包括编译器克隆的 thread/变体符号。只比较一个 VF 或符号名不够。
- 验证每个 trace PC 对应的指令字和函数范围；检查 kernel 完成标志、准备/完成事件是否完整，不能仅凭采集命令退出码为 0 判定成功。
- 缩短版本的动态调用数只用于该次 trace。完整 case 调用数仍由原 tiling/源码公式及原执行证据确定。
- 若机器码不一致或 trace 截断，保留失败产物，明确范围并重采；无法重采时不得升级为完整编译验证。

## 5. 按 VF 阶段定位剩余周期差异

先完成工作量、边界、操作数和覆盖核对，再评估时序。每次只改变一类机制，保留消融结果：源码工作量修复 → 编译 VF 分组/数据流 → 指令顺序 → 有独立证据的时序模型。

| 动态调用/core | prepare | enqueue/PUSHQ | execute start/end | complete | 下一 VF prepare | VFSim cycles | 字段来源与缺失项 |
| --- | --- | --- | --- | --- | --- | --- | --- |

- 先解释日志字段和单位，再按 core、函数地址、调用序号配对。不要将两份 dump 按行盲减；入队到完成可能包含排队、取指和等待，不等于纯 Vector 活动时间。
- 下一 VF 的准备可以早于前一 VF 完成。逐边界检查提前量及依赖，不能把观察到的重叠统一当成“每个 VF 减 N cycles”。
- 指令准备、下发、实际执行和完成是不同阶段。PUSHQ 窗口重叠不证明两个 VF 的 Vector 执行重叠；编译融合带来的边界减少与启动重叠也应分别验证。
- 若 TileSim 仍逐 VF 独立调用 VFSim，必须说明跨 VF 状态/排队尚未表达。改进它需要相应调度或后端模型与独立验证，不能仅调每个算子的固定补偿。
- 分别报告单 VF 完成延迟、每核 VEC busy 区间并集、核间聚合以及 kernel wall time。不能把所有 VF latency 相加后直接与 VEC PMU 或墙钟时间比较。
- UB bank/backpressure、标量依赖等仅作为待验证假设。总误差方向相符不足以确认原因；修复应预测具体阶段的变化并用独立证据检查。
- forwarding 核对具体输入角色和 loop-carried 依赖。例如 VMULA 前次结果进入累加项与进入乘法输入不是同一条转发路径；不能把整类 producer/consumer 指令对的延迟统一下调。
- 明确比较量是否包含 kernel launch、host、排队或同步时间。检查实际调用入口是否已合并启动开销，避免漏计或重复叠加；预测执行延迟、VEC busy 和 PMU 指标只有定义相符时才能计算误差。

## 6. 测试与报告验收

至少为本次受影响分支选择相应的行为检查，不做仅匹配文档措辞或自生成 golden 的测试：

| 检查 | 独立证据/断言 |
| --- | --- |
| 工作量 | 源码/tiling 推导的块数、有效元素、归约层级、行批次与动态调用公式 |
| 功能 | 可执行数值参考；覆盖整块、尾块和中间输出，量化/特殊值按本次语义另设检查 |
| 编译程序 | 原二进制解码 fixture 的关键指令顺序、操作数/依赖、存储/屏障和 VF 分组 |
| 桥接 | 实际 canonical dtype、predicate、双输出和状态流；不能只检查助记符 |
| 后端 | 固定真实 VFSim 执行受影响路径，覆盖未支持指令保留 placeholder、诊断可见且不报错的行为 |
| 回归 | 变更涉及的分支、公共桥接调用方及独立 case；stub 只用于结构测试 |

dtype/分支测试至少有一条从公开 shapes/dtypes/attrs 经 Wrapper、动态符号到真实 MIR/VF lowering 的路径。单独以字符串环境执行 DSL AST 可能掩盖 `DType` 枚举与字符串比较错误；数值参考测试与真实入口测试互补。数据相关循环、Gather 或稀疏路径还需真实运行时数据或明确标注的场景输入，不能仅凭 shape 猜索引、分布或缓存命中率。

报告逐 case 保留 `status`、reference、before、after、带符号误差和绝对误差。参考为正且口径可比时，误差为 `(prediction/reference - 1) * 100%`；否则标为 `N/A`。

- 成对 MAPE 使用两侧都成功输出同一目标指标的固定 case，列出样本数、case id 和已知覆盖缺陷；明确只计算了部分阶段的 diagnostic 结果不得混入。
- 为衡量修复效果，可以纳入已知漏算的旧版本数值，但必须标为“有缺陷基线”，不能把它称为覆盖完整的模型。若修复后因后端缺失而拒绝预测，该 case 从成对误差中排除并单列：这是揭露覆盖缺口，不能计为精度提升。
- baseline 失败时 after 结果归入“新增可预测”，不能用历史不同配置的值填充同版本 before。用户指定的历史报告可作为单独比较列，但缺少环境证据或存在版本差异时，不能把误差变化完全归因于本次 DSL 修复。
- 分开列出无法预测、仅局部预测、未验证以及准确性退化 case。正确语义修复不保证每个 case 的总误差下降，不能因此改回遗漏工作量。
- 保存运行命令、源码/包哈希、比较脚本及原始结果。数值正确性、编译对齐和硬件精度分别声明，不互相替代。

## 7. 使用本流程时的反例自检

以下来自已遇到的故障，用于检查流程是否能发现问题；数值、融合方式和版本不是新算子的默认参数。

| 场景 | 必须作出的判断/动作 |
| --- | --- |
| AddRmsNorm 行宽 12288，源码为 8192+4096，DSL 只有第一块 | 账本发现缺块与 powerSplit 差异，补齐归约/合并；不能通过时间校准修复 |
| 一批 25 个归约结果装进 64-lane 向量，DSL 重复 25 次 Rstd | 校验每次处理量与动态次数，恢复批处理粒度；不要把 25 写成其他 case 的常数 |
| Cast/Cast/Add 的编译结果融合，独立 API handler 生成三个 VF | 检查编译证据后调整分组、寄存器转发及保留 store；不能只扣三次启动开销 |
| AddRmsNorm 某分支归约融合，RmsNorm 某分支仍是三个 VF | 分支独立举证，禁止跨算子复制融合结论 |
| placeholder 声称不支持 BF16/双输出，当前包真实执行成功 | 修复 DSL/桥接为原生指令，加入 dtype/predicate/双输出检查 |
| MoE 在 VF 外执行必需 VBS32/VMS4V2，固定后端没有其模型 | 完整预测 unavailable，保留局部诊断和缺失调用数；不静默丢弃后报低误差 |
| 缩短 trace 只有部分 VF 完成，但进程退出码为 0 | 不接受完整性结论，保留原始失败证据并重采或标记范围 |
| 新算子只有源码，暂无编译器/设备 | 完成账本、实现、功能与可用后端检查，标为 source-only；不编造编译/硬件结论 |

仓库中的现有验证示例（只复用方法，先核对当前 fixture 的来源与适用范围）：

- [AddRmsNorm 工作量与数值测试](../../../../tests/ut/ops/engineering_model/test_add_rms_norm_vf_alignment.py)
- [typed state 桥接测试](../../../../tests/ut/core/backend/vf_costmodel/test_vf_dsl_typed_state.py)

这些测试存在或通过，不自动证明新算子的正确性；新分支仍需自己的证据与定向断言。
