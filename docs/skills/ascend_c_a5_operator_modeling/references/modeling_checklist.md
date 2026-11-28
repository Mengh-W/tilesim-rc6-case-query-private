# TileSim 算子性能建模检查清单

## 目录

1. [仓库与证据基线](#仓库与证据基线)
2. [源码阅读顺序](#源码阅读顺序)
3. [分支矩阵模板](#分支矩阵模板)
4. [TileSim 落点](#tilesim-落点)
5. [A5 VF 检查](#a5-vf-检查)
6. [测试矩阵](#测试矩阵)
7. [验证驱动的建模闭环](#验证驱动的建模闭环)
8. [CAModel 与实测对比](#camodel-与实测对比)
9. [Chrome trace](#chrome-trace)
10. [交付前检查](#交付前检查)

## 仓库与证据基线

按以下优先级定位目标算子的源码仓：

1. 使用用户明确给出的本地路径或远程地址。
2. 未提供时，检查工作区配置、已打开文件和 TileSim 同级目录，在 `ops-transformer`、`ops-nn`、`ops-math`、`ops-cv` 等候选仓中搜索目标算子。
3. 本地未找到时，在上述官方远程候选仓中搜索；需要完整 checkout 时，在权限允许后浅克隆到临时或用户指定目录。
4. 沿用用户已给出或本会话已确认的仓库与 revision，不重复确认。只有存在无法消歧的候选时才询问；记录选中的仓库、revision 和命中路径。

确认本地仓后只读执行：

```text
git -C <source-repo> rev-parse --show-toplevel
git -C <source-repo> branch --show-current
git -C <source-repo> rev-parse HEAD
git -C <source-repo> status --short
```

默认保留当前 checkout；用户明确要求更新时按其授权执行并记录更新后的 revision，不覆盖本地修改。若源仓有未提交修改，在结论中标明分析基于 modified working tree。自定义工程没有 Git 历史时记录文件清单与内容哈希，不能用同名 CANN 安装包源码替代用户指定实现。

同时记录 TileSim 的 branch、commit 和 dirty files，避免覆盖用户已有修改。

若存在 CAModel、msprof 或实测，先建立只读参考包清单：case/shape 元数据、硬件/频率信息、trace、逐核 summary、`instr_exe.csv`、dump 日志和原始报告。为每项记录路径、生成工具、case id 和时间戳；不要把后续由 TileSim 计算出的字段回填到参考包。

## 源码阅读顺序

对 `<op>` 依次读取：

| 层次 | 常见路径 | 需要提取的内容 |
| --- | --- | --- |
| 公共契约 | `<domain>/<op>/README.md`、`docs/` | 参数、layout、dtype、输出、限制 |
| Graph/API | `op_host/*_def.cpp`、`*_infershape.cpp`、`op_api/` | formal shapes/dtypes/attrs、可选输入输出 |
| Host tiling | `op_host/*_tiling.cpp/.h`、架构子目录 | 校验、shape predicate、tiling key、blockDim、workspace |
| 模板全集 | `op_kernel/*_template_tiling_key.h` | 编译期字段和合法组合；不能单独用于判断可达性 |
| Kernel 入口 | `op_kernel/<op>.cpp` | SoC/arch dispatch、dtype/template 实例化 |
| 目标架构 | `op_kernel/arch*/` | 主循环、tile 大小、CUBE/VEC/MTE/同步顺序 |
| 测试 | `tests/ut/op_host/`、`tests/pytest/` | 边界、负例、典型 shape、期望 tiling key |

使用 `rg` 定位符号和条件，例如：

```text
rg -n "TilingKey|GenTilingKey|template|layout|dtype|blockDim|workspace" <op-dir>/op_host <op-dir>/op_kernel
rg -n "Process|Iterate|Bmm|Softmax|Update|Copy|Sync|VF" <op-dir>/op_kernel/arch*
rg -n "PARAM_TEST|EXPECT|tiling|layout|dtype" <op-dir>/tests
```

把每个结论绑定到文件和符号，不只写自然语言猜测。使用以下证据链：

```text
公开输入
  -> host 参数校验
  -> host shape/tiling predicate
  -> tiling key 字段
  -> kernel 入口实例化
  -> 目标架构 Process/Service/VF
  -> host UT 或 pytest case
```

## 分支矩阵模板

建模前填写：

| branch_id | 状态 | revision | 输入/shape predicate | host 证据 | tiling key/kernel | 数据流差异 | TileSim symbols/DSL | 正向 case | 负向 case |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | reachable | `<SHA>` | `<条件>` | `<文件:符号>` | `<字段/模板>` | `<task/copy/VF>` | `<FLAG/入口>` | `<case>` | - |
| R0 | rejected | `<SHA>` | `<条件>` | `<文件:校验>` | - | - | Wrapper raise | - | `<case>` |
| U0 | unreachable | `<SHA>` | `<条件>` | `<host 不生成原因>` | `<存在的模板>` | `<潜在路径>` | Wrapper raise/记录限制 | - | `<case>` |

源码可达性与模型支持状态分开记录。缺少指令计时但仍能表达工作量和依赖的合法分支保持 `reachable`，支持状态标为 `partial`，测试 placeholder 诊断和仿真继续执行；不能把它改成 host `rejected`/`unreachable`。缺少 tiling、必需运行时数据或基本图语义而无法构造模型的分支标为 `unsupported`，允许明确拒绝建图；不得捏造程序来满足“不报错”。以下全分支 E2E 限于任务声明范围，分别检查 supported 成功、partial 的缺口诊断和 unsupported 的明确原因。

对每个 predicate 做边界分析：

- 布尔/枚举：每个可达值和每个明确拒绝值。
- 阈值：阈值前、阈值本身、阈值后。
- tile：0、1、恰好整除、出现尾块、两块、三块以上。
- 分核：不拆分、刚好触发拆分、多个 CV group。
- 长度：空、部分有效、全部有效；累计长度合法与非单调。
- 可选输出：关闭、开启、与不兼容 layout 的负例。
- dtype/layout：每个可达组合；不要仅测归一化后的内部布局。

只有 task 图、循环次数、搬运量、VF 选择和输出语义均等价时才合并分支。静态 MIR 中出现互斥 task 不等于 runtime 分支已覆盖；互斥路径必须分别 `op.run()`。

以 SparseFlashAttention 为边界设计示例时，重点检查 selected-K 的 tile/VF 阈值、G 拆分阈值、query 有效长度、连续/分页 KV、单/多数据块、空路径、LSE、dtype 和公开 layout pair。具体数值必须从用户确认的源码 checkout 重新确认。

## TileSim 落点

实现前先读取 `ops/README.md`、`docs/guides/operator_modeling_guide.md`、`docs/guides/dsl_programming_guide_cn.md` 和 `docs/development/known_issues.md` 中与目标架构、DSL、costmodel 有关的部分。

### Ascend C API 到 TileOp 映射

先从每个 reachable kernel 分支提取调用清单，解析实际 overload、模板参数、dtype、shape/count、输入输出内存位置和 helper 调用链。不要根据 API 短名或已有覆盖报告直接猜 DSL。

对每个公开 Ascend C Tensor API，沿当前 checkout 验证完整链路：

```text
CANN call site / helper expansion
  -> core/frontend/dsl/language.py: T.compute.<api>
  -> core/frontend/ir/mir/op_defs.py: ts.<api>
  -> core/common/tile_op_enum.py: TileOpCode
  -> TileOpType.ASCEND_C_API + ArchFamily.A5 + version
  -> core/backend/tile_op_costmodel/ascend_c_api/<api>.py handler
  -> CceInst/VfSegment -> A5 costmodel
```

检查 handler 已由 `ascend_c_api/__init__.py` 导入，且输入输出 tensor、attrs 和 overload 参数满足 handler 契约。名称相近不代表同一 API；别名、basic/high-level overload 和不同架构版本必须按源码及 registry key 分开核对。

分类规则：

| 源码调用 | DSL 表达 | 状态 |
| --- | --- | --- |
| 已有完整 A5 handler 的公开 Ascend C API | 对应 `T.compute.<api>` | `exact` |
| operator-local/helper 内部调用多个公开 API | 展开后按源码顺序发出多个 `T.compute.<api>` | `expanded` |
| `__VEC_SCOPE__`/`__simd_vf__`、`Reg::`、MicroAPI | `with T.vf` + `T.vinst.*` | `vf` |
| 普通数据移动、索引、赋值、buffer/queue 生命周期 | `T.copy`、storage、task、pipe/token 等语义 DSL | `semantic` |
| 用户明确允许的临时替代 | 最接近且已说明差异的 TileOp | `substitute` |
| 已知缺少原生指令/form，仍能表达工作量和依赖 | 显式 placeholder 与覆盖诊断，继续运行 | `partial` |
| 无法构造可信工作量或依赖且无替代方案 | 明确拒绝并记录 gap | `unsupported` |

每个 reachable 分支维护映射表：

| source location | source API/helper | overload/template | DSL | MIR | TileOpCode/VInst | suite/arch/version | status | evidence/gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

使用 Ascend C TileOp 时，Wrapper 选择 `CostModelSuite.ASCEND_C_API`。若还配置 `fallback_suite`，必须检查 `result._diagnostics["costmodel"]` 的 `fallbacks`、`placeholders` 和 `status`：标为 `exact`/`expanded` 的源码 API 不得 fallback；generic `gemm`、普通 `copy` 等明确非 Ascend C API 的事件可以按设计进入 fallback，但要在映射表中说明。

这里的 `exact` 表示 API/handler 映射完整，不证明多个独立 handler 的 VF 分组与编译后算子一致。进入 Vector 精度验收时，还必须检查跨 API 融合、寄存器转发与真实 VF 边界；有二进制证据且现有 handler 无法表达时，按主 skill 的“编译对齐例外”实现受适用条件约束的组合 VF，保留源码 API 映射并避免重复计费。

`docs/reference/tileop_costmodel_coverage.md` 只证明候选 enum/handler 的静态覆盖，不能证明 DSL attrs、overload、A5 arch/version 或实际运行命中正确。至少选择一个代表 case lower 到 MIR，并核对 TileOp opcode、attrs、suite、handler 和最终 `CceInst/VfSegment`。

### DSL

- 通用路径：`ops/eng/<op>/a5/dsl.py`
- 命名：`<op>`、`<op>_empty` 或算法语义变体；避免 `<op>_a5`
- 参考：`ops/eng/sparse_flash_attention/a5/dsl.py`

建立“源阶段 → DSL”映射：

| 源实现 | TileSim DSL | 验证点 |
| --- | --- | --- |
| 源码显式调用 `DataCopy`/`DataCopyPad`/`Fixpipe`/`LoadData` 等已建模 Ascend C API | 对应 `T.compute.<api>` | TileOpCode、attrs、ASCEND_C_API A5 handler、memory path、bytes、次数 |
| 没有对应公开 Ascend C API 调用的普通 task 内 GM/L1/UB/L0 搬运 | `T.copy` | memory path、bytes、次数；不表达 task 间依赖 |
| 其他公开 Ascend C Tensor API | 对应 `T.compute.<api>` | DSL/MIR/enum/handler 链路、overload、最终 CceInst/VfSegment |
| CUBE/BMM/MMAD 或明确采用 generic costmodel 的计算 | `T.compute.*` 或 MMAD lowering | tile shape、次数、resource、fallback 是否符合设计 |
| 源码直接实现的 Reg/MicroAPI Vector function（A5） | `with T.vf` + `T.vinst.*` | vf_id、mnemonic、loop/unroll |
| task 内 tile 循环 | `T.serial` | 初始化/循环主体/收尾块次数 |
| 跨 task 的 CUBE/Vector 生产消费 | `T.QueuePipe`/`T.BroadcastPipe` 的 `push/pop` | token、producer、fanout、sync DAG |
| 跨 task 的共享逻辑存储 | pipe 定义处的 workspace tensor + task 内 `pipe[...]` 切片 | shape、dtype、mem_loc、workspace 名称 |
| 分核 | `T.task(..., grid=..., core_type=...)` | CV group、lane、subtask 数 |

源码显式调用已建模 Ascend C 搬运 API 时必须使用对应 TileOp；其余 task 内普通搬运无论单核、多核或 MIX 都使用 `T.copy`。跨 task 的生产消费使用 pipe 的 `push/pop` 表达依赖；显式 copy/TileOp 负责数据量和搬运耗时，pipe 只负责依赖和 token 语义。

#### 数据搬运和同步

对数据、存储和依赖使用不同 DSL 构造：

| 目的 | DSL |
| --- | --- |
| 真实数据搬运 | `T.copy(...)`，或后端 costmodel 已包含对应内存流水的 TileOp |
| 计算 | `T.compute.*`、MMAD、`with T.vf` + `T.vinst.*` |
| 跨 task 依赖 token | `pipe.push(...)`、`pipe.pop(...)` |
| 跨 task 共享逻辑存储 | pipe 定义处的 workspace tensor + task 内 `pipe[...]` 切片 |

强制规则：

- `push/pop` 只建立生产者与消费者的依赖边，绝不表示 memory copy，也不携带 tensor payload。
- 禁止调用 `push(value=...)`。生产者写完真实共享存储后调用 `push(token=...)`；MIR 中对应的 `ts.channel_push.inputs` 必须为空。
- 禁止把 `pop(...)` 的返回值赋给数据变量。消费者先调用 `pop(token=...)` 等待 token，再通过 `pipe[...]` 读取 pipe 定义处声明的共享 workspace tensor；BroadcastPipe 可以先获取完整 tensor slice，再按 consumer/lane 建 view。
- 若另一个 task/core/pipeline 会读取生产者数据，必须用 `pipe[...]` 或显式 tensor/workspace 表达稳定存储位置，并用 `T.copy` 或受支持 TileOp 表达实际写入/读取路径。
- 生产者可以完成多次小 copy 后只 push 一次；token 表示完整逻辑 tile ready，不要求 copy 与 token 一一对应。
- 消费者可以 pop 一次后多次读取同一 region。多个消费者必须使用 `BroadcastPipe`，并为每个 consumer/lane 保持正确的 fanout、行偏移和 token 域。
- `T.copy` 与 workspace 不能替代同步；任何跨 task 读都必须有匹配的 `pop`。反过来，`push/pop` 也不能替代真实 copy。
- 不得只检查“已有 pipe 是否配对”。必须从所有跨 task 的共享 workspace tensor、显式 tensor 读写和输出覆盖反向枚举 RAW、WAR、WAW；每条真实依赖都必须有 producer `push` 与 consumer `pop`，终止 writer 没有消费者时不得生成悬空 token。
- 同一 task 实例对同一 pipe 最多直接执行一次 `push` 和一次 `pop`。状态转换 task 可以 pop 一次旧 token 再 push 一次新 token；禁止在 `T.serial` 中重复 push/pop，也禁止在运行时 `if/else` 的多个分支中重复相同 channel 访问，因为 MIR/verifier/planner 会按结构扫描并可能重复计数。
- 若 task 内循环的不同逻辑 tile 确实需要独立 token，把对应 tile 维度提升到 `T.task(..., grid=...)` 或重新划分 task/token 域，使一次 task 实例只访问一次 pipe；不要仅把 push/pop 移出循环而改变源流水依赖粒度。编译期静态分支必须在 lowering 后变成直接 channel 访问或完全消失。
- 不使用隐式物化生成数据事件。真实 workspace 路径必须显式写成 pipe workspace tensor 与 copy，使 memory path、bytes 和 producer/consumer token 可审计。

A5 FIXPIPE 将 L0C 结果写入 AIV 可见 UB 时，使用共享 UB region 和纯依赖 token，不虚构 GM workspace：

```python
with T.task("bmm1", grid=(tiles,), core_type="AIC") as (tile,):
    token = tile
    score_ub = score_pipe[0:rows, 0:cols]
    T.compute.gemm(...)
    T.copy(score_l0c[0:rows, 0:cols], score_ub[0:rows, 0:cols])
    score_pipe.push(token=token)

with T.task("softmax", grid=(tiles, 2), core_type="AIV") as (tile, lane):
    token = tile
    score_pipe.pop(token=token, consumer=lane)
    score_shared_ub = score_pipe[0:rows, 0:cols]
    score_lane_ub = T.compute.view(
        score_shared_ub,
        offsets=(lane * lane_rows, 0),
        shape=(lane_rows, cols),
        dtype="float32",
    )
    ...
```

A5 源码确有 UB→GM workspace 时，显式建模 region、copy 和 token：

```python
with T.task("gather", grid=(tiles,), core_type="AIV") as (tile,):
    token = tile
    v0_ws = v0_pipe[0:rows, 0:width]
    T.copy(selected_ub[0:rows, 0:width], v0_ws[0:rows, 0:width])
    v0_pipe.push(token=token)

with T.task("bmm", grid=(tiles,), core_type="AIC") as (tile,):
    token = tile
    v0_pipe.pop(token=token)
    v0_ws = v0_pipe[0:rows, 0:width]
    T.copy(v0_ws[0:rows, 0:width], key_l1[0:rows, 0:width])
    ...
```

对每条 pipe 核对：producer/consumer token 域相同且 pipe workspace tensor 的 shape/dtype/mem_loc 与真实存储一致；BroadcastPipe 的 producer/fanout 与 lane 切分一致；每个跨 task workspace 写入发生在 push 之前，读取发生在 pop 之后；每个 task 实例对同一 pipe 最多一个直接 push 和一个直接 pop。再从所有共享 workspace、显式 tensor 和输出 WAW 反查，确认没有未建 pipe 的依赖。

### Wrapper

- 常见路径：`ops/eng/<op>/a5/operator.py`
- 参考：`ops/eng/sparse_flash_attention/a5/operator.py`
- 必备职责：registry、dict/formal 输入解析、host-reachable 校验、layout 归一化、动态符号、DSL dispatch、core mapping。

保持 Wrapper 与 DSL 分离；Wrapper 中不得内嵌 `@T.prim_func` 或 task body，并用 `test_ops_structure.py` 守护该约束。

区分 storage 与 work，例如总 query 容量和实际有效 query 数。Formal metadata 路径不能假装读取 actual-length tensor 或 sparse-index tensor 的运行时内容；需要值时只接受 attrs/tuning metadata，并显式说明估算口径。

### 架构与后端

- 架构配置：`core/config/arc_config/<arch>/<arch>.yaml`
- trace：`core/common/trace_export.py`
- VF IR：`core/frontend/ir/vf/vf_ir.py`
- VF lowering：`core/frontend/dsl/ast_to_mir.py`
- VF costmodel adapter：`core/backend/vf_costmodel/vf_program.py`
- VF ISA：`core/common/vinst.py`

只在确有需要时修改公共 MIR op definition、verifier、枚举或 registry。修改后必须补公共层单测，不能只依靠算子测试。

## A5 VF 检查

先在 `core/config/arc_config/` 中搜索 A5、Arch35 和目标 SoC 标识。配置选择必须同时匹配 `spec_name`/SoC 标签、CUBE/VEC 容量、频率、CV 绑定和带宽表覆盖；不要把历史示例的 `950PR_9599` 当成其他 SoC 的默认配置，也不要写死 `A5_ARCH35` 这类历史别名。

Vector/VF 路径必须执行 [VF 语义与编译边界验收](vf_semantic_alignment.md)：工作量账本 → 当前后端能力 → 编译后边界/数据流 → 分阶段时序 → 同版本比较。下列 DSL 硬约束只是其中的语法/桥接检查，不能替代语义验收。

### VF DSL 硬约束

- VF 只能写在 `core_type="AIV"` 或 `core_type="MIX"` 的 task 内；task 外层继续使用 buffer、`T.copy` 和 pipe 表达数据调度。
- VF 寄存器必须使用 `T.alloc.reg`；不得用 UB 临时变量冒充 REG。
- `vf_id` 使用稳定名称并关联源码阶段及机器码 VF。源码函数、编译符号、静态 VF 块和动态调用数分别统计，不能互相替代。
- VF 内使用 `T.vinst.*`、`T.membar`、结构化 `T.serial` 及 lowering 可求值的编译期 `if`。不得使用 `T.compute.*`、`T.copy` 或 Python 原生 `range` 静态展开大量指令。
- `T.serial` 的有效工作量、tail、dtype 和循环位置先与源码账本对齐；有编译证据时再匹配实际展开/融合和指令顺序，不要求逐字保留源码循环。VF 内/外循环的位置影响启动次数与重叠，改变时必须举证。
- 普通与特殊 LoadDist/StoreDist 都先检查当前包的原生 form；保留 dist、dtype、predicate、多输出和地址状态，禁止一律使用 placeholder。
- 多级 reduce、sqrt/Newton、rstd 不得被近似 compute 或 copy 替代。公开 API 可复用经过验证的 handler；显式 VF 按实际指令表达。`LocalMemBar` 等同步先验证对应原生屏障和依赖，不能一律占位，也不能删除编译后仍存在的屏障。
- 确认当前后端不支持后，保留 `T.vinst.vplaceholder(...)`，填写微指令级 `source_op`、源码 `source_api` 和已验证的缺失原因 `reason`。placeholder 被过滤不会生成真实指令；必需工作未建模时继续仿真并保留诊断，不因占位报错；不能把缺失工作的局部周期验收为完整预测。
- 未知非 placeholder `T.vinst.*` 必须在 lowering 阶段报错，禁止 silent fallback 或用近似指令冒充。
- 每个 `with T.vf(...)` 必须 lowering 为单个 `ts.vf`/`VfSegment`；外部 effects 只包含 UB live-in/live-out，不包含内部 REG。
- 每个 subtask 的局部 DAG 必须无环，按真实读写建立搬运/计算依赖；含输入、Vector、输出的路径满足 `MTE2 -> VF/VEC -> MTE3`，纯搬运或 Cube 路径不强加 Vector 阶段。GM→UB、UB→GM payload 必须能由 case 复算。

逐项确认：

- `OperatorInput.target` 指向已核验的配置；测试中的 `aic_core_num/aiv_core_num` 是 case 启动覆盖，不代表硬件最大容量。
- 分开记录 `device_capacity`、`launch_cores`、`active_compute_cores`。后者从实际 CUBE/FIXP/RVEC 事件落在哪些核上统计，不能用前两者代替。
- 工作量账本覆盖正常核/尾核、初始化/主体/收尾、归约层级与逐核动态调用公式。编译对齐路径另外提供源码 API 到机器码 VF 的多对多映射，核对保留 store、消除 reload、屏障和寄存器依赖。
- VF block 内的指令、屏障、循环和静态分支均须由当前 lowering 支持；不要放普通 `T.copy`、`T.compute` 或运行期 Python 分支。
- mnemonic、操作数方向、dtype、predicate 和状态经 DSL → program → 当前 Catalog/form → 真实 VFSim 验证；仅 enum 有名称不足以证明支持。
- lowering 后 `ts.vf` 的 `_vf_root` 与 `_vf_config` 完整，live-in/live-out effects 可被 verifier 接受。
- vfsimulator 缺失时不使用静默 fallback。adapter/结构单测可使用 module stub；性能对比必须安装真实包并验证 `costmodel.model=mainline`、`fallback` 未出现。
- `VPLACEHOLDER` 与 fallback 是两个概念：placeholder 通常不会送入 vfsimulator，即使其余指令走 mainline，VF 仍可能低估。
- 对每个 VF 同时统计静态 placeholder 节点、不同 `source_op` 数和动态次数，并覆盖 VF 外 Vector 工作。列出受影响分支，缺少可信周期模型时将影响标为未知；未完成覆盖的局部预测不参加完整精度统计。
- VF costmodel 准确性优先按单 VF cycles 校验；比较时间前统一频率，避免把时钟差异误判为 costmodel 误差。

SparseFlashAttention 的 A5 数据流和 VF 可参考：

- ops-transformer：`attention/sparse_flash_attention/op_kernel/arch35/`
- 共享 VF：`attention/common/op_kernel/arch35/vf/`
- TileSim VF 示例：`ops/eng/sparse_flash_attention/a5/dsl.py`
- 测试示例：`tests/ut/ops/engineering_model/test_sparse_flash_attention_functional.py`

## 测试矩阵

| 测试层 | 必须断言 | 是否运行 costmodel |
| --- | --- | --- |
| Wrapper branch | 每行 branch_id 的 symbols/归一化/dispatch | 否 |
| Reject/unreachable | 异常类型和原因 | 否 |
| Formal input | shapes/dtypes/attrs 与输出约束 | 否 |
| MIR/VF lowering | task、TileOp、vf_id、mnemonic | 否 |
| VF 工作量 | 独立源码公式的分块/尾块、归约层级、每次处理量与动态调用数 | 否 |
| 编译对齐路径 | 独立二进制 fixture 的边界、指令/操作数、转发、保留 store 与屏障；适用条件明确 | 否 |
| 数值与状态 | 独立数值参考、dtype/predicate/多输出与跨指令状态；按本次修改范围覆盖 | 否 |
| Ascend C API mapping | 每个源码 API 的 opcode/attrs/suite/A5 handler；`exact`/`expanded` 项无 costmodel fallback | 是 |
| SubTaskGraph | producer/fanout、token、依赖、core mapping；所有 `ts.channel_push.inputs` 为空 | 否 |
| 最小 E2E | `op.run()`、latency、trace task 集 | 是 |
| 全分支 E2E | 每个 reachable 计算分支至少一次 | 是 |
| 退化路径 | init-only/empty，不出现主流水 op | 是 |
| 真实 VF smoke | 性能验收必须用固定包运行；缺依赖时标未验证，不能以 stub 代替 | 是 |
| 缺失必需指令 | 保留 placeholder 和诊断、不报错；缺失工作不计入完整预测验收 | 是 |
| 严格校准 | TileSim 与只读 CAModel/实测指标直接比较；允许暴露失败 | 是 |

没有实测时按 L0-L6 proxy 检查：

- L0：case/shape/dtype/branch symbol。
- L1：tiling mode/key、tile、循环因子、blockDim/useCoreNum、动态 tiling symbol。
- L2：task、CV group、AIV lane、active core、subtask。
- L3：按阶段统计 copy/MMAD/VF 等数量。
- L4：按 GM↔L1/L0/UB 路径复算对外搬运 bytes，并对比 L1/UB/L0A/L0B/L0C 的内部读写量与复用量。
- L5：检查 sync、RAW、WAR、WAW、resource predecessor。
- L6 proxy：正 latency、正确 arch、cycles/clock、shape 单调性。

把 exact op count 和 transfer bytes 当作可解释的回归锚点。模型行为合理改变时，先说明公式和任务图变化，再更新期望值。

推荐命令：

```text
pytest -q tests/ut/ops/engineering_model/test_<op>_functional.py
pytest -q tests/ut/ops/engineering_model/test_ops_structure.py
pytest -q tests/ut/core/backend/vf_costmodel/test_vf_lowering.py   # A5/VF 改动时
python scripts/maintenance/generate_tileop_coverage.py --check                 # TileOp/registry 改动时
python scripts/validation/dsl_migration_smoke.py                          # 公共 DSL/MIR 改动时
```

使用仓库实际 Python 环境；若命令缺少解释器或依赖，先加载/激活项目环境，不要为通过测试而跳过关键 case。

## 验证驱动的建模闭环

每轮使用以下记录模板：

| 字段 | 内容 |
| --- | --- |
| iteration | `I0/I1/...` |
| fixed case | arch、shape、attrs、branch_id、launch cores |
| baseline | trace 路径、测试命令、L0-L6 指标 |
| first mismatch | 最早且主导的差异 |
| hypothesis | 可证伪的单一原因 |
| smallest change | 只修改哪个层和哪些语义 |
| expected delta | 哪些 count/bytes/dependency/cycles 应如何变化 |
| observed delta | 实际变化及是否符合预期 |
| regression | 全分支与公共层测试结果 |
| decision | 接受、回退假设或进入下一轮 |

执行规则：

1. 固定 case 和参考数据，先建立 I0，不从旧 trace 推断当前结果。
2. 从 L0 向 L6 查找首个主导偏差；更低层未对齐时不拟合更高层参数。
3. 只改有证据指向的层：Wrapper/分支、DSL 数据流、架构配置、costmodel、scheduler 或 exporter。
4. 在修改前写出预期 delta，例如 MMAD `2 -> 9`、某路径 bytes 减少、某两条 MTE 起始时间允许交叠。
5. 修改后运行定向用例和受影响分支 E2E。结构/功能退化必须修复；正确语义修复后若个别总时间误差变差，如实报告并调查，不撤销正确工作量来拟合总量，也不宣称全部 case 已收敛。
6. 更新分支矩阵、已知限制、trace 和迭代记录，再选择下一主导偏差。

优先修正结构，再修正时间：

```text
case/branch
  -> task/core topology
  -> stage and dynamic instruction counts
  -> memory paths and bytes
  -> dependencies and overlap
  -> per-stage cycles
  -> end-to-end latency
```

## CAModel 与实测对比

### 数据采集子流程

先固定 case，再按环境选择参考端；`msprof` 整网采集只用于补充目标算子的上下文，不替代单算子参考：

```text
固定 shape/dtype/layout/attrs/tiling/SoC/频率/核数
  -> 运行 TileSim，导出原始 events、Chrome trace 和 metrics
  -> 按验证目标与可用环境复用或采集硬件/CAModel 参考；均不可用时记录未验证
  -> 保留各端 raw 产物，分别抽取同口径 metrics
  -> 按 L0-L6 比较，记录 N/A、首个主导偏差和证据路径
```

| 采集入口 | 得到的原始产物 | 校验用途 |
| --- | --- | --- |
| TileSim | `EngineeringOperator.run()` 结果、`write_tilesim_trace` 的 events/summary、`write_chrome_trace` 的时间线 | task/core、op/VF、memory bytes、依赖、stage cycles、latency |
| CAModel | case 配置/summary、逐核 `*_instr_exe.csv`、可用的 `instr_log.dump`/`popped_instr_log.dump`、引擎 trace | 动态指令、内部/外部访存、引擎区间、单 VF 与 kernel cycles |
| `msprof` | 整网/整进程 host-device 时间线、kernel/task 列表、内存和可用性能计数 | 定位目标算子的调用上下文、并发与上下游影响 |
| `msprof op` | 单算子硬件 case 的 kernel/task 时间线、总时延和可用逐核/性能计数 | 有测试环境时的硬件实测参考 |
| `msprof op simulator` | 单算子 CAModel case、逐核指令/trace/summary 与 cycles | 模拟参考；不得标成硬件实测 |

不同版本的文件名和字段可能不同。先把采集命令、工具版本、原始输出目录和实际文件清单写入 `manifest.yaml`，再建立字段映射；不要假定某个 dump 必然存在。

将产物按 case 目录化，raw 保持只读，派生指标与对比结果分开：

```text
<artifact-root>/<op>/<case-id>/
  manifest.yaml
  tilesim/
    raw/
    metrics.json
  camodel/
    raw/
    metrics.json
  msprof/
    raw/
  msprof_op/
    raw/
    metrics.json
  compare/
    l0_l6.csv
    report.md
```

没有测试环境时，在 `manifest.yaml` 中把 `msprof_op` 标为 `unavailable` 并省略其目录；不得复制 CAModel 或 TileSim 数据伪装实测。所有 `metrics.json` 只引用本端 raw 证据路径，`compare/` 才同时读取两端。

### 固定同一 case

至少核对：shape、dtype、layout、attrs、tiling branch、SoC、频率、设备容量、launch cores 和 active compute cores。三类核心数定义如下：

- `device_capacity`：硬件或 YAML 可提供的最大 CUBE/VEC 数。
- `launch_cores`：host tiling/blockDim 或 CAModel case 实际启动的核数。
- `active_compute_cores`：trace 中真正执行 CUBE/FIXP/RVEC 主计算的核数；其余启动核仍可能执行 prologue、MTE、sync 或退出路径。

### L0-L6 比较顺序

| 层级 | 先比较什么 | 常见修正层 |
| --- | --- | --- |
| L0 | 输入、shape、dtype、layout、attrs、branch | case/Wrapper |
| L1 | tiling mode/key、tile、循环因子、blockDim/useCoreNum | tiling symbols/host tiling |
| L2 | launch/active cores、task、CV group、lane | core mapping/idle path |
| L3 | MMAD、VF、MTE 阶段和动态次数 | DSL tile/VF 展开 |
| L4 | GM/L1/UB/L0/FIXPIPE 路径、对外搬运 bytes 与内部各层读写/复用量 | DSL buffer/workspace/copy |
| L5 | RAW/WAR/WAW、resource、Set/Wait、prefetch、overlap | DSL sync/scheduler |
| L6 | 单阶段 cycles、频率归一化时间、总 latency | costmodel/arch 参数 |

TileSim `T.copy` 是语义级事件，CAModel MTE 往往是动态微指令次数，除非建立了明确映射，否则不要直接断言两者计数相等。把 active-core 主流水、idle-core/prologue 和 kernel total 分开统计。参考端字段为 `-1` 或缺失时标为 `N/A`，不要复制 TileSim 值补齐。

### 定位时间与 overlap 差异

- 对同一 MTE 资源区分 `issue_interval`、`completion_latency`、`max_outstanding` 和 barrier/fence。把完成延迟同时当作资源独占时间会把小包 copy 过度串行；简单删除 resource 依赖又会忽略带宽竞争。
- MTE1/MTE2/MTE3 是不同搬运流水的重叠计数，不直接相加为总 latency。按事件区间并集计算引擎工作时间。
- 区分 PUSHQ/VF 下发和 `RVECEX/RVECLD/RVECST` 执行。下发窗口重叠不等于 VEC 执行重叠。
- 按相邻 VF 核对 prepare、enqueue、execute、complete 及其依赖；下一 VF 准备可与前一 VF 完成重叠，不能用统一启动周期扣减代替建模。编译融合与准备重叠分开做消融验证。
- 对 trace 差异先判断是 DSL 顺序、scheduler 时间语义还是 exporter 展示问题；exporter 不负责修正真实依赖。

### 校准单个 VF

1. 先建立源码阶段到机器码 VF 的多对多表，再按 core、函数地址和动态序号配对 TileSim 与 CAModel 调用；确认 trace 完整。
2. 核实 `instr_log.dump`、`popped_instr_log.dump` 或 `instr_exe.csv` 的字段语义再计算周期；入队到完成包含排队等待，不能盲减两个 dump 或直接当成纯执行时间。
3. 比较 cycles；需要比较时间时统一使用同一频率换算。
4. 检查每个 placeholder 和 VF 外 Vector 指令的动态次数、缺失工作及受影响分支。
5. 原生支持时修复 DSL/桥接；后端缺失时明确 unsupported，只有补齐有依据的模型后才恢复完整性能验收。不用近似指令替代未知工作量。
6. 为每个 VF 建独立 cycle 回归，不只断言 VEC 总时长。

### 严格对比纪律

- 分别构造 `tilesim_metrics` 和只读 `reference_metrics`，直接断言或按有来源的容差比较。
- 未对齐时保留失败输出；常规回归可单独运行，但不得把严格用例改成对自身比较、宽泛 xfail 或同步更新两端值。
- 一轮修改只针对一个主导差异，预先声明期望变化；若总 latency 变好但结构指标变差，视为过拟合。
- 只有独立 case 也满足阈值时，才把参数校准视为可泛化，而不是单 case 拟合。
- 前后固定同一 VFSim 包和目标配置；成对 MAPE 比较两侧成功输出同一指标的固定 case 集合。为衡量修复效果可保留已知漏算的旧值，但必须标为有缺陷基线；单列新增可预测、失败、局部诊断与准确性退化，不把揭露覆盖缺口称为精度提升。

## Chrome trace

显式输出稳定路径：

```python
trace_path = write_chrome_trace(
    result,
    "<OperatorName>",
    path="output/<OperatorName>/<branch_id>_trace.json",
)
```

确认：

- 顶层有 `traceEvents`，`displayTimeUnit == "us"`。
- metadata 中的 `latency_us` 和 `event_count` 与结果一致。
- duration event 使用 `ph: "X"`，依赖 flow 使用 `ph: "s"/"f"`。
- AIC/AIV pipeline、CV group、lane 和关键 task 在 trace 中可辨认。

`EngineeringOperator.run()` 可能按类名自动输出一份 trace；测试显式写入时使用唯一、稳定的 op name/path，避免把自动产物和验收产物混淆。

Chrome/Perfetto trace 用于可视化。若下游脚本需要原始 TileSim events 和 summary，再调用 `write_tilesim_trace`；它与 Chrome trace 的 JSON schema 不同。

## 交付前检查

- [ ] 已记录两仓 branch、commit 和 dirty state。
- [ ] 每个分支结论都有 host tiling 与 kernel 证据。
- [ ] 每个 reachable branch 有 DSL、Wrapper 和 E2E case。
- [ ] 每个 reachable 分支的 Ascend C API/helper 都已进入映射表，并标记 `exact`/`expanded`/`vf`/`semantic`/`substitute`/`unsupported`。
- [ ] 所有 `exact`/`expanded` Ascend C API 均命中 `ASCEND_C_API` 的 A5 handler，没有静默落入 generic fallback；所有临时替代均在模型说明和交付总结中列出。
- [ ] 每个 rejected/unreachable 条件有负向 case。
- [ ] 单/多数据块、初始化/循环主体/收尾块、跨核切分与合并、预取、状态更新、缓冲和退化路径按实际算法覆盖。
- [ ] A5 向量阶段有逐阶段工作量账本和动态调用公式；公开 API 的独立 handler 边界已与目标编译结果核对，或明确标为 source-only。
- [ ] compiled-aligned 路径有二进制来源、适用条件和源码到 VF 的映射，检查转发、保留 store、屏障、单行/双行/尾块；缩短 trace 有全部相关 VF 机器码一致性及完整性证据。
- [ ] 当前 VFSim 的 dtype/operand form/predicate/多输出/状态已实际验证；adapter stub 与真实 VFSim smoke 分离。
- [ ] 已核对配置身份，并分开记录 device、launch、active 三种核心数。
- [ ] 所有 memory path 的对外搬运与内部读写/复用量有公式，所有跨 task 数据有 pipe 依赖。
- [ ] 按[数据 pipe 检查清单](../../../guides/cv_pipe_modeling_guide.md#检查清单)核对单槽物理地址、满组与尾组的实际读者和跨 CV 组映射。用超过槽数的 tile 验证最后一次读取与下一轮同槽写入的时序。
- [ ] 已从共享 workspace tensor、显式 tensor 读写和输出覆盖反向枚举 RAW/WAR/WAW；所有 task 间依赖都有匹配的 push/pop，没有漏边或悬空 token。
- [ ] 所有 `push/pop` 只表达依赖：没有 `push(value=...)`、没有把 `pop(...)` 返回值当数据、所有 `ts.channel_push.inputs` 为空。
- [ ] 每个 task 实例对同一 pipe 最多一个直接 push 和一个直接 pop；除一次 pop 旧 token 加一次 push 新 token 的状态转换外，没有循环内或运行时条件分支内的重复 channel 访问。
- [ ] 所有跨 task 数据使用匹配 token 的 pipe 依赖和 `pipe[...]`/显式 tensor workspace，并由 `T.copy` 或受支持 TileOp 表达真实内存路径。
- [ ] 已按本次验证目标复用或采集可用参考，区分源码、编译、模拟与硬件证据；缺失项标为未验证。
- [ ] 每个 case 的 TileSim、CAModel、msprof 原始产物、派生 metrics 和 L0-L6 对比结果已按目录结构分离保存。
- [ ] 已按 L0-L6 找到首个主导偏差，并记录本轮假设、预期和实际 delta。
- [ ] VF DSL 满足 AIV/MIX task、REG、结构化 loop、单 `ts.vf` 和局部 DAG 硬约束；诊断 placeholder 有三字段和已验证的缺失原因。
- [ ] 严格对比保持 TileSim 与参考端独立；失败未被隐藏或改写 golden。
- [ ] 完整 VF/Vector 性能结论无未建模必需工作，包括 VF 外指令；有缺口则保留 placeholder 和诊断继续运行，局部结果不作为完整精度结论。
- [ ] 前后使用同一真实 VFSim 包、固定 case 和指标口径；成对精度与新增可预测、失败、退化分别列出。
- [ ] 相邻 VF 准备重叠、独立 VF 延迟、VEC busy 和 kernel wall time 分开核对，没有统一扣减启动周期。
- [ ] MTE/VEC 工作时间按事件并集与正确时间语义统计，没有简单累加重叠流水。
- [ ] 典型非退化分支的 Chrome trace 已生成并校验 schema。
- [ ] 已运行目标测试和受影响公共层回归。
- [ ] 未把模拟 latency、stub cycles 或单调性测试宣称为硬件实测精度。
- [ ] 已列出支持分支、限制、近似和已知问题。
- [ ] 已声明完成的分支范围、source-only/compiled-aligned 及结构/功能验证范围；simulator-validated 与 hardware calibrated 分开，未把 CAModel 验证称为硬件校准。
