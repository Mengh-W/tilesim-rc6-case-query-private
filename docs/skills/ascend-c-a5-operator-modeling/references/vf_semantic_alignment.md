# Vector 与 VF 的工作量、编译边界和周期

当 kernel 含显式 Reg/MicroAPI、使用会展开为 VF 的公开 API，或偏差集中在 Vector 时，沿着源码、编译产物和 VFSim 实际收到的程序核对。只有源码时仍能完成工作量、数值和可用后端的验证。显式 VF 与公开 API 的建模取舍见 [DynamicMxQuant 示例](dsl_modeling_examples.md#显式-vf)。

## 工作量与后端覆盖

1. 对每个可达分支按正常核和尾核分行，从 tiling 推导行数、每行块数、每块有效元素、归约层级、每次 VF 处理的行数及每核动态调用数。单独计 padding、首次初始化、跨块累积、尾批和写回。用以下列记录源码期望，再填 DSL 展开结果。

   | 源函数 / 阶段 | 输入、有效范围、dtype | 操作链、归约层级 | 单次处理量 × 动态次数 | 输出与后继 |
   | --- | --- | --- | --- | --- |
   | 局部归约 | 当前行的当前块 | 局部累加，最后合并各块 | 从 host 分块及行批次推导 | 每行统计量，供归一化读取 |

2. 用数值参考放大漏算的影响。例如 AddRmsNorm 的一个 FP16 分支行宽为 12288，由 8192 和 4096 两块组成。回归刻意改变后 4096 个元素，同时核对归一化结果与加法输出。另检查一条向量指令批量处理多个行结果时，调用数是否随行批次变化。[AddRmsNorm 独立数值验证](../../../../tests/ut/ops/engineering_model/test_add_rms_norm_vf_alignment.py)
3. 跟一条指令穿过 `T.vinst`、lowering、VF IR、canonical program 和实际加载的 VFSim。核对 src/dst 方向、dtype、operand form、predicate、双输出、地址偏移和 append/flush 状态。验证 UB 的读写 effects 能从 VF 传播到事件，并覆盖内部循环和原地更新。用实际输入走 Wrapper，避免仅在手写字符串环境下验证 dtype。[VF 桥接](../../../../core/backend/vf_costmodel/vf_program.py) · [typed state 测试](../../../../tests/ut/core/backend/vf_costmodel/test_vf_dsl_typed_state.py)
4. 对照过滤前的 VF IR 和送给 VFSim 的指令，记录当前包的版本、实际加载路径及性能比较时的包哈希。逐 form 做一次真实调用，检查 `costmodel` 的 model/status、dtype/instruction fallback 和占位诊断。结构单测可固定耗时；性能对比使用真实后端。遇到不支持的 form，先确认是 API、TileSim 桥接还是 VFSim 本身缺失。[VF 建模与运行环境](../../../reference/vf_modeling_and_validation_guide.md)

**缺失指令如何记录。** 若某个必需操作可以保留工作量和依赖，但缺可靠计时，在工程 DSL 中用 `T.vinst.vplaceholder` 指明 `source_op`、`source_api`、`reason`。按分支报告静态占位节点、动态次数、受影响的输出和未计入的周期范围，标为 `partial`。占位可能已在桥接时过滤，因此还要检查原始 VF IR。未知或非法指令、无法构造可信图的分支应明确报错。补公共桥接需按[仓库变更边界](../../../../AGENTS.md#3-变更边界)确认。

**VF 外也有 Vector 工作。** 以 MoE 的 32-bit key/index 排序为例，先查源码实际使用分块排序、归并树还是其他算法。若目标配置覆盖 VBS32/VMS4V2，可在 task 内、VF 外表达 `T.compute.sort_pairs` 或 `merge_pairs`，保留前后处理 VF 对 UB 的依赖。在 trace 中核对 repeat、队列长度、归并层级及 `external_sort_instructions`。已有独立模型计费时去掉同一工作的旧 placeholder 或代理 VF。周期参数的架构适用范围和未覆盖开销见[排序模型](../../../costmodel/a5_external_sort_model.md)及[回归用例](../../../../tests/ut/core/backend/tile_op_costmodel/test_a5_external_sort.py)。

## 从目标二进制核对编译边界

- 保存源码、编译器与 flags、目标 SoC、dtype/tiling 分支、实际 ELF 的哈希。通过 VF 符号、地址、指令字、反汇编和 PC 与源位置的映射，建立“源码 API/helper → 编译后 VF → DSL `vf_id`”对照。同一源码调用可被融合或展开，一个静态 VF 也可能动态执行多次。
- 对每个真实边界检查 live-in/out、寄存器转发、保留的 store、已消除的 reload、predicate、屏障和循环位置。源码接口各有 handler 时，只有编译证据显示它们实际融合，才按对应 dtype、shape、tiling 和编译配置建组合 VF，并处理重复计费。保留原本独立的分支，回归边界两侧的用例。
- 用缩短版 kernel 采 trace 时，对照原始实测 ELF 和缩短版中所有相关 VF（含克隆）的机器码，确认 trace PC、指令字、函数范围及完成事件。短路径的动态次数只覆盖该次执行。解码或采集不完整时，列出已确认的子集与缺失阶段。声明 `compiled-aligned` 时注明覆盖到哪一级指令，以及仍未建模的标量、控制和调度工作。

## 从 VF 指令追到时间偏差

按“工作量 → 实际 VF 分组及数据流 → 指令顺序 → 时序”定位首次差异。先将参考和预测按 core、函数地址与动态调用序号配对，核实 dump 字段的单位和含义。可分别记录 prepare、入队、开始执行、完成和下一个 VF 准备时刻。计算单 VF cycles、每核 VEC busy 区间并集及 kernel wall time 时分别说明统计口径。

例如下一个 VF 在前一个完成前开始准备，只能证明准备窗口有重叠。要认定执行重叠，还需执行窗口证据。要引入 forwarding 或 UB bank 等时序修正，应指出受影响的指令和操作数角色、预期变化的阶段，并用独立 case 检验。固定 VFSim、频率和参考指标后再比较修改前后，结果与覆盖缺口按[性能对比与交付](validation.md#用同一-case-定位偏差)报告。
