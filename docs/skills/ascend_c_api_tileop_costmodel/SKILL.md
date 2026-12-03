---
name: ascend_c_api_tileop_costmodel
description: 从 Ascend C API 源码构建或补全 TileOp Costmodel。Use when Codex needs to add Ascend C API-backed TileOps in TileSim, including DSL/MIR frontend entries, TileOpCode enum entries, recursive lowering to CCE/VInst or A5 Reg API VF segments, architecture-family variants such as A2A3/A5, and tests/docs for the TileOp costmodel path.
---

# Ascend C API TileOp Costmodel构建

输入是目标 Ascend C API、架构与对应实现，输出是源码可追溯的注册、lowering 和 handler。需据已有采样拟合参数时，见[微基准参数建模](../tileop_costmodel_from_microbench/SKILL.md)。需采集新样本验证时，见[真实 NPU 验证](../validate_ascend_c_api_costmodel/SKILL.md)。

## 目标

把一个 Ascend C API 源码实现，转换成 TileSim 中可复用、可下探、可求值的 TileOp Costmodel。最终效果是：前端 DSL/MIR 能表达该 API，`TileOpCode` 能按 Ascend C API 名称检索；A2/A3 后端严格按源码展开为 `CceInst(VInst...)` 列表，A5 的 Reg API 实现严格展开为经模板转换后可随 `CceInst` 透传的后端 `VfSegmentEntity`，并在需要时交给对应 costmodel 求 cycles。

## 入口文件

优先在当前 TileSim 仓内查找这些文件：

- `core/common/tile_op_enum.py`：补 `TileOpCode`。
- `core/frontend/dsl/language.py`：补 `T.compute.<api_lower>()` 等 DSL 空入口。
- `core/frontend/ir/mir/op_defs.py`：补 `ts.<api_lower>` 到 `TileOpCode` 的 MIR schema。
- `core/backend/tile_op_costmodel/ascend_c_api/`：补 Ascend C API TileOp Costmodel。独立 API 使用 API 名称小写的文件；多个 API 共用的基础 VEC 序列保留在 `vector_ops.py`，softmax 的可复用序列保留在 `softmax_steps.py`。
- `core/backend/tile_op_costmodel/tile_op_registry.py`：使用 `tile_op_dispatch(...)` 正常求值，使用 `tile_op_dispatch_cce(...)` 做 TileOp 内部下探。
- `core/backend/tile_op_costmodel/ascend_c_api/cce_costmodel.py`：补 `VInst -> VecOpType` 或其他组件的 CCE costmodel 映射。
- `core/backend/tile_op_costmodel/ascend_c_api/reg_api/`：补 A5/dav_c310 内部 `Reg::` API 到 `VfInstOp` 的 lowering；Reg API 默认不是公开 TileOp。
- `core/backend/tile_op_costmodel/entity.py`：`CceInst.vf_entity` 承载不能拍平为孤立 CCE 的完整 A5 VF 片段。
- `core/frontend/ir/vf/vf_ir.py`、`core/backend/vf_costmodel/vf_program.py`：A5 Reg API 的结构化 VF IR 和主线 vfsimulator 求值入口。
- `core/common/cce_vinst.py`：补 CCE/VInst enum；组件归属放在 `VInst.component`，不要放在 `CceInst`。

可用的源码索引通常在：

- `$API_IMPL_LIBRARY_ROOT/mappings/api_file_index.tsv`
- `$API_IMPL_LIBRARY_ROOT/source_api/`
- `$API_IMPL_LIBRARY_ROOT/official_api/`

其中 `$API_IMPL_LIBRARY_ROOT` 是用户提供或当前工作区可访问的 Ascend C API 实现库根目录；不要在 SKILL 中写死个人机器路径。

先查映射表，再打开对应源码文件。不要只凭报告里的 CCE 摘要实现逻辑。

## 工作流

1. 定位 API 源码
   先用 `rg` 搜 `api_file_index.tsv`、`source_api/`、`official_api/`，确认 API 在目标架构上的源码文件、arch 名称和下游调用链。必须打开源码片段阅读实现，不允许只看 API 名称或统计表。

2. 划定架构分支
   A2A3 通常对应 C220/dav_c220/arch32 系列，A5 通常对应 C310/dav_c310/arch35 系列。不同代际实现放在同一个 API `.py` 文件内，用注释分隔源码来源和 arch 分支；不要为 A2A3/A5 拆成多个同名概念文件。

3. 补 DSL 和 IR
   若前端还没有该 API：
   - 在 `language.py` 补小写 DSL 方法，例如 `def sigmoid(...)`。
   - 在 `op_defs.py` 补 `ts.sigmoid`。
   - 保持前端入口小写；`TileOpCode.value` 使用严格 Ascend C API 名称，例如 `"Sigmoid"`。

4. 补 TileOpCode
   在 `TileOpCode` 的 Ascend C API TileOps 区块新增枚举。枚举名使用大写常量，value 使用源码 API 名称，core_units 只填该 TileOp 自身语义需要的组件。

5. 补依赖 API
   如果当前 API 源码调用其他 Ascend C API，先检查依赖 API 是否已有 costmodel。没有就优先实现依赖 API，下探规则和当前 API 相同。当前 API 里调用已实现依赖时，用 `tile_op_dispatch_cce(child_tile_op, TileOpType.ASCEND_C_API, version=...)` 获取下探后的 `cce_list`，不要手抄依赖 API 的 CCE 序列。如果 A5 源码进入 `__simd_vf__` 并调用 `Reg::` API，改按下文“A5 Reg API 建模”处理，不要把 Reg API 当成普通公开 TileOp。

6. 实现当前 API costmodel
   在 `ascend_c_api/<api_lower>.py` 中注册 handler。函数名和文件名都要能从 API 名称直接看出来，例如 `ascend_c_api_sigmoid` 放在 `sigmoid.py`。基础 VEC handler 保留在 `vector_ops.py`，不另建 `ascend_c_micro_api` 目录或 suite。

7. 验证注册和耗时
   用代表输入检查目标架构下 `ascend_c_api` 实际选中的 handler、版本和预测值，并运行相关测试。

## A5 Reg API 建模

当 dav_c310/arch35 源码包含 `__simd_vf__`、`RegTensor`、`MaskReg`、`AddrReg` 或 `Reg::` 调用时，必须阅读 [references/reg_api_modeling.md](references/reg_api_modeling.md)，按其中的源码闭包、内部 lowering、`VfSegment` 透传和验证方法执行。

核心边界：

- 公开 Ascend C Tensor API 仍由 `DSL/MIR -> TileOpCode -> ascend_c_api/<api>.py handler` 表达；不要默认给每个内部 Reg API 新增 DSL、MIR、`TileOpCode` 或 registry handler。
- 当前源码直接调用的 `Reg::` API 在 `ascend_c_api/reg_api/<reg_api_lower>.py` 中独立 lowering 为 `VfInstOp`，由公开 API handler 按源码顺序组装完整 `VfLoopOp/VfSegment`。
- VF 外部 live-in/live-out 只能是 UB；`RegTensor`、`MaskReg`、标量/地址寄存器必须作为 segment 内部独立 `Value`，不能让多个输入输出共用一个伪寄存器。
- 模板 `VfSegment` 必须经 `reg_api._segment.lower_segment` 转换为带显式 storage、dtype、shape 的后端 `VfSegmentEntity`，再放在 `CceInst.vf_entity` 上随现有 `cce_list` 向父 API 透传。不要把前端 IR 实体直接挂到后端 CCE 上。A5 求值时整个 segment 只调用一次主线 vfsimulator，不能再单独给锚点 `VInst` 计价。
- vfsimulator 不支持但源码已确认的末级指令使用 `VPLACEHOLDER`，必须记录 `source_op`、`source_api`、`reason` 和真实数据依赖；不得静默删除、改成无依据代理或伪造固定周期。

## Costmodel写法

严格按源码实现，不允许杜撰。源码里有 mask、barrier、loop、tail、临时 buffer、API 调用顺序，就在 costmodel 里按同一顺序表达。若源码分支依赖 dtype、shape、count、arch、tail 等性能相关条件，必须覆盖分支；不确定时先标注未支持并抛出明确错误，不要写猜测逻辑。

注意区分“源码调用层级”和“最终 CCE/VInst 层级”。如果源码里调用的是 Ascend C 封装 API，例如 `SetMaskCount()`、`SetMaskNorm()`、`AscendCUtils::SetMask<T>(...)`、`SetVectorMask(...)`、`PipeBarrier<PIPE_V>()`、`ResetMask()`，当前 API costmodel 不能直接把这些调用手写成 `CceInst(VInst.SET_MASK_COUNT)`、`CceInst(VInst.VMASK)`、`CceInst(VInst.PIPE_BARRIER)`。正确做法是先为这些固定封装 API 建立独立 TileOp costmodel，再在当前 API 中按源码顺序构造 child `TileOpEntity` 并调用 `tile_op_dispatch_cce(...)` 获取下探后的 `cce_list`。

反例：

```python
# 错误：Exp 源码调用了 SetMaskCount/SetVectorMask/SetMaskNorm，
# 这里却在 Exp 内直接手写了最终 VInst，破坏了 API 级调用链。
cce_list = [
    CceInst(VInst.SET_MASK_COUNT),
    CceInst(VInst.VMASK, args={"cce_args": [0, count]}),
    CceInst(VInst.VEXP, dtype=dtype, repeat=1),
    CceInst(VInst.SET_MASK_NORM),
    CceInst(VInst.VMASK, args={"cce_args": [-1, -1]}),
]
```

正例：

```python
cce_list.extend(tile_op_dispatch_cce(set_mask_count_tile_op, TileOpType.ASCEND_C_API).cce_list)
cce_list.extend(tile_op_dispatch_cce(set_vector_mask_tile_op, TileOpType.ASCEND_C_API).cce_list)
cce_list.append(CceInst(VInst.VEXP, dtype=dtype, repeat=1))
cce_list.extend(tile_op_dispatch_cce(set_mask_norm_tile_op, TileOpType.ASCEND_C_API).cce_list)
cce_list.extend(tile_op_dispatch_cce(reset_vector_mask_tile_op, TileOpType.ASCEND_C_API).cce_list)
```

只有源码本身直接调用 CCE intrinsic，例如 `vexp(...)`、`vadd(...)`、`pipe_barrier(...)`、`set_mask_count()`，才在当前 API 里直接生成对应 `CceInst`。如果源码调用的是 `PipeBarrier<PIPE_V>()`，必须先走 `PipeBarrier` API 的 costmodel，因为它本身带架构和 pipe 分支，不能在父 API 里拍平猜测。

另一个反例是把 API 名称和模板/枚举参数混进同一个 TileOp 语义里：

```python
# 错误：PipeBarrier 是 API，PIPE_V 是参数。
# 不能在 PipeBarrier 的通用 costmodel 里把 PIPE_V 当特殊 API 分支吞掉。
pipe = tile_op.attrs["pipe"]
if not (arch is ArchFamily.A5 and pipe == "PIPE_V"):
    cce_list.append(CceInst(VInst.PIPE_BARRIER, args={"cce_args": [pipe]}))
```

正确做法是：`TileOpCode` 严格对应 Ascend C API 名称，例如 `PIPE_BARRIER = ("PipeBarrier", [])`；`PIPE_V`、`PIPE_MTE3` 这类只作为 `attrs` 中的源码参数传入，最好用 `CcePipe.PIPE_V` 这类枚举承载，不要散落字符串。`PipeBarrier` costmodel 必须按 `PipeBarrierImpl` 源码实现模板参数和架构分支：某些 arch/pipe 组合会直接 `return`，某些 arch/pipe 组合会生成 `pipe_barrier(pipe)`。不能既把 `PIPE_V` 当成独立 API，也不能让 `PIPE_V` 这个参数消失。

踩坑记录：

- `PIPE_V` 不是 Ascend C API 名称，不应该补成 `TileOpCode.PIPE_V` 或单独文件；它是 `PipeBarrier<PIPE_V>()` 的模板参数，应放在 `TileOpEntity.attrs`，并用 `CcePipe.PIPE_V` 这类枚举值表达。
- `PIPE_V` 也不能因为 A2A3 上某些源码分支 `return` 就被完全删掉。正确结果是：API 调用仍然是 `PipeBarrier`，参数仍然是 `PIPE_V`，只是对应 arch/core 分支的下探 `cce_list` 可能为空。
- 对 `PipeBarrier`、`SetFlag`、`WaitFlag` 这类模板参数控制同步语义的 API，必须打开源码里的 `Impl` 或 `Internal` 函数，逐个 arch/core/pipe 分支复刻。不要只看调用点 `PipeBarrier<PIPE_V>()` 就假设一定有 `pipe_barrier(PIPE_V)`，也不要只看某个架构 return 就推断所有架构都 return。

命名严格参照源码：

- API 名称使用 Ascend C 源码名：`Exp`、`Sigmoid`、`Adds`。
- `TileOpCode.value` 使用源码 API 名称，不用随意改成小写。
- Python 文件名使用 API 名称小写：`exp.py`、`sigmoid.py`、`adds.py`。
- 同一 API 的不同代际实现放同一个文件，用注释注明 `dav_c220/A2A3`、`dav_c310/A5` 和源码路径。

保持 `TileOp` 入参精简。只从 `TileOpEntity` 的输入输出 tensor、shape、dtype、context 中读取性能相关信息。不要为了追踪展示把 `name`、`source`、`row` 这类非 CCE 入参塞进 `CceInst.args`。确实影响性能但当前没有结构化字段的参数，可以放在统一扩展属性里，例如 `attrs` 或已有的 op attrs；不要分散发明字段。

`CceInst.args` 只放真实 CCE/API 语义参数，例如：

- mask 参数：`{"cce_args": [0, cols]}`。
- scalar 参数：`{"scalar": -1.0}`。
- stride/repeat 参数：仅当源码 CCE 调用显式需要并影响建模时保留。

`CceInst` 不放 `component`。组件由 `VInst.component` 决定。新增底层指令时，先补 `core/common/cce_vinst.py`，再补 CCE costmodel 映射。

## 调用规范

正常求值入口：

```python
result = tile_op_dispatch(tile_op, TileOpType.ASCEND_C_API)
```

TileOp 内部下探入口：

```python
lowered = tile_op_dispatch_cce(child_tile_op, TileOpType.ASCEND_C_API, version=1)
cce_list.extend(lowered.cce_list)
```

不要在业务代码中调用 `tile_op_dispatch(..., evaluate=False)`；下探只用 `tile_op_dispatch_cce(...)`。

独立 CCE 求值：

```python
cost = predict_cce_cycles(tile_op.context.arc_config, cce_list, barrier=tile_op.context.barrier)
latency.cycles = cost.cycles
latency.latency = cost.cycles / tile_op.context.arc_config.aiv_clock_freq
```

先构造一次 `TileOpLatency(latency=0, cycles=0, unit_latency={}, cce_list=cce_list)`。如果当前层需要求值，再填 `cycles/latency/unit_latency`。这样 `evaluate_cce=False` 和正常求值路径结构一致。

## 源码下探规则

遇到 API 调用链时按以下顺序处理：

1. 当前源码直接调用 CCE/VInst：直接生成 `CceInst`。
2. 当前源码调用已实现 Ascend C API：构造 child `TileOpEntity`，调用 `tile_op_dispatch_cce(...)`，按源码顺序拼接 child `cce_list`。
3. 当前源码调用未实现 Ascend C API：先实现该依赖 API 的 DSL/IR/Enum/Costmodel/测试，再回到当前 API。
4. 当前源码调用 `Reg::` API：到 `official_api/by_arch/<arch>/basic/reg_compute/` 查源码链路，确认最终 CCE 指令；不要只靠 `reg_to_cce.yaml`。然后按 [references/reg_api_modeling.md](references/reg_api_modeling.md) 构建完整 VF 片段，不要退化成单寄存器的孤立 CCE 求值。
5. 当前源码存在 arch 分发：分别阅读目标 arch 源码。不要把 dav_c220 逻辑套到 dav_c310，除非源码确实相同。

## 测试要求

至少补以下测试：

- 正常 `tile_op_dispatch(...)` 会产生正 cycles 和正确 `unit_latency`。
- `tile_op_dispatch_cce(...)` 只返回 `cce_list`，`latency/cycles/unit_latency` 为 0。
- A2/A3 的 `cce_list` 中 `VInst` 顺序严格匹配源码关键路径；A5 Reg API 模型还要检查 `CceInst.vf_entity` 内的 loop、Reg API/VInst 顺序、寄存器身份和依赖边。
- `CceInst.args` 不含调试字段，如 `name/source/row`。
- 若新增 DSL/MIR，测试 `ts.<api_lower>` 映射到正确 `TileOpCode`。

常用验证命令：

```bash
PYTHONPATH=. pytest tests/ut/core/backend/tile_op_costmodel/test_ascend_c_api.py
```

如果改了前端或 enum，再跑相关 frontend/MIR/registry 测试。完成前必须说明哪些测试已跑、哪些没跑。
