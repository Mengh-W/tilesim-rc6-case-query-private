# A5 Reg API Costmodel 建模方法

## 适用范围

只在目标 A5/dav_c310/arch35 Ascend C Tensor API 的实现进入 `__simd_vf__`，并使用 `Reg::` API 操作 `RegTensor`、`MaskReg`、`AddrReg` 等寄存器对象时使用本方法。A2/A3 直接 CCE 路径和普通 Ascend C 子 API 递归下探仍按主 `SKILL.md` 执行。

Reg API 是 Tensor API 的内部寄存器编程层，不与公开 Ascend C API、TileOpCode 或单条硬件指令一一对应。典型层级是：

```text
DSL/MIR TileOp
  -> Ascend C Tensor API handler
    -> Reg API lowering
      -> VfLoopOp/VfSegment 模板
        -> reg_api._segment.lower_segment
          -> 后端 VfSegmentEntity -> vfsimulator
```

## 源码闭包

按以下顺序确认源码，不允许只看 API 名称、映射表或 `reg_to_cce.yaml`：

1. 从 `mappings/api_file_index.tsv` 和 `source_api/<category>/<Api>.dav_c310.hpp` 找到公开 Tensor API 的真实 arch 分支。
2. 打开 Tensor API 调用的 `Impl`、模板体和 `__simd_vf__` 函数，记录 loop、repeat stride、tail、Reg 类型和 Reg API 顺序。
3. 对每个 `Reg::Foo` 打开 `official_api/by_arch/dav_c310/basic/reg_compute/Reg.Foo.hpp`，继续读取其 `Impl`、模板分支和最终 CCE intrinsic。
4. 记录影响结构或周期的 dtype、`RegTrait`、`MaskMergeMode`、`LoadDist`、`StoreDist`、post-update、offset、dual-register 和 barrier 分支。
5. 源码不足以选择分支时明确抛出 `NotImplementedError`；不能从其他 dtype、trait 或架构猜测。

## 代码分层

### 公开 Tensor API handler

公开 API 继续放在 `core/backend/tile_op_costmodel/ascend_c_api/<api_lower>.py`，同一个文件中按 `ArchFamily` 区分 A2/A3 和 A5。例如 `Add` 的 dav_c310 handler 负责：

- 校验公开 API 的 operand、dtype、overload 和 arch；
- 计算 `calCount`、`repeatStride`、`repeatTime` 和 tail；
- 创建 UB live-in/live-out 与内部寄存器 Value；
- 调用独立 Reg API lowerer；
- 按源码组装一个完整 `VfSegment`；
- 将模板转换为后端 `VfSegmentEntity` 后放进 `CceInst.vf_entity`；通过 `evaluate_structured_segment()` 或 CCE 求值路径计算整个 VF 的周期。

### 内部 Reg API lowerer

Reg API 放在：

```text
core/backend/tile_op_costmodel/ascend_c_api/reg_api/<reg_api_lower>.py
```

每个 lowerer 只表达对应源码 Reg API 的末级行为和参数，返回可组合的 `VfInstOp`。例如：

```text
Reg::UpdateMask -> predicate leaf 或 VPLACEHOLDER
Reg::LoadAlign  -> VLDS 及 LoadDist/offset/post-update 语义
Reg::Add        -> VADD 及 dtype/trait/merge-mode 分支
Reg::StoreAlign -> VSTS 及 mask/StoreDist/offset/post-update 语义
```

Reg API 默认不新增 DSL、MIR、`TileOpCode` 或 `tile_op_handler`。高阶 Tensor API 调用另一个公开 Tensor API 时仍用 `tile_op_dispatch_cce()`；只有源码直接调用 `Reg::Foo` 时才直接调用相应 Reg lowerer。

## Value 和依赖关系

必须为不同语义对象创建不同 `Value`：

- Tensor API 的 LocalTensor 输入输出映射为 `MemLoc.UB` live-in/live-out；
- `RegTensor` 映射为独立的 `MemLoc.REG` Value；
- `MaskReg`、标量寄存器、地址寄存器也使用独立 Value，并用 `attrs["reg_kind"]` 保留类别；
- load 的 dst 必须与后续 compute 的 src 是同一个 Value 对象；
- compute 的 dst 必须与后续 store 的 src 是同一个 Value 对象；
- mask 的 producer 和所有消费 mask 的计算、写回节点必须共享同一个 Value。

禁止把所有 src/dst 映射为同一个 `acc` 寄存器。那样会丢失多输入依赖、load/compute/store 流水和真实寄存器生命周期。

## 组装和透传 VfSegment

一个源码 `__simd_vf__` 执行单元对应一个结构化 `VfSegment`。loop 和 tail 必须保留，不能先展开成若干孤立 `CceInst` 再分别求值。

以 dav_c310 `Add` count overload 为例：

```python
repeat_stride = vector_bytes // dtype.size
repeat_time = (count + repeat_stride - 1) // repeat_stride

loop_body = [
    lower_reg_update_mask(mask, sreg, dtype),
    lower_reg_load_align(src0_reg, src0_ub),
    lower_reg_load_align(src1_reg, src1_ub),
    lower_reg_add(dst_reg, src0_reg, src1_reg, mask, dtype),
    lower_reg_store_align(dst_ub, dst_reg, mask),
]
segment = VfSegment(
    body=[VfLoopOp(count=repeat_time, unroll=1, body=loop_body)],
    config={
        "source_api": "Add",
        "source_impl": "BinaryContinuousImplTemplate",
        "cal_count": count,
        "repeat_stride": repeat_stride,
        "tail_elements": count % repeat_stride,
    },
)
```

使用 `reg_api._segment.lower_segment` 将源码模板转成带显式 storage、dtype、shape 的 `VfSegmentEntity`。选择一个源码可见的终端 CCE/VInst 作为 `cce_list` 检索锚点，并挂载后端 entity：

```python
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import lower_segment

CceInst(VInst.VADD, dtype=dtype, repeat=repeat_time, vf_entity=lower_segment(segment, dtype))
```

锚点不是第二份待求值指令。`predict_cce_cycles()` 发现 `vf_entity` 后，必须把整个 segment 交给 `predict_vf_latency(segment, arc_config)` 一次性求值并跳过锚点的普通 CCE 计价。

不要把 segment 塞进 `CceInst.args`，也不要虚构 `ASC_VF_CALL` 作为源码不存在的叶子。`CceInst.args` 仍只保存真实 CCE/API 参数。

`tile_op_dispatch_cce()` 返回的结果应满足：

```text
cycles = latency = 0
cce_list[i].vf_entity = 完整后端 VfSegmentEntity
```

父 API 继续 `parent_cce_list.extend(child.cce_list)` 即可透传 segment，不需要手抄子 API 的 Reg 序列。检查 A5 结构时不能只看 `[item.inst for item in cce_list]`，还必须检查 `item.vf_entity`。

## vfsimulator 不支持的末级指令

先确认源码真实 leaf，再确认当前 vfsimulator 是否支持。若源码 leaf 已知但 vfsimulator 不支持，使用 `VInst.VPLACEHOLDER`，并保留真实 src/dst：

```python
VfInstOp(
    VInst.VPLACEHOLDER,
    src=[sreg],
    dst=[mask, sreg],
    config={
        "source_op": "PLT_B32",
        "source_api": "Reg::UpdateMask",
        "reason": "predicate_instruction_not_supported_by_vfsimulator",
    },
)
```

placeholder 会从 vfsimulator program 中过滤，但必须出现在 `metadata["vf_placeholders"]` 中。报告周期时明确区分：

- 已进入主线 vfsimulator 的指令；
- 静态 placeholder 数；
- loop/tail 展开后的动态 placeholder 数；
- 尚需补充的 ISA 周期或硬件校准。

不能用相近 VInst、固定 0 cycle、经验常数或形状拟合静默代替未知 leaf。源码 leaf 本身未知时不要使用 placeholder 猜名称，直接停止该分支并报告源码 gap。

## 分支支持范围

公开 API 源码支持的 dtype/overload 不等于当前 Reg/VF 后端已全部支持。每个分支必须同时满足：

1. Tensor API 模板分支源码已闭合；
2. 所有 Reg API 的 dtype、trait、mask/dist 分支已闭合；
3. 末级 VInst 可由 vfsimulator 求值，或已按规则显式 placeholder；
4. dtype 能被 VF 后端准确表达。

只完成 FP16/FP32 count overload 时，就只接受这些类型和 overload。对 BF16、整数、B64、complex、mask overload 等未闭合分支抛出清晰错误，不要无条件复用 FP16/FP32 的 `VADD` 路径。零 count 应返回空工作，不创建至少执行一次的伪 loop。

## 验证清单

至少验证：

- `tile_op_dispatch_cce()` 返回 0 cycles，但锚点携带非空 `vf_entity`；
- `VfLoopOp.count`、repeat stride 和 tail 与源码公式一致；
- segment 内 Reg API/VInst 顺序与源码一致；
- 两个输入 load 使用不同 Reg Value，compute/store/mask 的对象身份形成正确依赖链；
- 转换后的 vfsimulator payload 保留 load -> compute -> store 依赖；
- 一个完整 segment 只调用一次主线 vfsimulator，锚点不重复计价；
- placeholder 的 `source_op/source_api/reason` 和 loop stack 可诊断；
- 父 API 经 `tile_op_dispatch_cce()` 拼接后仍保留 child 的 `vf_entity`；
- 完整向量、tail、零 count、支持 dtype 和未支持分支分别有测试；
- 至少做一次安装了真实 vfsimulator 的 smoke test，并将结构正确性与硬件精度验证分开报告。

## 禁止做法

- 只生成 `CceInst(VADD)`，再用同一个伪寄存器作为所有 src/dst；
- 把 `UpdateMask/LoadAlign/Add/StoreAlign` 分别作为独立 VF 求值后相加；
- 在父 API 中手抄另一个公开 Tensor API 的 Reg/VInst 序列；
- 为内部 `Reg::Add` 强行增加公开 DSL、MIR、TileOpCode；
- 丢掉 mask、tail、trait、dist、post-update、offset 或 barrier；
- 因 vfsimulator 暂不支持某条指令就静默删除或虚构周期；
- 看到 `reg_to_cce.yaml` 的映射后不再打开实际模板实现。
