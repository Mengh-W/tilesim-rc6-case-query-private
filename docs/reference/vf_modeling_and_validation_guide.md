# TileSim VF 建模与校验指南

本文说明 A5 / Arch35 向量函数（VF）的 Python 接入链、输入描述、验证和安装。
当前配套版本是本仓库 `third_party/wheels/vfsimulator-0.5.0-py3-none-any.whl`。

该构建来自 `wch/VfSim-tilesim` 的 `a4d313f`，配套版本为 `0.5.0`。
该提交的上游 `pyproject.toml` 仍声明 `0.4.0`；本仓配套包按约定在构建目录中
将版本设为 `0.5.0`，Python 实现直接使用该提交，没有叠加本地实验补丁。
包含上游 EXU 向量/谓词独立写回修正，以及 Canonical 循环无关指令外提、
PLT 更新计数的 Scalar 循环依赖处理。不包含 AddRmsNorm 实验工作树的 DSL 改动。
VFSim 源码使用重构后的 Python 核心与 `api/tilesim` 适配器；这里不涉及 native/C++ 路径。

算子侧的编译对齐路径通过 DSL 表达实际 VF 分组和指令依赖，
不改变后端时序参数，也不扣减相邻 VF 的启动开销；适用范围见第 4.1 节。

## 1. VFSim 如何接入

TileSim 表达 VF 指令、循环、内存屏障及操作数信息；VFSim 将这些信息转换成
`CanonicalVfInfo`，构造值版本和依赖关系，再调用 Python 核心预测周期。

```text
TileSim
  T.vf / T.vinst / T.membar
    → dsl_to_mir：ts.vf 内保存 VfSegment（VfInstOp / VfLoopOp / VfMembarOp）
    → EventEval：MirCostModelDurationProvider._estimate_vf
    → _bind_vf_segment：绑定外层参数、shape 和 region，保留 VF 局部循环变量
    → vf_segment_to_entity：后端 VfSegmentEntity + values 类型表
    → predict_vf_latency → vf_ir_to_vfsim_program：构造 VfSimProgram 对象
VFSim
    → predict_from_program(model="mainline")
    → program_to_canonical：按 Catalog 校验、生成内存访问和 CanonicalVfInfo
      （复用 ValueVersioningPass 构造定义版本、生产者和循环依赖）
    → CoreVfCostModel.run_vf_info：主线 Python 核心预测
    → 返回 cycles = vf_end_cycle
TileSim
    → cycles / arc_config.clock_freq → VEC 时长 → EventEval 调度结果
```

关键代码：

| 职责 | 路径（相对各自仓库） |
|---|---|
| DSL lowering | TileSim `core/frontend/dsl/ast_to_mir.py` |
| 前端 VF IR | TileSim `core/frontend/ir/vf/vf_ir.py` |
| 运行参数绑定、计价入口 | TileSim `core/backend/evaluation/duration_provider.py` |
| 后端类型与 program 构造 | TileSim `core/backend/vf_costmodel/entity.py`、`vf_program.py` |
| program → canonical | VFSim `api/tilesim/adapter.py` |
| 预测入口 | VFSim `api/tilesim/predict.py`、`core/simulator.py` |
| 指令签名和 form 规则 | VFSim `configs/instruction_catalog.json` |

安装包中的 API 位于 `vfsimulator.api.*`，避免与 TileSim 的 `core` 包重名。
TileSim 直接传 `VfSimProgram` 对象，不经过 payload 字典，也不解析 CCE 文本。
`CanonicalVfInfo` 的生成属于 VFSim；TileSim 不需要自行构造 SSA 定义或生产者编号。

### 1.1 名字、类型与输入输出角色

例如 `vadd(dst, src0, src1)`，program 中是 `dst=["dst"]`、`src=["src0", "src1"]`。
`values` 以这些名字为键，保存各操作数的类型信息。`value_id` 就是这里的操作数名字，
不要求特殊编号，也不靠 `V_`、`mem_` 前缀判断存储位置。

| 信息 | 从哪里来 | 用途 |
|---|---|---|
| Register / UB | DSL 的 `T.alloc.reg` / `T.alloc.ub`（原有输入层已记录） | 确定寄存器或内存访问 |
| PredicateRegister | 结构化输入显式声明 `storage="PredicateRegister", dtype="bool"` | 独立谓词寄存器及数据依赖 |
| Scalar | `T.scalar(...)` 或显式 `scalar=` / `shift=` 参数 | 前者仅声明类型/依赖（不初始化）；后者传递指令立即数，不产生张量读写 effects |
| dtype、shape | 分配声明；标量常量由输入层确定类型 | form 校验、访问范围 |
| src / dst | 当前 DSL 约定：首个位置参数为 dst，其余为 src | 读写方向和数据依赖 |
| storage_object_id | UB 分配来源；直接构造 entity 时由调用者提供 | 识别多个视图共享的底层存储 |
| offsets、storage_shape | UB 切片逐维元素偏移和原始分配 shape | VFSim 计算展平后的 affine 元素地址 |

前端指令暂时保存 `Value` 对象，以携带名字及属性；转成后端/program 后，指令只引用名字，
属性集中在 `values`。同名且元数据相同可以复用，同名但元数据冲突会报错，不自动改名。
缺少存储或 dtype 会报错；任意前缀的名字都不能代替类型声明。

UB 偏移是**元素索引**，不是字节地址。共享 buffer 的视图应保持相同 storage_object_id。
shape/storage_shape 在提交 VFSim 前必须解析成整数；offset 可以保留 VF 局部循环变量的
仿射表达式。当前不声称支持任意非连续 stride。

### 1.2 其他入口及精度边界

A5 Ascend C API 的完整 VF 建模（如 `ascend_c_api/add.py`）直接创建后端
`VfSegmentEntity`，然后走同一个 program 和预测入口，不必先造前端 IR。

`ascend_c_api/cce_costmodel.py::_a5_vf_cycles` 是另一条简化计时路径：
`CceInst` 只有指令、dtype、repeat、args，没有真实寄存器 src/dst，因而使用
`a5_vf_acc` 表达单条依赖链。二元操作把同一个 acc 放进两个源位置，只是补齐两个
参数槽；它不能恢复原始程序的寄存器分配或独立指令并行度。需要真实数据流时应使用
完整 VF 输入。这次不改变该近似模型。


### 循环无关指令外提（0.5.0 配套包）

现有 `VfSimProgram → CanonicalVfInfo → 核心预测` 路径自动运行外提 pass，
TileSim 无需手工移动指令，也无需增加调用参数。只有 Catalog 标为纯计算、
输入在目标循环中不变、且循环次数确定为正的指令才可外提。

- 循环内固定 PSET 可以外提；读取不变输入计数的 PLT 可以外提。
- 若 PLT 的更新计数输出被下一轮读取，它有循环依赖，必须保留在循环内。
  调用方应显式提供 predicate 和更新计数两个输出，不能省略反馈来强行获得外提。
- 固定地址 LOAD、STORE、Membar、volatile 操作不会因为地址或参数固定而外提。
- 外提后的值生命周期和后续依赖由 VFSim 维护；返回的
  `raw.compiler_optimization_stats` 可查看实际移动的指令。

上游 Canonical 输入支持 `source.compiler_optimized=true` 跳过外提。
当前 TileSim 的 `VfSimProgram` 桥接没有额外开放该来源字段；若以后需要输入已编译的
逐指令序列，或表达复杂的循环内 scalar 赋值/归纳变量依赖，应另行核对并补齐对应
元数据透传。本次验证覆盖现有结构化输入及明确的计数反馈，不代表所有新 scalar
表达式字段已在 TileSim 前端开放。

## 2. VF 输入应该怎么写

VF 放在 AIV task 内。GM 与 UB 之间的搬运写在 VF 外；VF 内使用寄存器指令、
`T.serial` 和显式屏障，不能用 `T.compute` 或 `T.copy` 替代寄存器指令流。

以下是可独立验证桥接和预测的完整示例。保存为仓库根目录 `vf_smoke.py` 后运行
`python vf_smoke.py`；由于 DSL 使用源码解析，请保存成文件，不要直接粘进交互终端。
示例 UB 输入视为 VF 外部输入，未包含完整算子的 GM 搬运。

```python
from tilesim import T
from core.arch.loader import load_arc_config
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.vf_costmodel.vf_program import vf_segment_to_entity, predict_vf_latency


@T.prim_func
def kernel():
    with T.task("vec", grid=(1,), core_type="AIV"):
        src = T.alloc.ub((64,), "float32")
        dst = T.alloc.ub((64,), "float32")
        x = T.alloc.reg((64,), "float32")
        y = T.alloc.reg((64,), "float32")
        with T.vf(vf_id="ScaleAdd"):
            T.vinst.vlds(x, src)
            T.vinst.vmuls(y, x, scalar=0.5)
            T.vinst.vadds(y, y, scalar=1.0)
            T.vinst.vsts(dst, y)
            T.membar("VST_VLD")
            T.vinst.vlds(x, dst)


task = dsl_to_mir(kernel).funcs[0].body[0]
vf = next(node for node in task.body if getattr(node, "op", None) == "ts.vf")
segment = vf_segment_to_entity(vf.attrs["_vf_root"])
result = predict_vf_latency(
    segment,
    load_arc_config("950PR_9599"),
    out_dir="output/vf_smoke",
    dump_trace_path="output/vf_smoke/canonical.json",
)
assert result.cycles > 0
print("VF cycles:", result.cycles)
```

`canonical.json` 是 canonical 输入 JSON，不是 Chrome 时间线。
正常 EventEval 路径可以在 `T.vf` 上设置 `vfsim_out_dir` 和
`vfsim_dump_trace_path`；同一路径会被后续预测覆盖，分析多段 VF 时应使用不同路径。

### 2.1 当前参数约定（尚未改为 Catalog 解析）

```python
T.vinst.vadd(dst_reg, src0_reg, src1_reg)
T.vinst.vlds(dst_reg, src_ub)
T.vinst.vsts(dst_ub, src_reg)  # TileSim 当前是 dst 在前
T.vinst.vdup(dst_reg, scalar=1.0)
T.vinst.vmuls(dst_reg, src_reg, scalar=-0.5)
T.vinst.vadds(dst_reg, src_reg, scalar=EPSILON)
T.vinst.vshrs(index_reg, index_reg, shift=8)
```

多输出、谓词和可更新计数可显式表达，仍采用 TileSim 的 dst 在前约定：

```python
mask = T.alloc.reg((64,), "bool", storage="PredicateRegister")
remaining = T.scalar(count, dtype="uint32")
with T.vf():
    for i in T.serial(T.ceildiv(count, 64)):
        T.vinst.plt((mask, remaining), remaining, form="b32")
        T.vinst.vlds(reg, src[i * 64:i * 64 + 64])
        T.vinst.vmuls(reg, reg, scalar=0.5, predicate=mask)
        T.vinst.vsts(dst[i * 64:i * 64 + 64], reg, mask)
```

`predicate=` 放到 program.src 最后；即使它在 `scalar=` 之前书写，参数顺序也不变。
`T.scalar(value, dtype=...)` 仅声明有类型的标量操作数，用于表达指令读写依赖。
`value` 在前端记录为 `Value.attrs["expr"]`，不作为初值传到 VFSim 的 values 或 params；
例如 `T.scalar(127)` 不表示后端已将计数初始化为 127。它不生成标量赋值指令、
标量管线耗时或向量寄存器分配，也不能代替指令的显式 `scalar=` / `shift=` 立即数。

在 VF 循环体内写 `T.scalar` 仍只是 lowering 时的声明，不生成每轮重置指令。
需要每行重置计数或依赖实际标量值决定谓词/控制流时，当前接口不具备该初始化语义，
必须单独记录覆盖限制；不能据此宣称数值执行或循环内重置已对齐。
VFSim 0.5.0 支持显式 PLT Scalar 输出的循环依赖，这与传递初值或每轮重置是不同能力。
上例表达 PLT 的读写反馈及向量指令依赖，不能作为标量初值执行的验证。

标量必须在输入描述中补齐，VFSim 不生成默认标量。寄存器和 UB 必须分别声明，
不能用 UB 临时量冒充寄存器。加载和转换前后 dtype 应与真实源码一致，例如先加载到
float16 寄存器，再 `vcvt_f16_to_f32` 到 float32 寄存器。

真实比较指令必须写入 `PredicateRegister/bool`，消费方在 src 中引用该谓词名字。
VFSim 按 Catalog 推导比较的数据精度，不使用 bool 目标作为 form。完整结构化写法见 2.4。
普通 `Register/bool` 不会自动变为谓词寄存器；旧式 mask 忽略路径仍是兼容计时，不能代表
真实谓词模型。包含 PredicateRegister 的 VF 必须提供每条指令要求的 predicate 输入及生产者。

一般 config 作为来源注释传递；`catalog_mode` 用于选择明确的 Catalog 指令变体，
例如双结果加载 `DINTLV_B32`。普通地址可以通过 UB 切片描述；POST_UPDATE 必须使用
结构化的 `memory_accesses`（下面 2.5 节），不能放入 config/attrs 冒充普通注释。
非对齐访问仍需提供 VFSim 要求的对齐状态，不能直接把未知语义的 placeholder 改成可执行指令。

### 按指令名和 form 查 VFSim Catalog

`T.vinst.<mnemonic>` 的名称先按 TileSim 的 `VInst` 解析。VFSim 再按指令、数据类型或位宽（form）及访存变体（`catalog_mode`）校验操作数。下表列出三个常用查法，完整条目可从仓库配套的 VFSim 包按名称读取。[TileSim 指令名](../../core/common/cce_vinst.py) · [配套版本](../../requirements-vfsim.txt)

| DSL 名称 | 示例 form / 变体 | DSL 调用 |
| --- | --- | --- |
| `T.vinst.vmuls` | `fp32`，标量乘 | `T.vinst.vmuls(dst, src, scalar=0.5)`；有显式谓词时加 `predicate=mask`。 |
| `T.vinst.plt` | `b32`，返回谓词和剩余计数 | `T.vinst.plt((mask, remaining), remaining, form="b32")`。 |
| `T.vinst.vlds` | `fp32`、`DINTLV_B32`，双结果载入 | `T.vinst.vlds((dst0, dst1), src_ub, catalog_mode="DINTLV_B32")`。 |

在已安装配套 wheel 的环境中，普通指令直接读取条目的 `forms` 和 `signature`。查询访存变体时，从 `memory_modes` 选择对应条目，例如 `VLDS/DINTLV_B32` 的签名有两个目的寄存器。

对于转换指令，条目含有 `specializations` 时才按源和目标 dtype 选择具体指令，例如 `VCVT/f16_to_f32` 指向 `VCVT_F16_TO_F32`，签名为 `conversion_mask_part`。`VMULSCVT`、`VPACK`、`VUNPACK` 自身定义了 `forms` 和 `signature`，查询时将 `variant` 设为 `None`。

```python
import json
from importlib.resources import files

path = files("vfsimulator").joinpath("configs/instruction_catalog.json")
catalog = json.loads(path.read_text(encoding="utf-8"))
instructions = catalog["instructions"]
for opcode, variant in [("VLDS", "DINTLV_B32"), ("VCVT", "f16_to_f32"), ("VMULSCVT", None)]:
    entry = instructions[opcode]
    if "specializations" in entry:
        choices = entry["specializations"]
        print(opcode, "可选转换", list(choices))
        if variant is None:  # 只列出可选的源/目标类型组合
            continue
        entry = instructions[choices[variant]]
    elif variant is not None:
        print(opcode, "可选访存变体", list(entry["memory_modes"]))
        entry = entry["memory_modes"][variant]
    signature = entry["signature"]
    print(opcode, variant, entry["forms"], signature, catalog["signatures"][signature])
```

### 2.2 循环、切片和屏障

```python
with T.vf():
    for row in T.serial(2):
        T.vinst.vlds(reg, buf[row:row + 1, 2:6])
        T.vinst.vsts(out[row:row + 1, 2:6], reg)
    T.membar("VST_VLD")
```

内层循环使用从 0 开始、步长 1 的 `T.serial(count, unroll=K)`；需要与源码的次数和
展开方式一致，并遵守 VFSim 当前核心的展开限制。外层 tiling 参数由 EventEval 绑定；
VF 局部循环变量保留给 VFSim。切片保留底层分配 shape，避免用视图宽度错误计算行跨度。

`T.membar()` 默认为 `VST_VLD`，也可写 `T.membar(barrier="VLD_VST")`
或编译后连续存储所需的 `T.membar("VST_VST")`。
枚举统一定义在 `core/common/entity.py::VfMembarType`，取值为 `VST_VLD`、`VST_VST`、`VLD_VST`。
它们作为独立有序节点经 `VfMembarOp → VfMembarEntity → VfSimMembar` 传递，
可出现在循环内，不进入 values 表。`has_barrier` 配置不能代替指令间的显式屏障，
`has_barrier=False` 也不会删除已写出的 membar。

#### VF 对外可见的内存访问

Lowering 会收集 VF 及其嵌套循环中对 UB 等内存的读写。VF 内先写入再读出的缓冲区仍是该 VF 对外的写目标，后续 DMA 要等待写入完成。对同一区域原地更新时同时保留读和写。寄存器、标量和谓词临时量只在 VF 内部传递。`LOAD_LAYOUT`、`STORE_LAYOUT` 仅描述布局，谓词存储 `PSTU`、`VSTAS` 则写入第一个内存操作数。[内存依赖回归](../../tests/ut/core/frontend/dsl/test_vf_memory_dependencies.py)

双缓冲的 VF 可通过 `T.vf(bound_memory_regions=True)` 结合循环边界推导访问区间，包括固定正除数的取模表达式。相邻槽的区间互不重叠时允许提前搬入下一块，复用同一槽时继续保留 RAW、WAR 和 WAW 依赖。无法求界的表达式使用保守区间。[双缓冲区间回归](../../tests/ut/core/frontend/dsl/test_vf_double_buffer_bounds.py)

### 2.3 Placeholder 与 fallback

无法完整建模的操作保留现有显式 placeholder：

```python
T.vinst.vplaceholder(
    dst_reg, src_reg,
    source_op="VSQRT", source_api="Sqrt",
    reason="sqrt_not_in_vfsimulator",
)
```

placeholder 保存在 TileSim 中，并在 `OperatorResult.tuning_result["costmodel_placeholders"]`
记录；送入 VFSim 前过滤，**其耗时没有计入预测**。参数未知时也应说明缺少的信息，
不要擅自用另一条指令或标量值替代。

现有 `EvalConfig(allow_vf_fallback=True)` 仅在 VFSim 导入失败时启用简化计数计时，
默认关闭，只用于本地结构检查。合法性错误（缺操作数、dtype 不支持等）不会被这个
开关吞掉。它与单条指令的 placeholder 不同；本次不新增 fallback 机制。

### 2.4 结构化输入：谓词依赖和多输出（0.3.0）

本次改动面向 MLIR adapter 等调用方构造的 `VfSegment/VfInstOp`，以及直接构造的
`VfSegmentEntity`，不改变现有 DSL 位置参数规则，也不实现 MLIR opcode 转换。

下面的完整示例可保存为 `vf_predicate_smoke.py` 并在仓库根目录运行：

```python
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp, VfSegment
from core.backend.vf_costmodel.vf_program import vf_segment_to_entity, vf_ir_to_vfsim_program
from vfsimulator import predict_from_program


def value(name, storage, dtype, **attrs):
    return Value(name, attrs={"storage": storage, "dtype": dtype, **attrs})


mask = value("mask", "PredicateRegister", "bool")
pred = value("pred", "PredicateRegister", "bool")
x = value("x", "Register", "float32")
y = value("y", "Register", "float32")
buf = value("buf", "UB", "float32", shape=[128])
segment = VfSegment(body=[
    VfInstOp(VInst.PSET_B32, dst=[mask]),
    VfInstOp(VInst.VLDS, src=[buf], dst=[x]),
    VfInstOp(VInst.VCMP_GT, src=[x, x, mask], dst=[pred]),
    VfInstOp(VInst.VSEL, src=[x, x, pred], dst=[y]),
    VfInstOp(VInst.VSTS, src=[y, mask], dst=[buf]),
])
program = vf_ir_to_vfsim_program(vf_segment_to_entity(segment))
result = predict_from_program(program, out_dir="output/vf_predicate_smoke")
assert result["cycles"] > 0
print(result["cycles"])
```

契约如下：

- `storage="PredicateRegister"` 与 `dtype="bool"` 必须显式给出；可同时带
  `mem_loc=MemLoc.REG`，表示寄存器位置中的谓词类别，不能与 UB 位置混用。
- 直接构造 `VfValueEntity` 时使用 `VfStorageKind.PREDICATE_REGISTER`。
- 生产者写 dst，消费者读同名 src。TileSim 不增加独立依赖边，VFSim 根据指令/循环顺序
  构造值版本和依赖。谓词作为寄存器数据流保留，不产生外部张量读写 effects。
- 未定义谓词、缺 mask、错误的谓词 dtype/storage 会报错。不会根据名字、bool dtype
  猜测谓词类型，也不会自动补造 PSET。生产者仍需按真实源码建模。
- PSET 的 bool 类型不会成为整段 VF 的默认向量精度；会选择后续的数据操作数精度，
  无数据操作数时使用原有 fp32 默认值。
- 指令名补齐到同步版本 Catalog，包括 PSET、比较标量系列 VCMPS、PAND/POR、MOVVP、
  VINTLV/VDINTLV 等；uint16/uint8 类型别名也已补齐。枚举声明名称和类别，不复制参数签名表。

双结果使用现有 dst 列表，源数据和 `catalog_mode` 原样透传：

```python
VfInstOp(VInst.VLDS, src=[buf], dst=[x, y],
         config={"catalog_mode": "DINTLV_B32"})
VfInstOp(VInst.VINTLV, src=[x, y], dst=[x, y])
```

`VLDSX2` 不加入底层指令枚举。MLIR adapter 应先将其转换为上面的 `VLDS` 形式；
不在 TileSim VF 后端或 VFSim 中做别名转换。双输出和 predicate 参数已由输入层拆分，
后端无需重新根据参数位置猜测角色。

**现有算子迁移边界**：本次未批量改写算子 DSL 或 CCE 单依赖链模型。例如
`ops/eng/lightning_indexer/a5/dsl.py` 的旧 `vcmp_eq(key_reg,key_reg,key_reg)` 将比较结果
写入 int32 普通寄存器，仍需按真实源码补齐谓词输出、mask 和其生产者，才能使用新比较模型。
原 `UpdateMask` placeholder 也不会自动变为已建模指令。仅升级 wheel 不代表这些调用已迁移。

### 2.5 POST_UPDATE 地址访问与 Ascend C API 适配边界

`VfInstOp` 和 `VfInstEntity` 都支持 `memory_accesses`，元素类型定义在
`core.common.entity.VfMemoryAccess`。例如为一个 UB 加载指定读取后递增的指针：

```python
from core.common.entity import VfMemoryAccess

load = VfInstOp(VInst.VLDS, src=[buf], dst=[x], memory_accesses=(
    VfMemoryAccess(
        value_id=buf.name, access_kind="read", offset=0, span=64,
        address_state_id="src_ptr", update_mode="post_update",
        post_update_delta_bytes=256,
    ),
))
```

- `value_id` 必须对应当前指令引用的 UB operand 名字；store 使用 `access_kind="write"`。
- TileSim `VfMemoryAccess` 输入的 `offset`、`span` 单位是元素，`post_update_delta_bytes` 单位是字节。
  VFSim 0.4.0 会根据 Catalog 转换为 canonical 所需的地址单位；读取 canonical 时必须
  同时检查 `address_unit_bytes`。例如 `VLDS(DINTLV_B32)` 使用 `span=512`、
  `address_unit_bytes=1` 表达 512 字节，等价于 128 个 FP32 元素。不能将所有 span 都解释为字节。
  显式 offset **覆盖** UB view 的偏移，不会与切片偏移再次相加。
- `address_state_id` 是指针状态名字，不是 UB allocation 名字；共享同一指针状态的访问
  使用同一名字，让 VFSim 建立地址更新依赖。
- POST_UPDATE 必须同时提供状态名和更新量；更新量为 0 也必须显式给出。
  offset/span/更新量支持表达式，EventEval 先绑定外层参数，VF 内循环变量留给 VFSim。
- 调用链：`VfInstOp.memory_accesses` → `VfInstEntity.memory_accesses` →
  `VfSimInst.memory_accesses` → canonical operand 的 `memory_access` → VFSim 核心。
- 将 `address_state_id`、`update_mode`、`post_update_delta_bytes` 或 `memory_accesses`
  写入 config/attrs 会明确报错，避免更新语义被静默丢弃。没有显式访问记录的普通 UB 输入
  继续按原切片方式建模。当前 Python DSL 不自动从任意 config 推导该结构。

#### MLIR adapter 的字段提取契约

下表描述需要提取的**语义信息**，不是某个 MLIR dialect 的固定 attribute 名称。
具体 op、operand 位置和属性名需由该 dialect 的 adapter 按其定义映射；当前增加的
结构体和参数绑定逻辑本身不实现这项 MLIR 转换。

| TileSim 字段 | MLIR adapter 应读取/追踪的信息 | 注意事项 |
|---|---|---|
| `value_id` | load/store 的内存 operand 对应的 TileSim UB Value | 必须与本指令 src/dst 中的名字一致，不填指针状态名。 |
| `access_kind` | 内存 operand 的读写角色 | load 的 UB 源为 `read`，store 的 UB 目标为 `write`。 |
| `offset` | 地址计算、view/subview 偏移及指令显式偏移 | 按布局/stride 计算所需的线性元素偏移；若源单位为字节，按元素大小换算。显式值覆盖 view 偏移，不再自动叠加。默认 0 也不会继承 view 偏移。 |
| `span` | 指令访问类型和变体定义的访问范围 | 单位为元素，不是 buffer 总大小或指针更新步长；可为 `None`，由 VFSim Catalog 根据 opcode/form/catalog_mode 补齐。 |
| `address_state_id` | 指针的连续更新数据流，包括循环携带的指针状态 | 同一指针更新链复用稳定名字；不能直接按 UB allocation 合并不同指针，也不能把同一更新链的每个 SSA 版本误当独立状态。 |
| `update_mode` | 源指令是否具有访问后更新的语义 | 仅支持 `none` / `post_update`；普通地址偏移不意味着指针更新。 |
| `post_update_delta_bytes` | 指针更新的 operand/attribute 或按指令定义解码出的更新量 | 单位为字节；源为元素步长时乘以元素字节数。不要直接用 span 推断更新量。 |

例如，假设 MLIR 语义是：在一个连续 fp32 UB buffer 的 `row * 64` 元素偏移处
读取 64 个元素，随后将同一逻辑指针推进 `step_elements` 个元素。adapter 可以生成：

```python
VfMemoryAccess(
    value_id="buf", access_kind="read",
    offset="row * 64", span=64,
    address_state_id="src_ptr", update_mode="post_update",
    post_update_delta_bytes="step_elements * 4",  # fp32 每元素 4 字节
)
```

`row=2, step_elements=64` 时，EventEval 将 offset 绑定为 128，更新量绑定为 256；
这些字段随后送给 VFSim。参数绑定只替换表达式，不执行指针更新，也不会从更新量
自动补出下一条指令的 offset；adapter 仍须准确描述各次访问的地址表达式。

对于 `DINTLV_B32` 等变体，adapter 还须传入 `config["catalog_mode"]` 和正确的
输出列表；地址结构不能代替指令变体信息。访问范围由对应变体决定，不可统一假定
所有 VLDS 都只访问一个普通向量宽度。

无法从源 IR 恢复指针状态、更新量或布局时，应明确报出缺失信息，或按现有约定保留
placeholder；不能用默认值构造看似完整但丢失语义的可执行 POST_UPDATE 指令。

**Ascend C API 适配边界**：本次只提供显式 VF 的谓词类型、依赖传递和结构化地址接口，
不在 CCE 单指令计时层新增 Compare 专用 VF 展开，也不凭空补入 PSET 生产者。
A5 Ascend C Compare 的完整 VF 组装由 Ascend C API 开发人员负责：需描述真实的输入、
谓词生产者、比较结果及后续消费者，再整体交给 VFSim 预测。

当前原有 Compare 入口仍使用普通向量寄存器表示比较输出，缺少所需谓词元数据，
调用真实新版 VFSim 时仍会报错。这是明确保留的待适配问题，不表示显式 VF 中的
比较指令不受支持；完整显式输入的用法与测试见 2.4 节和 `test_vf_predicates.py`。
`test_ascend_c_api_full_coverage.py` 中使用替代预测函数的用例仅验证展开，不能据此
认定原有 Compare 入口已能通过真实 VFSim。其他算子 DSL 的迁移边界仍如 2.4 节所述。

## 3. 怎么测试

先按第 5 节安装配套 wheel。以下命令在 TileSim 仓库根目录执行，`python` 指向安装了
该 wheel 的环境（WSL 可直接用 `.venv/bin/python`，Windows 用 `.venv\Scripts\python.exe`）。

```bash
python -m pytest -q tests/ut/core/backend/vf_costmodel
python -m pytest -q tests/ut/core/backend/tile_op_costmodel/test_a5_reg_add.py tests/ut/core/pipeline/tilesim_eng/test_dsl_to_mir_eng_sim.py tests/ut/core/backend/tile_op_costmodel/test_ascend_c_api_full_coverage.py
python vf_smoke.py
python vf_predicate_smoke.py
```

| 验证层 | 重点 |
|---|---|
| `test_vf_lowering.py` | DSL/后端/program 结构、预测参数、placeholder 和缺包路径；部分测试使用 stub |
| `test_vf_scalar.py` | 显式 scalar、缺参拒绝、切片地址、VF 局部变量；含真实 canonical 转换 |
| `test_vf_predicates.py` | 真实谓词依赖、循环、非法输入、双结果加载/交错指令与 Catalog 名称覆盖 |
| `test_vf_membar.py` | 两种屏障、顺序、嵌套循环和非法输入 |
| 完整 smoke 示例 | 已安装 wheel 的实际 Python 核心预测及 canonical JSON 输出 |

0.5.0 配套包在 TileSim `03b51233` 基础上隔离安装验证：原有 VF costmodel、
A5 ADD 和 DSL→MIR→工程仿真测试 **84 项通过**；新增
`test_vf_loop_invariants.py` 的 **3 项通过**，覆盖固定 PSET 外提、不变输入的 PLT
外提，以及 PLT 循环计数反馈保留，并检查访存次数不变。
上游循环外提、值版本化、CCE parser、EXU、Program API、包与集成测试
**106 项及 70 项 subtests 通过**。包源码同步与仓库外命名空间隔离检查通过。
迁移到 fork 的 master `664aa1f0` 后，使用同一隔离安装的 wheel 重跑 VF costmodel、
A5 ADD 和 DSL→MIR→工程仿真测试（含新增外提测试），共 **121 项通过**。
227 个 Catalog 指令名及类别全部可由 VInst 识别；相对当前基线新增 158 项
（上游补丁的 159 项包含本分支已有的 VBR）。双结果 VLDS 的断言同时检查
`span=512` 和 `address_unit_bytes=1`，不改变普通访存的单位合同。

历史 0.3.0 在 WSL / Python 3.12 环境验证：上述两组 TileSim 测试共 96 项通过（含新增 14 项谓词/指令测试）；
第 2 节普通示例使用配套 wheel 实际预测为 71 cycles，并生成 canonical JSON；
2.4 节结构化谓词示例为 56 cycles，生成指令级 trace。
这验证了接入链可运行，不代表已经与硬件性能对齐。Windows 安装命令未在本次实跑。

只跑 stub 单测不能证明真实 VFSim 核心工作，也不能证明性能精度。
修改 VFSim 后，在 VFSim 仓库根目录另跑：

```bash
python tools/sync_python_package.py --check
python -m pytest -q tests/test_program_api.py tests/test_vfsimulator_package.py tests/test_tilesim_integration.py
```

算子验证按 L0–L6 分层：L0 case/tiling 一致，L1 kernel/任务结构一致，L2 循环次数，
L3 指令与搬运结构，L4 数据量，L5 依赖与时间线顺序，L6 才比较周期和端到端时间。
与 CAModel 比较时对齐 shape、dtype、核数、tiling、tail 和 placeholder 覆盖情况，
把差异拆成 MTE2/VEC/MTE3 等组件，不能用 E2E 拟合掩盖结构错误。

参考 `ops/eng/add_rms_norm/a5/dsl.py`、`ops/eng/rms_norm/a5/dsl.py` 及
[MicroAPI 映射说明](a5_microapi_to_micro_instruction_mapping.md)。

## 4. 已完成整理与后续遗留

### 4.1 编译对齐路径与适用范围

以下路径依据 CANN 9.1.0、dav-c310-vec、`-O2` 默认编译结果描述 VF，
由 Wrapper 的 dtype、列宽和 tiling 条件选择。它们是特定分支实现，不是通用融合 pass。
源码的一次 API 调用或 `PIPE_V` 屏障不必然对应一次机器码 VF。

| 算子路径 | 适用条件 | 关键建模行为 |
| --- | --- | --- |
| AddRmsNorm NORMAL | 输入和 gamma 均为 FP16，列宽 4096/8192 | XAdd、SquareReduce/Rstd、Y；保留双行处理和 gamma 复用 |
| AddRmsNorm SPLIT_D | 输入和 gamma 均为 FP16，列宽 12288，UB 块宽 8192 | Former 分为 8192+4096；合并 Duplicate、ComputeSum/LevelMerge 和 Cast/Cast/Add，保留内部屏障与 FP32 存储 |
| AddRmsNorm 宽行 SPLIT_D | 输入和 gamma 均为 FP16，列宽 32768/33024，UB 块宽 8192 | 多块归约；33024 的尾块使 ComputeSum 和最终 Merge 保持独立 |
| RmsNorm NORMAL | 输入 BF16、gamma FP32，列宽 4096/8192 | 归约、Rstd 和 Y 保持三个 VF |
| RmsNorm SPLIT_D | 输入 BF16、gamma FP32，列宽 24576/24640/32768，UB 块宽 8192 | 保留分块、尾块、ClearLevels 和 LevelMerge 的实际调用 |
| SwiGlu FP16 | 现有 FP16 可达分支 | 每 tile 为 CastA、Muls/Exp/Adds/Div、CastB、Mul/Cast 四次 VF 调用，保留 Mul 的 FP32 存储 |

表外的 dtype/tiling 继续使用各算子的既有路径，不代表已完成编译对齐。
DynamicMxQuant 的默认 BF16 → FP4 tail-axis 路径使用原生整数、谓词、双输出和
非对齐存储状态；输入合法域仍由其 Wrapper 限制。
MoE 的 VBS32/VMS4V2 在 VF 外由 TileSim 周期公式模型计费，见
[A5 VF 外排序建模](../costmodel/a5_external_sort_model.md)。采用固定项加 repeat 项的周期公式；
未覆盖的地址计算、工作区搬运仍需单独校准，不能把局部 VF 当成完整 Vector 覆盖。

`test_add_rms_norm_vf_alignment.py` 检查归约、行批次、尾块和输出数值。
当前仓库不保留基于固定编译 fixture 的指令一致性回归；更换编译版本或
fusion/misched 选项时，需要另行采集证据并审计相关 VF 分组。

这些回归不覆盖完整标量/地址 ISA、硬件循环控制和 `SEND`，也不证明硬件周期精度。
当前逐 VF 独立调用 VFSim；跨 VF 取指、提交、排队和 UB bank 冲突仍需独立模型。
相邻 VF 的准备重叠不能用统一启动周期扣减代替，VF 完成延迟与 VEC PMU active cycles
也必须按各自统计口径比较。

### 4.2 其余接口整理

已将 `VfMembarType` 从单独的 `core/common/vf.py` 移入 `core/common/entity.py`，
更新前端、后端及测试的引用，删除旧文件。屏障值和语义不变。

**Catalog 驱动的 DSL 参数解析本次不实施，留待后续开发。**
当前 lowering 把首个位置参数（或其中的 tuple/list）当作 dst，其余当作 src，
scalar/shift/predicate 有显式处理。
这不是通用指令签名：有些指令首参不是 dst，有些有双 dst，还有 predicate/config 等
可选参数。双 dst 现在可显式声明，但仍没有统一按 Catalog 校验可选参数。

特别注意：当前 TileSim 写 `vsts(dst_ub, src_reg)`，VFSim Catalog 的原始调用签名是
`vsts(src_reg, memory, ...)`。两者此时通过已拆开的 program.src/program.dst 对接，
不是直接传位置参数；**当前不要把 DSL 调用换成 Catalog 的原始位置顺序**。
VFSim 侧校验不能纠正前端已经分错的 src/dst。

后续应复用 VFSim Catalog 维护参数顺序、方向、存储约束、多输出及可选参数，
前端查表构造 src/dst/config，校验缺参、重复参数和非法调用，并明确迁移现有写法。
不要在 TileSim 再维护一份逐 opcode 的签名表。存储类型仍来自输入声明，不能仅凭
参数位置猜测。回归测试需覆盖首参非 dst、双 dst、标量、predicate/config 和旧调用迁移。
CCE 单依赖链近似也仍存在；Catalog 只能补齐签名，不能补回输入未提供的真实数据流。

## 5. 安装与使用

### 5.1 安装仓库提供的 wheel

建议使用 Python 3.12 虚拟环境（当前验证环境）。不要把 WSL 虚拟环境与 Windows
虚拟环境混用；下面两组命令二选一，如目录已有另一系统创建的 `.venv`，请使用新目录。

在 TileSim 仓库根目录打开 Windows PowerShell：

```powershell
py -3.12 -m venv .venv-win
.\.venv-win\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-win\Scripts\python.exe -m pip install --force-reinstall .\third_party\wheels\vfsimulator-0.5.0-py3-none-any.whl
.\.venv-win\Scripts\python.exe -c "import vfsimulator; print(vfsimulator.__file__)"
.\.venv-win\Scripts\python.exe vf_smoke.py
```

在 TileSim 仓库根目录打开 WSL / Linux 终端：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --force-reinstall third_party/wheels/vfsimulator-0.5.0-py3-none-any.whl
.venv/bin/python -c "import vfsimulator; print(vfsimulator.__file__)"
.venv/bin/python vf_smoke.py
```

`vf_smoke.py` 是第 2 节保存的示例。运行真实算子时仍使用 TileSim 原有 Operator/DSL
入口，遇到 `ts.vf` 会自动走第 1 节调用链，无需启动 VFSim 服务或编译 C++。
基础 `requirements.txt` 不强制安装 VFSim；需要 A5 VF 模型时，在仓库根目录执行
`python -m pip install -r requirements-vfsim.txt`，该文件固定使用随仓库提供的 `0.5.0` wheel。
仅拉取 VFSim 源码不会更新 TileSim 已安装的包；可用
`python -c "import importlib.metadata as m; print(m.version('vfsimulator'))"` 核对版本。

### 5.2 修改 VFSim 源码后重新打包

使用 `wch/VfSim-tilesim` 集成分支，不要直接以未包含 program 适配器的 master wheel 替换。
以下在 VFSimulator 仓库根目录运行。将 `TILESIM_ROOT` 设为 TileSim checkout 的绝对路径。

```bash
# python 指向用于构建的 Python 3.12 虚拟环境
python -m pip install build wheel
python tools/sync_python_package.py
python tools/sync_python_package.py --check
# 将 pyproject.toml 中版本设为本次构建标识 0.5.0 后打包
python -m build --wheel
cp dist/vfsimulator-0.5.0-py3-none-any.whl "$TILESIM_ROOT/third_party/wheels/"
cd "$TILESIM_ROOT"
.venv/bin/python -m pip install --force-reinstall third_party/wheels/vfsimulator-0.5.0-py3-none-any.whl
```

根目录 `api/core/configs` 是实现源，`tools/sync_python_package.py` 生成带命名空间的
`vfsimulator` 包副本；修改源文件后必须同步再构建。版本变化时同步修改 wheel 文件名。
安装后重新执行第 3 节测试和 smoke；只检查 `import` 成功不足以验证配套接口。

## 6. 编译对齐与性能验证要求

固定输入集合、目标配置和 VFSim wheel，分别重跑冻结的修改前后源码，
保留全部成功与失败 case。工作量账本、编译证据和验收模板见
[VF 语义与编译边界验收](../skills/ascend-c-a5-operator-modeling/references/vf_semantic_alignment.md)。

- 短路径必须与实测 wrapper 的全部 VF 函数机器码逐字一致，再用 trace PC / DWARF
  定位指令。标量行数变化后的动态调用次数不能冒充完整 case 的调用次数。
- 分开验证单行、双行、尾块路径。例如 AddRmsNorm NORMAL 的归约和 Newton–Raphson
  合为一个 VF；RmsNorm NORMAL 仍是三个 VF；33024 列的 ComputeSum 与最终 Merge
  之间有其他 Former 调用，不能照搬 12288 列的融合。
- 不依据旧 placeholder 的 `reason` 推断当前后端能力。此 wheel 已能执行 BF16 cast、
  uint16 比较、双结果 DINTLV、Interleave、FP4 conversion 和带状态的 unaligned store。
- 必须统计 VF 外的 Vector 工作。MoE 的 VBS32 / VMS4V2 不在当前 Catalog 中，
  由 TileSim 的 VF 外排序模型计费，不再放在 `T.vf` 中占位。
  其他 legacy placeholder 以及未建模的标量/工作区开销仍不代表精确建模。
- 成对 MAPE 只比较两侧都成功的同一批 case。新增可预测、预测失败、准确性退化分别
  报告；不能把覆盖率下降后的均值称为全量精度提升。
- IDU 准备提前量是重叠机制证据，不能作为跨型号固定周期扣减。编译语义对齐、
  scalar/地址状态建模与目标硬件的 PMU 校准是不同验证层次。
