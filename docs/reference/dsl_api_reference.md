# DSL API 参考

从 `tilesim` 或 `core.frontend.dsl` 导入 `T`。按下表的完整名称打开条目，查看当前 DSL 能下沉的调用形式。签名中的张量、数值和返回值描述的是建模操作数和 MIR 效果。能生成 MIR 的调用，还要按目标架构、costmodel suite 和 overload 确认能否计时。[前端声明](../../core/frontend/dsl/language.py) · [AST lowering](../../core/frontend/dsl/ast_to_mir.py) · [TileOp registry](../costmodel/tileop_costmodel_registry.md)

## API 名称索引

| 类别 | API |
| --- | --- |
| 声明、task 与标量表达式 | [T.prim_func](#tprim_func) · [T.Tensor](#ttensor) · [T.define_symbol](#tdefine_symbol) · [T.task](#ttask) · [T.serial](#tserial) · [T.ceildiv](#tceildiv) · [T.min](#tmin) · [T.max](#tmax) |
| 分配 | [T.alloc.gm](#tallocgm) · [T.alloc.ub](#tallocub) · [T.alloc.l1](#tallocl1) · [T.alloc.l0a](#tallocl0a) · [T.alloc.l0b](#tallocl0b) · [T.alloc.l0c](#tallocl0c) · [T.alloc.reg](#tallocreg) |
| 搬运、同步与 VF | [T.copy](#tcopy) · [T.scatter](#tscatter) · [T.sync.barrier_all](#tsyncbarrier_all) · [T.vf](#tvf) · [T.scalar](#tscalar) · [T.membar](#tmembar) · [T.vinst.*](#tvinst) |
| 通道与工作区 | [T.QueuePipe](#tqueuepipe) · [T.BroadcastPipe](#tbroadcastpipe) · [pipe.push](#pipepush) · [pipe.pop](#pipepop) · [pipe.view](#pipeview) · [pipe 切片](#pipe) |
| 计算 A–B | [T.compute.abs](#tcomputeabs) · [T.compute.add](#tcomputeadd) · [T.compute.adds](#tcomputeadds) · [T.compute.adds_register](#tcomputeadds_register) · [T.compute.arith_progression](#tcomputearith_progression) · [T.compute.axpy](#tcomputeaxpy) · [T.compute.block_reduce_max](#tcomputeblock_reduce_max) · [T.compute.block_reduce_min](#tcomputeblock_reduce_min) · [T.compute.block_reduce_sum](#tcomputeblock_reduce_sum) · [T.compute.brcb](#tcomputebrcb) · [T.compute.broadcast](#tcomputebroadcast) |
| 计算 C | [T.compute.cast](#tcomputecast) · [T.compute.compare](#tcomputecompare) · [T.compute.compare_scalar](#tcomputecompare_scalar) · [T.compute.cumsum](#tcomputecumsum) |
| 计算 D–E | [T.compute.data_cache_clean_and_invalid](#tcomputedata_cache_clean_and_invalid) · [T.compute.data_copy](#tcomputedata_copy) · [T.compute.data_copy_pad](#tcomputedata_copy_pad) · [T.compute.data_copy_ub2ub](#tcomputedata_copy_ub2ub) · [T.compute.div](#tcomputediv) · [T.compute.duplicate](#tcomputeduplicate) · [T.compute.equal](#tcomputeequal) · [T.compute.exp](#tcomputeexp) · [T.compute.extract](#tcomputeextract) |
| 计算 F–I | [T.compute.fill](#tcomputefill) · [T.compute.fixpipe](#tcomputefixpipe) · [T.compute.gather_mask](#tcomputegather_mask) · [T.compute.gelu](#tcomputegelu) · [T.compute.gemm](#tcomputegemm) · [T.compute.get_acc_val](#tcomputeget_acc_val) · [T.compute.greater_equal](#tcomputegreater_equal) · [T.compute.init_global_memory](#tcomputeinit_global_memory) |
| 计算 L | [T.compute.layer_norm](#tcomputelayer_norm) · [T.compute.leaky_relu](#tcomputeleaky_relu) · [T.compute.ln](#tcomputeln) · [T.compute.load_data](#tcomputeload_data) · [T.compute.load_data_with_transpose](#tcomputeload_data_with_transpose) · [T.compute.log](#tcomputelog) |
| 计算 M | [T.compute.matmul_end](#tcomputematmul_end) · [T.compute.matmul_get_tensor_c](#tcomputematmul_get_tensor_c) · [T.compute.matmul_iterate](#tcomputematmul_iterate) · [T.compute.matmul_iterate_all](#tcomputematmul_iterate_all) · [T.compute.matmul_set_bias](#tcomputematmul_set_bias) · [T.compute.matmul_set_org_shape](#tcomputematmul_set_org_shape) · [T.compute.matmul_set_single_shape](#tcomputematmul_set_single_shape) · [T.compute.matmul_set_tensor_a](#tcomputematmul_set_tensor_a) · [T.compute.matmul_set_tensor_b](#tcomputematmul_set_tensor_b) · [T.compute.matmul_wait_iterate_all](#tcomputematmul_wait_iterate_all) · [T.compute.max](#tcomputemax) · [T.compute.merge_pairs](#tcomputemerge_pairs) · [T.compute.min](#tcomputemin) · [T.compute.mrg_sort](#tcomputemrg_sort) · [T.compute.mul](#tcomputemul) · [T.compute.muls](#tcomputemuls) · [T.compute.muls_register](#tcomputemuls_register) |
| 计算 N–R | [T.compute.normalize](#tcomputenormalize) · [T.compute.power](#tcomputepower) · [T.compute.reduce_max](#tcomputereduce_max) · [T.compute.reduce_min](#tcomputereduce_min) · [T.compute.reduce_sum](#tcomputereduce_sum) · [T.compute.relu](#tcomputerelu) · [T.compute.rsqrt](#tcomputersqrt) |
| 计算 S (scalar–set) | [T.compute.scalar_aiv](#tcomputescalar_aiv) · [T.compute.scalar_expr](#tcomputescalar_expr) · [T.compute.select](#tcomputeselect) · [T.compute.select_with_bytes_mask](#tcomputeselect_with_bytes_mask) · [T.compute.set_atomic_add](#tcomputeset_atomic_add) · [T.compute.set_atomic_max](#tcomputeset_atomic_max) · [T.compute.set_atomic_min](#tcomputeset_atomic_min) · [T.compute.set_atomic_none](#tcomputeset_atomic_none) · [T.compute.set_cmp_mask](#tcomputeset_cmp_mask) · [T.compute.set_fmatrix](#tcomputeset_fmatrix) · [T.compute.set_hf32](#tcomputeset_hf32) · [T.compute.set_hf32_mode](#tcomputeset_hf32_mode) · [T.compute.set_l2_cache_hint](#tcomputeset_l2_cache_hint) · [T.compute.set_load_data_repeat](#tcomputeset_load_data_repeat) · [T.compute.set_value](#tcomputeset_value) |
| 计算 S (sigmoid–swish) | [T.compute.sigmoid](#tcomputesigmoid) · [T.compute.softmax](#tcomputesoftmax) · [T.compute.softmax_flash_v2](#tcomputesoftmax_flash_v2) · [T.compute.sort](#tcomputesort) · [T.compute.sort32](#tcomputesort32) · [T.compute.sort_pairs](#tcomputesort_pairs) · [T.compute.sparse_cube_load](#tcomputesparse_cube_load) · [T.compute.sqrt](#tcomputesqrt) · [T.compute.sub](#tcomputesub) · [T.compute.swish](#tcomputeswish) · [T.compute.sync_all](#tcomputesync_all) |
| 计算 T–Z | [T.compute.tanh](#tcomputetanh) · [T.compute.topk](#tcomputetopk) · [T.compute.trans_data_to_5hd](#tcomputetrans_data_to_5hd) · [T.compute.view](#tcomputeview) · [T.compute.whole_reduce_max](#tcomputewhole_reduce_max) · [T.compute.whole_reduce_min](#tcomputewhole_reduce_min) · [T.compute.whole_reduce_sum](#tcomputewhole_reduce_sum) |

## 声明与控制流

### `T.prim_func`

`@T.prim_func` 标记一个 Python 函数，返回原函数，供 `ts.simulate_operator` 或工程 Wrapper 作为 DSL 入口。将函数定义保存在可读取源码的 Python 文件中，lowering 用 `inspect.getsource` 解析函数体。数据流通过张量切片和操作数表达，Python `return` 不生成返回数据的 MIR。

### `T.Tensor`

`T.Tensor(shape, dtype, *, strides=None)` 用于函数形参注解，lowering 将其登记为 GM 张量。前两个参数按位置传入。`shape` 各维用元素数；`strides` 是各维索引增加 1 对应的物理跨度，以 **dtype 的元素数**计。省略时使用默认连续布局；显式步幅与 shape 同秩。例如 `x: T.Tensor((M, N), "float16", strides=(LD, 1))` 表示相邻两行相距 `LD * 2` 字节，读取一行的有效列数仍是 `N`。行尾 padding 无须并入逻辑 shape。[区域与步幅](../../core/frontend/dsl/region.py) · [物理地址换算](../../core/backend/evaluation/l2_access.py)

### `T.define_symbol`

`S = T.define_symbol(1)` 声明一个符号，`M, N = T.define_symbol(2)` 声明两个。参数是符号个数，多个时需按顺序解包。将声明放在函数外，仿真时用源码中的符号名绑定值，例如 `dynamic_shape={"M": 3, "N": 128}`。工程 Wrapper 用 `_dynamic_shape_assign()` 提供同样的绑定。用作 grid 或循环次数的符号须能在相应的展开阶段求值。

## Task 与 grid

### `T.task`

`with T.task(name="task", grid=(1,), core_type="AIV") as t:` 声明一份可调度的 kernel 工作模板。`name` 和 `grid` 也可作为第一、第二个位置参数。grid 各维是实例数；二维示例 `as (i, j)` 取得从零开始的两个坐标。省略 `as` 时前端生成索引名。grid 应能在绑定后展开，显式接收的坐标数须与秩一致。

`core_type` 使用字符串 `"AIC"`、`"AIV"` 或 `"MIX"`。Python 命名空间也公开常量 `T.AIC`、`T.AIV`、`T.MIX`，在 DSL 源码中使用字符串字面量可供 AST 直接解析。执行计划决定实例实际使用的 CV group、lane 和核。多个实例可复用一核。例如 `grid=(2, 3)` 展开为 6 个 `SubTask`；`grid=(2,)` 配合任务体内的 `T.serial(3)` 展开为 2 个实例，每个实例顺序迭代 3 次。任务体可用 `if` 按 tiling 或下标选择路径；跨实例数据就绪用[通道](#跨-task-通道)表达。[实例展开与核映射](../../core/backend/planning/subtask_graph.py)

### `T.serial`

`for i in T.serial(end):` 在当前 task 内生成从 0 到 `end - 1`、步长为 1 的串行循环；`end` 是次数。VF 内可用 `T.serial(end, unroll=K)` 记录展开因子，默认 1。task 内的普通循环不记录该因子。通道 `push/pop` 放在 task 作用域的循环外。

### `T.ceildiv`

`T.ceildiv(a, b)` 在下标、grid 和循环边界的标量表达式中返回整数向上取整商 `(a + b - 1) // b`。例如块数为 `T.ceildiv(N, TILE)`，块宽 `TILE` 应为正数。此表达式不生成计算事件。

### `T.min`

`T.min(a, b)` 返回两个标量表达式的较小值，常用于 `end = T.min(start + TILE, N)`。对张量逐元素取小使用 [T.compute.min](#tcomputemin)。

### `T.max`

`T.max(a, b)` 返回两个标量表达式的较大值，常用于裁剪区间或 token 编号的下界。对张量逐元素取大使用 [T.compute.max](#tcomputemax)。

## 张量分配与通用搬运

`T.alloc.*` 的第一位置参数是以元素数描述的 `shape`。结果必须赋给一个名字；lowering 生成 `ts.alloc`，记录存储层、shape、dtype。`dtype` 可用第二个位置参数或关键字，省略为 `"float16"`。切片 `[start:end]` 含起点、不含终点。分配可按对齐后的整块大小，搬运和计算应传本次有效区域；例如在 `(M, D)` 的分配上用 `buf[0:m, 0:D]` 表达尾块。只有寄存器分配支持 `storage=`。

### `T.alloc.gm`

`buf = T.alloc.gm(shape, dtype="float16")` 声明 GM 工作缓冲，后续可读写其切片。公开输入和输出由 [T.Tensor](#ttensor) 形参声明。

### `T.alloc.ub`

`buf = T.alloc.ub(shape, dtype="float16")` 声明 UB 工作缓冲，供 AIV 搬运、向量计算或 VF 访存。按同核同时存活的分配核算容量。

### `T.alloc.l1`

`buf = T.alloc.l1(shape, dtype="float16")` 声明 L1 缓冲，例如作为 GM→L1 的目的和后续 LoadData 的源。

### `T.alloc.l0a`

`a = T.alloc.l0a(shape, dtype="float16")` 声明 Cube 左操作数缓冲。按目标架构支持的路径从 L1 等上一级存储装入。

### `T.alloc.l0b`

`b = T.alloc.l0b(shape, dtype="float16")` 声明 Cube 右操作数缓冲。与 L0A 配合使用时，参见 [T.compute.gemm](#tcomputegemm)。

### `T.alloc.l0c`

`acc = T.alloc.l0c(shape, dtype="float16")` 声明 Cube 累加结果缓冲。按 kernel 显式给累加精度，例如 `"float32"`；分块计算后可作为 Fixpipe 的源。

### `T.alloc.reg`

`r = T.alloc.reg(shape, dtype="float16")` 在 VF 外声明 VF 会用到的寄存器。普通向量寄存器可省略 `storage` 或传 `"Register"`；谓词寄存器用 `T.alloc.reg((64,), "bool", storage="PredicateRegister")`。`PredicateRegister` 配其他 dtype、为其他存储层指定 `storage`、或传未知的存储类型，都会在 lowering 报错。

### `T.copy`

`T.copy(src_region, dst_region)` 以两个位置参数指定来源和目的张量或切片，生成 `ts.copy`，记录对源的读和对目的的写。可用 `valid_shape=` 标注有效形状（元素），用 `gm_strides=` 描述 GM 各维物理步幅（元素），省略时按区域原有布局处理。通用性能属性见下表；具体存储路径需要目标架构有对应 COPY 模型。源或目的为 pipe 或其切片别名时，传 `slot=`、`gm_slot=`、`workspace_slot=` 或 `gm_allocation=` 会报错；选槽用 [pipe.push](#pipepush)。源码调用 Ascend C DataCopy 或 DataCopyPad 时查各自的 [data_copy](#tcomputedata_copy) 或 [data_copy_pad](#tcomputedata_copy_pad) 条目。

| 可选属性 | 含义与默认行为 |
| --- | --- |
| `valid_shape`、`gm_strides` | 有效元素形状和 GM 元素步幅，省略时不覆盖区域元数据。 |
| `gm_allocation`、`gm_slot` | 非 pipe 的 GM 分配身份和槽号，省略时沿用存储身份。 |
| `workspace`、`workspace_slot` | 非 pipe 调用关联的工作区名和槽号，默认不指定。 |
| `pipeline_stage`、`pipeline_role`、`aiv_lane` | 记录阶段、职责和 AIV lane，默认不指定。 |
| `pipe_barrier_after` | 是否在该操作之后请求流水同步，默认 `False`。 |

### `T.scatter`

`T.scatter(src_region, dst_region)` 将源 region 分散写入给定目的区域，生成 `ts.scatter` 的一读一写，按 AIV MTE3 计工作量。两个位置参数都是张量或切片，目的的范围显式给出。DSL 的该调用没有独立的索引张量参数；建模数据相关的稀疏地址时需在地址表达式中还原实际索引。[算子调用](../../ops/eng/apply_top_k_top_p/a2a3/dsl.py)

## 跨 task 通道

token 标识一次逻辑交接，例如一个具体的 KV tile。规划器按 **通道、token、绑定域、stage** 匹配发布与消费。`slot` 是数据所在的物理槽，多个先后到来的 token 可以轮用同一槽。`consumer` 区分同一次广播的逻辑读者。

单读者用 `T.QueuePipe`，多读者用 `T.BroadcastPipe`。多个生产者可以分别写同一块数据的不同切片。例如，普通 Queue 交接 32 个元素时，生产者先执行 `T.copy(src[0:32], p[0:32])`，再执行 `p.push(token=t)`。读者先执行 `p.pop(token=t)`，再执行 `T.copy(p[0:32], dst[0:32])`。`p.push(token=t, value=src)` 会因多传 `value` 报错，`dst = p.pop(token=t)` 也会在 lowering 报错，因为 `pop` 是独立的同步语句。[CV Pipe 建模说明](../guides/cv_pipe_modeling_guide.md)

### `T.QueuePipe`

`p = T.QueuePipe(workspace, *, shape=None, dtype="float16", mem_loc="GM", capacity=..., producers=1, fanout=1, bind="same_cv_group", fixed_slots=False, ordered_tokens=False)`。声明一个 Queue，返回任务间共享的具名通道句柄。每个 token 由指定数量的生产者发布，只有一个读者。省略 workspace 时取赋值变量名；省略 capacity 时取 fanout。Queue 的 fanout 必须为 1。[构造参数](#通道构造参数)

### `T.BroadcastPipe`

`p = T.BroadcastPipe(workspace, *, shape=None, dtype="float16", mem_loc="GM", capacity=..., producers=1, fanout=2, bind="same_cv_group", fixed_slots=False, ordered_tokens=False)`。声明多个逻辑读者共享的通道：每次发布的参与者使用同一 token 和绑定域，每个读者有自己的 consumer 编号。workspace、capacity 均可省略，声明的 fanout 须至少为 2。[构造参数](#通道构造参数) · [单次发布的读者数](#pipepush)

#### 通道构造参数

```python
p = T.QueuePipe("probability", shape=(64, 128), mem_loc="L1", capacity=2, producers=2)
kv = T.BroadcastPipe("kv_l1", shape=(128, 512), dtype="bfloat16", mem_loc="L1",
                     capacity=3, fanout=2, bind="same_cv_group", fixed_slots=True)
```

| 构造参数 | 默认值 | 含义 |
|---|---|---|
| `workspace` | pipe 变量名 | workspace 名，可作为第一个位置参数或关键字。其余构造参数均使用关键字。 |
| `shape` | 省略 | 数据 pipe 的一个物理槽的分配形状，包括对齐和填充。纯同步 pipe 可省略。 |
| `dtype`、`mem_loc` | `"float16"`、`"GM"` | 元素类型和存储位置。 |
| `capacity` | `fanout` | 绑定范围内的槽数，也是同时存活的 token 上限。显式传值时使用正整数；要采用默认值就省略该参数。 |
| `producers` | `1` | 发布同一 token 所需的不同生产者 task 实例数，取正整数。全部发布后 token 可消费。普通 Queue 的每个本地 token 需要恰好一次 `pop`。 |
| `fanout` | Queue 为 `1`，Broadcast 为 `2` | Queue 固定为 1。Broadcast 至少为 2，表示每次发布的默认读者数，也是上限。 |
| `bind` | `"same_cv_group"` | `"same_cv_group"` 按 CV 组分别匹配 token 并计算容量。`"global"` 在所有组间共享这两项。 |
| `fixed_slots` | `False` | 启用后，生产者为 token 指定物理槽。 |
| `ordered_tokens` | `False` | 仅固定槽可启用。同一绑定域、同一物理槽按整数 token 升序首次占用。 |

每个绑定范围内，等大槽的总分配字节数为 `capacity × prod(shape) × 每元素字节数`。`slot` 选物理槽，`pipe[...]` 选该槽的有效区间。固定槽须在第一次写入前被该 token 独占。默认由先获准执行的生产者取得空槽。启用 `ordered_tokens=True` 时，只对实际发布到同槽的 token 排序，编号允许有间隔。较小 token 暂未就绪时为它留槽，其他槽可独立推进。各消费者按 token 继承槽号，最后一个读者用完整槽或自己的切片后才释放整槽。

### `pipe.push`

`pipe.push(token=0, *, slot=..., stage=0, fanout=...)` 在对应绑定域发布 token，生成独立的同步语句。普通通道省略 `slot`；固定槽必须传非负整数槽号。仅 Broadcast 支持按次指定 `fanout`。同一 token 的各生产者须约定相同的槽和有效读者数。发布不传数据张量，生产者先写入工作区的有效切片。非零阶段的约束见[同槽交接](#同一通道上的消费与发布)。

同一 task 在一个绑定范围内向同一 pipe 发布多个不同的 token 时，每个 token 各占一个槽。多个生产者发布同一 token 只占一个槽。该 task 的 `pop` 释放的槽可供本次发布使用。例如，一个 task 向普通 Broadcast 连续发布两个 token，由其他 task 分别消费，即使两次都指定 `fanout=1`，也至少需要 `capacity=2`。

Broadcast 本次 `push` 的 `fanout` 可取 1 到声明上限，省略时继承声明值。同一绑定域内发布同一 token 的所有生产者必须使用相同的有效值，实际读者数须与之相等。按次指定读者数时，其值和决定该 token 参与者的分支条件须在 task 展开后可求值。

`QueuePipe` 和 `BroadcastPipe` 的 `push/pop` 表达 task 实例间的依赖。普通 pipe 和固定槽 pipe 均只允许在 task 的循环外调用，也可以写在循环外的条件分支中。分块搬运时，生产者在 `for` 循环中写完各块再 `push`，读者先 `pop` 再在循环中读各块。同一实例对同一固定槽 pipe 最多执行一次 `push`，可以消费多个 token。[分块读写示例](../guides/cv_pipe_modeling_guide.md#flashattention-的同槽分阶段发布)

### `pipe.pop`

`pipe.pop(token=0, *, consumer=..., stage=0)` 等待同一通道、token、绑定域和阶段的发布，更新本实例随后引用的工作区读绑定。Queue 省略 `consumer`，Broadcast 必须传展开后为整数的逻辑读者编号。缺少发布、实际读者数不匹配或在任务循环中 pop 会在校验或建图时报错。该语句没有数据返回值，消费数据应显式读取 `pipe[...]`。[同一通道消费后再发布](#同一通道上的消费与发布)

### `pipe.view`

`v = pipe.view(*, shape=None, dtype=None, strides=None)` 返回具名视图，继承当前槽的读绑定。需要已声明单槽 shape 的数据 pipe；直接把调用嵌入搬运，或提供与形状秩不同的 strides，会报错。

直接切片 `pipe[...]` 使用声明的布局。`pipe.view()` 从同一槽首地址解释数据，省略的 `shape`、`dtype` 继承声明。`strides` 以视图元素为单位，默认连续，切片保留父视图步幅。例如，对 `(64, 1024)` 的 FP32 槽调用 `pipe.view(dtype="float16")`，得到相同形状的 128 KiB 视图。创建视图没有分配、搬运或数值转换。任务内按逻辑切片追踪依赖，跨 dtype 或布局原地覆写时，由算子保证访问顺序和槽容量。

### `pipe[...]`

写 `pipe[lo:hi]` 取得当前槽的有效切片，也可以先用局部变量保存，再用于搬运或计算。切片上界不包含在内，使用分配的逻辑维度；含步长的 pipe 视图不支持再取子切片。读者消费哪个槽由 [pipe.pop](#pipepop) 匹配的发布决定。

`T.copy` 的源或目的引用 pipe（包括先赋给局部变量的切片）时，显式传入 `slot`、`gm_slot`、`workspace_slot`、`gm_allocation` 均在 DSL lowering 报错。广播的 `consumer` 表达式须在 task 展开后得到整数逻辑读者编号。

### 同一通道上的消费与发布

同一个 task 实例可以对同一通道先 `pop` 后 `push`。判断是否合法，要看两次操作对应的 token 和阶段。

| 场景 | 同一实例中的操作 | 生效条件 |
| --- | --- | --- |
| 普通 Queue 在相邻 tile 间交接状态 | 中间 tile 消费 `t - 1`，处理后发布 `t` | 首块只发布，尾块只消费。默认 `stage=0` 即可。 |
| 固定槽 Queue 在原槽更新同一 tile | `p.pop(token=t, stage=0)`，读旧数据、写新数据，再 `p.push(token=t, slot=s, stage=1)` | 初始生产者已在槽 `s` 发布阶段 0，最终读者消费阶段 1。阶段转换期间该 token 持续占有槽 `s`。 |

下面用一个容量为 1 的普通 Queue 串起同一 AIC 上的三个 tile。tile 0 发布 token 0，tile 1 消费 0 后发布 1，tile 2 消费 1。两次交接共用一个槽。

```python
import tilesim as ts
from tilesim import T


@T.prim_func
def tile_chain():
    p = T.QueuePipe("state", capacity=1)
    with T.task("step", grid=(3,), core_type="AIC") as t:
        if t > 0:
            p.pop(token=T.max(0, t - 1))
        if t < 2:
            p.push(token=t)


target = ts.BuiltinHardwareTarget(ts.ArchName.N910B1, aic_core_num=1, aiv_core_num=2)
result = ts.simulate_operator(tile_chain, target=target)
```

首块由 `if t > 0` 跳过消费。在这个分支内，`T.max(0, t - 1)` 与 `t - 1` 等价，也可直接写 `p.pop(token=t - 1)`。若在条件外无条件执行 `p.pop(token=t - 1)`，tile 0 就会消费 token -1，verifier 会报告缺少对应的生产者。

非零 `stage` 只适用于启用 `fixed_slots=True`、`producers=1` 的 Queue。阶段号是 lowering 时可确定的非负整数，从 0 连续编号。每一阶段各有一次发布和一次消费；所有阶段使用同一槽，决定参与者的条件须在实例展开时可求值。如果中间实例兼任读者和下阶段写者，应先消费当前阶段再发布紧接的下一阶段。最终读者完成实际读取后，后继 token 才能覆盖该槽。

例如，只有阶段 0 时直接发布阶段 2、在阶段 1 改用另一槽、在同一实例里先发布阶段 1 再消费阶段 0，建图都会报错。在 Broadcast 上指定非零阶段则会在 DSL lowering 时报错。[三阶段及错误序列回归](../../tests/ut/core/backend/planning/test_subtask_edges.py) · [FlashAttention 同槽案例](../guides/cv_pipe_modeling_guide.md#flashattention-的同槽分阶段发布)

## 同步与显式 VF

### `T.sync.barrier_all`

`T.sync.barrier_all()` 在当前 subtask 中生成 `ts.barrier_all`，后续事件等待屏障前的事件完成。适用于 task 内需要全流水同步的位置。跨 task 的生产与消费使用 [pipe.push](#pipepush) 和 [pipe.pop](#pipepop)；VF 内指令间的 UB 顺序使用 [T.membar](#tmembar)。

### `T.vf`

`with T.vf(...):` 在 AIV 或 MIX 的向量工作中描述一段显式 VF，产生一个 `ts.vf` 事件；段内的寄存器运算、循环、屏障及可见内存读写交给 VF 后端。可省略全部参数。常用关键字如下。

| 参数 | 含义与默认值 |
| --- | --- |
| `vf_id` | 可选段标识。 |
| `has_barrier` | VFSim 段级配置，默认 `True`。取 `False` 时仍保留显式 `T.membar` 节点。 |
| `bound_memory_regions` | 默认 `False`。启用后结合 VF 循环边界推导段在外部可见的内存访问范围。 |
| `vfsim_out_dir`、`vfsim_dump_trace_path` | VFSim 工作目录和可选的 canonical 输入导出路径，默认工作目录为 `output/vfsimulator`，默认不指定导出路径。 |

在段外分配 UB 和寄存器；段内用 `T.vinst.*`、`T.membar`、`T.serial` 和具名 `T.scalar`。段内 `if` 须在 lowering 时确定分支，未知谓词或直接混入 TileOp 级 `T.compute.*`、`T.copy` 会触发 `NotImplementedError`。[VF 输入与可运行示例](vf_modeling_and_validation_guide.md#2-vf-输入应该怎么写)

### `T.scalar`

`s = T.scalar(value, dtype="uint32")` 声明一个有类型的 VF 标量操作数，必须以一个位置参数给值并赋给名字。指令可以用该名字表达标量读写依赖。声明在 VF 循环中也不生成逐轮赋值指令；需要给指令立即数时用该 form 的 `scalar=` 或 `shift=`。

### `T.membar`

在 `with T.vf(...)` 内单独写 `T.membar(barrier="VST_VLD")` 或 `T.membar("VST_VLD")`，将屏障节点插入该处。无参时就是 `VST_VLD`（存后载）；另支持 `VLD_VST`（载后存）、`VST_VST`（存后存）。额外实参或未知方向会报错。显式先写后读用 `T.vinst.vsts(buf, reg)`、`T.membar("VST_VLD")`、`T.vinst.vlds(reg, buf)` 三条顺序语句。[屏障转换回归](../../tests/ut/core/backend/vf_costmodel/test_vf_membar.py)

### `T.vinst.*`

在 VF 内写 `T.vinst.<mnemonic>(dst, *src, ...)`，生成一条具名 VF 指令。至少有一个目的操作数，多结果用元组作第一参数。其余位置参数给出源；显式 `predicate=` 要求 `PredicateRegister`。例如 `T.vinst.vmuls(dst, src, scalar=0.5)` 的标量是立即数，`T.vinst.vlds((lo, hi), buf, catalog_mode="DINTLV_B32")` 为双结果访存形式。可选 `form=` 和 `catalog_mode=` 依指令而异；未知指令名在 lowering 报错，后端按选定 form 检查数据类型、源和目的个数。按指令名和变体查询配套 wheel 的完整表。[按指令名和 form 查 VFSim Catalog](vf_modeling_and_validation_guide.md#按指令名和-form-查-vfsim-catalog)

## 搬运、Cube 与控制 API

这些条目区分前端可表达的操作与所选成本 handler 能计时的路径。带 `dst=` 的搬运以独立语句写入已有张量或其切片。返回张量的写法通过赋值接收结果，`shape`、`dtype`、`mem_loc` 控制新结果的描述。shape 以元素计。以下 overload 和指令限制按当前 Ascend C handler 说明。[DSL lowering](../../core/frontend/dsl/ast_to_mir.py) · [MIR 参数和默认值](../../core/frontend/ir/mir/op_defs.py)

### `T.compute.data_copy`

普通 Ascend C DataCopy。用 `T.compute.data_copy(src, dst=切片, ...)` 写入目的区间，或用 `y = T.compute.data_copy(src, shape=..., mem_loc=..., ...)` 建立结果。仅传一个位置操作数。显式 `dst=` 自带 shape、dtype 和层级，再给这些参数或在同一语句接收返回值会报错。

| `overload` | 几何与边界 |
| --- | --- |
| `"params"`（默认）、`"count"`、`"enhanced"` | `count` 以元素计。给出 `count` 时，默认搬 1 个 burst、长度为 `ceil(count × 元素字节数 / 32)` 个 32 B 块。否则按目的形状推导，外维乘积为 `block_count`，行字节向上取整得到 `block_len`。显式 `block_count`、`block_len` 覆盖推导值；`src_stride=0`、`dst_stride=0` 是相邻 burst 的附加间隔，以 32 B 为单位。块数、块长、步长均须非负。 |
| `"nd2nz"` | GM→L1、GM→UB 或 UB→L1。必填 `n_value`（行数）、`d_value`（有效列数），`nd_num` 默认 1。`src_d_value` 是以元素计的源行距，默认 `d_value`；`src_nd_matrix_stride` 是以元素计的源矩阵间距。在 A5 直接 UB→L1 路径上，`nd_num` 必须为 1，有效行宽与源行距折成字节后必须 32 B 对齐。`dst_nz_n_stride`、`dst_nz_c0_stride` 分别是相邻行和 C0 分组的跨度，在该路径按 32 B 块计。 |
| `"nz2nd"` | UB→GM，支持 16、32 位数据。必填 `n_value`、`d_value`；`dst_d_stride` 是以元素计的目的行距，默认 `d_value`。当前 DSL schema 未透传 handler 的 `dst_nd_matrix_stride` 字段；多个离散目的矩阵应以各自的 GM 切片表达地址。 |
| `"dn2nz"` | A5 GM→L1。必填 `dn_num`（矩阵数）、`n_value`、`d_value`。源行距 `src_d_value` 默认 `d_value`；源矩阵间距 `src_dn_matrix_stride` 以元素计，默认 `n_value × src_d_value`。`dst_nz_matrix_stride` 以元素计，handler 换算为 32 B 块后传给指令。 |
| `"co12dst"` | 从 L0C 写至 GM 或 L1，显式给出 `m_size`、`n_size`（元素维度）。其余普通 overload 要求源与目标 dtype 一致。 |
| `"slice"`、`"multi_copy"` | A2/A3 handler 拒绝这两种形式。A5 的 slice 搬运应携带实际切片和块几何。A5 GM→UB 多维搬运的 handler 需要 1–5 维的 `loop_size` 等 NDDMA 参数；当前 `T.compute.data_copy` 的 MIR schema 未传递这些字段，单写 `overload="multi_copy"` 无法建立完整计时请求。 |

普通方向包括 GM↔UB、GM→L1、UB→UB 和 UB→L1。L1→GM、L1→L0C 在 A5 被拒绝，L1→UB 只在 A5 有结构路径，计时还取决于芯片带宽模型。各格式的方向、必填字段及硬件分支见 [DataCopy handler](../../core/backend/tile_op_costmodel/ascend_c_api/data_copy.py)。

在 A5 的 UB→L1 路径上，按源码传 `kfc_c310_ssbuf`（默认 `False`）和 `mix_core_aic_ratio_one`（默认 `True`）。取默认值时经 GM 中转；`kfc_c310_ssbuf=True` 或 `mix_core_aic_ratio_one=False` 时走直传。以 950PR_9579 上相同的 4 × 32 FP16 切片、`overload="params"` 为例，默认指令顺序为 `SET_FLAG → WAIT_FLAG → COPY_UBUF_TO_GM_ALIGN_B16 → COPY_GM_TO_CBUF → SET_FLAG → WAIT_FLAG`；任一直传条件满足时仅发出一条 `COPY_UBUF_TO_CBUF`，搬运 256 B。KVQuant 的 `params` 调用显式传入 `kfc_c310_ssbuf=True`。若 overload 为 `nd2nz`，直传还包含布局转换和同步。直传计时还需要目标配置的 AIV UB→L1 带宽曲线；950PR_9599 当前能展开指令，计时会报告缺少该曲线。[KVQuant 调用](../../ops/eng/kv_quant_sparse_attn_sharedkv/a5/dsl.py#L361-L364) · [直传指令序列回归](../../tests/ut/core/backend/tile_op_costmodel/test_ascend_c_api_full_coverage.py#L522-L560)

### `T.compute.data_copy_pad`

用于 Ascend C DataCopyPad 的对齐、补齐和带步长搬运。两种调用形式为 `T.compute.data_copy_pad(src, dst=dst_slice, ...)` 和 `y = T.compute.data_copy_pad(src, shape=..., mem_loc=..., ...)`。第一种直接写入已有目标；`dst=` 可传张量或半开切片，决定实际写入的存储、偏移、形状和 dtype。显式目的必须单独调用，不能再传 `shape=`、`dtype=`、`mem_loc=` 或同时赋值。第二种缺省沿用源的描述，跨层搬运需指定目标层级。源、目标 dtype 必须相同。

`after=dep` 默认为省略。源码中由 HardEvent 等机制要求搬运等待某个**附加的**标量或张量生产者时，传产生该值的 DSL 变量。lowering 会生成 `ts.data_copy_pad_after(src, dep)`，把 `dep` 的就绪作为前置依赖；DMA 的载荷仍只取 `src`。直接靠源切片的读写关系就能表达依赖时，省略 `after`。例如 FP16 的 32 个有效元素用下面的调用写入 UB 的前 32 个位置，计入 64 B 载荷。

```python
T.compute.data_copy_pad(x[row:row + 1, start:start + 32], dst=x_ub[0:32],
                        after=rstd, overload="ext_params", block_count=1, block_len=64)
```

| 参数或 overload | 当前 DSL 与 handler 的约定 |
| --- | --- |
| `overload="params"`（默认）或 `"ext_params"` | GM↔UB 以及 A5 GM→L1。两个 overload 的对齐搬运都按**字节**解释 `block_len`，每笔有效载荷为 `block_count × block_len` B。`block_count` 是 burst 数，默认取行数；`block_len` 默认取行末轴元素数乘 dtype 字节数。GM↔UB 按 GM 侧形状推导，A5 GM→L1 按目标形状推导。 |
| `src_stride=0`、`dst_stride=0` | burst 之间的附加间隔。A5 对齐指令的 GM 侧以字节计，本地侧在 Normal 模式以 32 B 块计。行首实际间距还计入 burst 本身；本地侧计入对齐以及适用的 padding。 |
| `padding_mode="Normal"`、`is_pad=False` | `padding_mode` 只接受 `"Normal"` 和 `"Compact"`。`left_padding=0`、`right_padding=0` 以元素数计，`padding_value=0` 为填充值。GM 读入且 `is_pad=True` 时会设置填充值。A5 Compact 模式按连续的本地 burst 间距展开。 |
| `overload="nd2nz"` | UB→L1 的 ND→NZ 路径显式传 `n_value`（行）、`d_value`（元素/行），先 UB→GM，再 GM→L1。第一段 `block_len` 仍以**字节**计，默认 `n_value × d_value × dtype.size`，`block_count` 默认 1。第二段用矩阵几何，`nd_num` 默认 1，`src_d_value` 默认 `d_value`，`dst_nz_n_stride` 默认 1，`dst_nz_c0_stride` 默认 `n_value`，`src_nd_matrix_stride` 和 `dst_nz_matrix_stride` 分别默认 `n_value × src_d_value` 和 `n_value × d_value`。 |
| `kfc_c310_ssbuf=False` | 在 A5 的 UB→L1 `nd2nz` 路径上，两种取值均先 UB→GM，再 GM→L1。设为 `True` 时，在 `SET_MTE2_NZ_PARA` 之后、GM→L1 的 ND→NZ 指令之前增加一条 `WAIT_INTRA_BLOCK`；默认省略这条等待。 |

块数、块长、stride 和 padding 需绑定为非负整数，`is_pad` 为布尔值。GM→L1 在 A2/A3 不受支持，UB→L1 仅实现 `nd2nz`。schema 中保留了 `params`、`pad_params`、`nd2nz_params`，当前 handler 读取上表中的具名几何字段。可对照实际 `after=` 调用、绑定事件对依赖操作数的处理和各方向的默认值。[LayerNormV4 用例](../../ops/eng/layer_norm_v4/a2a3_ascend_c/dsl.py) · [事件构造](../../core/backend/evaluation/event_builder.py) · [DataCopyPad handler](../../core/backend/tile_op_costmodel/ascend_c_api/data_copy_pad.py)

### `T.compute.data_copy_ub2ub`

`y = T.compute.data_copy_ub2ub(src, block_count=..., block_len=..., src_stride=0, dst_stride=0)` 在 UB 内搬运并产生输出。普通 UB 临时量用赋值接收。块长和两个附加间隔以 32 B 块计，载荷为 `block_count × block_len × 32` B。省略块数取输出外维乘积（向量为 1）；省略块长取行字节数向上对齐到 32 B，最少 1 块。四个几何参数须为非负整数。

### `T.compute.fixpipe`

`T.compute.fixpipe(acc[, workspace], dst=C_slice, m_size=M, n_size=N, src_stride=..., dst_stride=..., ...)` 将 L0C 结果写到指定区域。返回式写成 `c = T.compute.fixpipe(acc, shape=(M, N), dtype=..., mem_loc="GM", ...)`。必须提供 `dst=` 或目标 `mem_loc`；显式 `dst=` 适用上述独立语句限制。M、N 为正元素维度，源、目的行距采用 Fixpipe 的布局参数，须显式给出非负值。前端格式支持 `"ROW_MAJOR"`（默认）、`"NZ"`（N 要按 16 对齐）。ROW_MAJOR 写 GM 时另传正的 `nd_num` 和非负的 `src_nd_stride`、`dst_nd_stride`，单矩阵可用 `1, 0, 0`。

默认 `en_relu=False`、`unit_flag=0`、`is_channel_split=False`、`is_to_ub=False`。缺省量化按 `"NoQuant"`；`F322F16`、`F322BF16` 表达写回时转换。标量量化路径如 `DEQF16` 向 GM 写回需 `deq_scalar`，向量量化如 `VDEQF16` 必须把 L1 的 `uint64` 工作区作为第二位置输入。A2/A3 支持 L0C→GM/L1；A5 可另选 UB，此时显式传 `is_to_ub=True`。不兼容的工作区、量化模式、存储方向会报错。[Fixpipe handler](../../core/backend/tile_op_costmodel/ascend_c_api/fixpipe.py)

### `T.compute.load_data`

`T.compute.load_data(src_l1[, scale_l1], dst=l0_slice, ...)` 从 L1 搬到 L0A 或 L0B。返回式如 `a = T.compute.load_data(src_l1, mem_loc="L0A", shape=(16, 16))`。显式 `dst=` 必须独立调用。普通 `overload="2d"`，`repeat_time=1` 为重复数，`src_stride=0`、`dst_gap=0` 为原生 2D fractal 步长/间隔，`if_transpose=False`。A2/A3 的 2D 计费每 repeat 搬 512 B，计数范围 1–255；A5 的普通 2D 路径按所选目标 tile 元素数和 dtype 计算字节数。该路径和下面的 MX 路径均依赖目标配置的 L1→L0A/B 带宽，缺少曲线时计时会报错。

`overload="3d_v2"` 可用 `params={"mExtension": M, "kExtension": K}` 传正整数元素维度，未传时由目标形状推导字节。可选 `is_set_fmatrix=False`、`fmatrix_mode="RIGHT"`、`fmatrix_config=None` 或 `l1_h/l1_w/pad_list`，及 `is_set_padding=False`、`padding_value=0`。`3d_v1` 路径未实现。A5 MX 调用须显式写 `T.compute.load_data(data_l1, scale_l1, dst=l0, overload="2d_mx")`，该 handler 分别展开数据和 scale 两次读取。当前这个 DSL 分支按普通 `ts.load_data` 收集关键字，MX handler 默认使用 packed FP4；后端的 `mx_data_mode` 不能据此当成 DSL 已透传的参数。[LoadData handler](../../core/backend/tile_op_costmodel/ascend_c_api/load_data.py)

### `T.compute.load_data_with_transpose`

`y = T.compute.load_data_with_transpose(src_l1, mem_loc="L0B", overload="v1", repeat_time=1, src_stride=0, dst_gap=0)` 产生转置后的 L0A 或 L0B 张量。前端拒绝显式 `dst=`。每次重复按 16×16 个元素计，次数须在 1–255。已实现的类型为 FP16、BF16、FP32、INT32、INT8、UINT8。使用 V1 转置参数；底层 V2 参数形式未实现。[转置 handler](../../core/backend/tile_op_costmodel/ascend_c_api/load_data_with_transpose.py)

### `T.compute.set_load_data_repeat`

`T.compute.set_load_data_repeat(repeat_stride=..., repeat_time=..., repeat_mode=..., dst_stride=...)` 设置 LoadData 的重复配置，无张量输入或结果。四项是具名的非负整数字段，`repeat_stride` 占 16 位、`repeat_time` 为 8 位次数，`repeat_mode` 只取 0 或 1。A2/A3 产生 `SET_L3D_RPT`，A5 仅更新重复配置状态。

### `T.compute.set_fmatrix`

`T.compute.set_fmatrix(l1_h, l1_w, pad_list[, mode])` 用 L1 特征图高、宽和四侧 padding 配置 FMATRIX；也可用 `T.compute.set_fmatrix(config=packed_config, mode="RIGHT")` 写寄存器配置。无张量返回。`mode` 默认 `"RIGHT"`，可选 `"LEFT"`（亦识别 `FMATRIX_RIGHT/LEFT`）。没有 `config` 时需要两个整数维度和长度为 4 的列表，缺项或非法模式报错。

### `T.compute.set_hf32`

`T.compute.set_hf32(enable_hf32=False, trans_mode=0)` 设置 MatMul 的 HF32 状态。两个字段也可按此顺序作为位置参数；`trans_mode` 只取 0 或 1，无张量输入和输出。

### `T.compute.set_hf32_mode`

`T.compute.set_hf32_mode(mode)` 接受一个必需的位置参数或 `mode=`。用 `"ENABLE"` / `"DISABLE"`、布尔值或 1/0 切换状态。A5 展开为读 CTRL、置位或清位、写回 CTRL，无张量输出。缺少 mode 或使用不支持的模式会报错。

### `T.compute.data_cache_clean_and_invalid`

`T.compute.data_cache_clean_and_invalid(tensor, cache_line="SINGLE_CACHE_LINE", dcci_dst="CACHELINE_OUT")` 对指定地址执行 cache clean/invalidate。恰好一个张量位置参数，MIR 对它记录读写效果，无返回值。A5 的 DCCI 可选择单 cache line 或 `ENTIRE_DATA_CACHE`，目的包括 `CACHELINE_ALL/UB/OUT/ATOMIC` 对应的完整枚举名。[DCCI handler](../../core/backend/tile_op_costmodel/ascend_c_api/data_cache_clean_and_invalid.py)

### `T.compute.set_l2_cache_hint`

`T.compute.set_l2_cache_hint(tensor, rw_mode="READ", cache_mode="CACHE_MODE_NORMAL")` 更新 GlobalTensor 的缓存属性。两个具名参数必填，示例值用于普通读访问。A5 对 `NORMAL/DISABLE/PERSISTENT` 的对应 cache mode 修改地址标签，`rw_mode` 记录在元数据中；A2/A3 记录描述符状态。只接受一个张量，不产生新张量，也不能借此给出实际 L2 命中率。

### `T.compute.set_atomic_add`

`T.compute.set_atomic_add()` 插入开启原子加模式的控制操作。无张量操作数、计算结果或隐含的写回。用实际写 GM 的调用描述后续写入。

### `T.compute.set_atomic_max`

`T.compute.set_atomic_max()` 插入开启原子最大值模式的控制操作。无位置参数或张量结果。

### `T.compute.set_atomic_min`

`T.compute.set_atomic_min()` 插入开启原子最小值模式的控制操作。无位置参数或张量结果。

### `T.compute.set_atomic_none`

`T.compute.set_atomic_none()` 在原子写入段结束时恢复非原子模式。无位置参数或张量结果。

### `T.compute.sync_all`

`T.compute.sync_all(is_aiv_only=True, trigger_pipe="PIPE_ALL", wait_pipe="PIPE_ALL", mix_core_aic_ratio_one=True, sync_domain="all_cores", sync_id=None)` 表达 Ascend C SyncAll 调用的跨核同步开销。无位置操作数或返回值。`is_aiv_only` 必须是布尔值，两个 pipe 可取 `PIPE_ALL`、`PIPE_MTE2`、`PIPE_MTE3`。不同实例之间的数据交接仍用 pipe token 表达；单个 subtask 内的全屏障查 `T.sync.barrier_all`。[SyncAll handler](../../core/backend/tile_op_costmodel/ascend_c_api/sync_all.py)

### `T.compute.trans_data_to_5hd`

`y0, …, y15 = T.compute.trans_data_to_5hd(x0, …, x15, overload="tensor_list", repeat_times=1, address_list_size=16)` 将 UB 地址列表转换为 5HD 布局。源码中把省略号展开为 16 个独立的位置实参和 16 个左值，各项 dtype 相同，支持 INT8、UINT8、INT16、FP16、FP32、INT32，A5 另支持 BF16。支持这套操作数的 overload 是 `tensor_list` 和 `address_array`；直接给两个 UINT64 地址张量的 `address_tensor` handler 无对应的双输入 DSL 形式。重复次数显式给 0–255；`dst_high_half`、`src_high_half` 默认 False。MIR 字段为 `dst_repeat_stride/src_repeat_stride`，当前 Ascend C handler 读的是 `dst_rep_stride/src_rep_stride`，非零重复步长需要核对成本请求。地址数不是 16 或操作数不在 UB 时会失败。[5HD handler](../../core/backend/tile_op_costmodel/ascend_c_api/trans_data_to_5hd.py)

### `T.compute.sparse_cube_load`

`tile = T.compute.sparse_cube_load(src_gm, shape=..., access_groups=1, distinct_ratio=1.0)` 描述 Cube 侧稀疏读取。输出固定驻留 L1，走 AIC MTE2；`access_groups` 为访问组数，`distinct_ratio` 为不同访问的比例。输出形状默认沿用源描述。需要逐条描述源码 DataCopy/DataCopyPad 的索引、步长与拆分时，请选对应的搬运 API 并传入切片。

### `T.compute.gemm`

`acc = T.compute.gemm(a, b, shape=..., dtype=..., transpose_a=False, transpose_b=False)` 建立 L0C 结果；也可用 `T.compute.gemm(a, b, acc, init=True)` 写已有累加器。省略 `shape` 时结果形状按 `(a.shape[-2], b.shape[-1])` 推导，输入秩不足 2 时必须显式给出。默认 dtype 沿用 A；转置后形状不适合该推导时显式写出。L0A × L0B 生成 `ts.mmad`，`accumulate` 默认 True。布尔常量 `init=True` 将其改为 False，`init=False` 表示累加。分块 K 可在首次/后续分支分别传布尔常量；尚未绑定的比较式不会切换累加标记。其他层级组合生成逻辑 `ts.gemm`。[分块 MatMul 示例](../guides/dsl_programming_guide_cn.md#cube--matmul-模型)

### `T.compute.matmul_set_tensor_a`

`T.compute.matmul_set_tensor_a(a, is_transpose_a=False, is_scalar=False)` 读取一个 A 操作数并记录 Matmul.SetTensorA 状态，无张量输出。当前成本 handler 标记 `matmul_state`，后续 Iterate 仍需显式传 A、B 和累加器。

### `T.compute.matmul_set_tensor_b`

`T.compute.matmul_set_tensor_b(b, is_transpose_b=False, is_scalar=False)` 读取一个 B 操作数并记录 Matmul.SetTensorB 状态。无张量输出。

### `T.compute.matmul_set_bias`

`T.compute.matmul_set_bias(bias)` 读取一个 bias 张量并记录设置状态，无返回张量。当前 handler 记录状态，本条不会生成独立的向量加指令。

### `T.compute.matmul_set_org_shape`

`T.compute.matmul_set_org_shape(M, N, Ka[, Kb[, Kc]])` 配置原始矩阵的元素维度。须传 3、4 或 5 个位置整数，3 个时 `Kb=Ka`，`Kc` 默认 0。成本侧要求 M、N、Ka、Kb 为正。只记录 Matmul 状态。

### `T.compute.matmul_set_single_shape`

`T.compute.matmul_set_single_shape(single_m, single_n, single_k)` 设置单核问题的 M/N/K 元素维度。恰好 3 个位置参数，均为正整数。无张量输出。

### `T.compute.matmul_iterate`

`T.compute.matmul_iterate(a, b, acc, m=..., n=..., k=..., sync=True, en_partial_sum=False)` 执行一次 MAD；独立调用写 acc，赋值形式可接收累加结果。当前 Ascend C handler 负责 L0A、L0B 到 L0C 的 MAD 阶段，要求 A/B 是二维、K 匹配。M/N/K 默认从操作数形状推导（元素），也可显式传正值。`en_partial_sum=True` 保留累加；GM/L1 输入调度需由调用方建模。[MatMul handler](../../core/backend/tile_op_costmodel/ascend_c_api/matmul.py)

### `T.compute.matmul_get_tensor_c`

`c = T.compute.matmul_get_tensor_c(acc, mem_loc="GM", shape=..., sync=True, en_atomic=0, en_sequential_write=False)` 通过 FIX 路径写回 C。必须传一个 L0C 累加器并赋给一个结果，结果定位到 GM、L1 或 UB。A5 二维 FP32 L0C→FP32 GM 行主序分支通过 Fixpipe 展开。其他组合的支持以 GetResult 的矩阵搬运路径为准。

### `T.compute.matmul_iterate_all`

`c = T.compute.matmul_iterate_all(a, b, acc, mem_loc="GM", m=..., n=..., k=..., iterate_count=1, ...)` 连续展开指定次数的 MAD + GetResult，返回写回目标。三个位置操作数和赋值目标必需。`iterate_count` 为正整数，M/N/K 以元素计，缺省从输入推导。可记录 `sync=True`、`en_atomic=0`、`en_sequential_write=False`、`wait_iterate_all=False`、`fake_msg=False`。实际成本按给定次数展开；若源码另有等待，使用对应的 Wait 调用。

### `T.compute.matmul_wait_iterate_all`

`T.compute.matmul_wait_iterate_all()` 等待本地 AICore 的 IterateAll 写回结束，handler 展开一对 FIX→MTE2 的置位和等待。无位置参数和张量输出。KFC 或跨核客户端的等待需要相应策略和配置，当前路径未覆盖。

### `T.compute.matmul_end`

`T.compute.matmul_end()` 记录 MatMul 对象结束状态，无参数和张量输出。当前 handler 记录 `matmul_state`，单独的同步等待由相应 Wait 调用表达。

## 向量计算、归约与排序

以下签名中 `out =` 表示绑定一个 MIR 结果，`[, workspace]` 表示可选的位置操作数。赋值形式通常继承输入模板的 `shape`、`dtype` 和存储层；可通过 `shape=`、`dtype=`、`mem_loc=` 描述不同的输出。要写入已有缓冲或切片，依具体 API 选择其支持的 `dst=` 形式。处理数量按元素计，`*_bytes` 按字节计。公开签名由 AST lowering 解释，后端按目标 SoC、suite 和 overload 选择 handler。[计算原语 lowering](../../core/frontend/dsl/ast_to_mir.py) · [MIR 操作契约](../../core/frontend/ir/mir/op_defs.py) · [Ascend C API handler](../../core/backend/tile_op_costmodel/ascend_c_api)

### `T.compute.abs`

`out = T.compute.abs(src)`，或 `T.compute.abs(src, dst=out_slice)`。

逐元素取绝对值，读取 `src` 并写结果区域。赋值形式默认沿用输入的形状和 dtype。

### `T.compute.add`

`out = T.compute.add(a, b)`，或 `T.compute.add(a, b, dst=out_slice)`。

按元素加（`+`），读取两个输入区域并写一个输出，生成 `ts.add`。加标量的 count 接口见 `T.compute.adds`。

### `T.compute.adds`

`out = T.compute.adds(a, b)`；标量 count 形式为 `out = T.compute.adds(src, scalar=value, count=None, is_set_mask=True)`。

前者把两个操作数写入 `ts.adds`，可用 `dst=` 指定结果切片。`scalar=` 则生成单输入 `ts.adds_scalar`，标量进入属性，`count` 以元素计，结果用赋值接收。运行时标量生产者需要进入图时用 `T.compute.adds_register`。

### `T.compute.adds_register`

`T.compute.adds_register(src, scalar_reg, dst=out_slice, count=n)`，或省略 `dst=` 后用赋值接收。

逐元素加运行时标量。向量和寄存器是两个 MIR 输入，成本请求保留标量生产依赖；`count` 为处理的元素数，DSL 默认 `None`。按源码有效长度传入。

### `T.compute.arith_progression`

`out = T.compute.arith_progression(first_term=0, common_diff=1, shape=shape, dtype="int32", count=None)`。前两项也可按位置传。

在 UB 写等差数列，`shape=` 必需。`count` 为非负元素数，省略时 handler 从一维输出长度推导；A5 当前路径要求公差非负。

### `T.compute.axpy`

`T.compute.axpy` 已在语言命名空间声明。

当前 AST lowering 没有 AXPY 分支。独立调用 `T.compute.axpy(...)` 会抛出 `NotImplementedError`。写成 `out = T.compute.axpy(...)` 时，前端只保存表达式，不生成 AXPY 指令，也不计入相应的计算成本。

### `T.compute.block_reduce_max`

`out = T.compute.block_reduce_max(src, mask=None, repeat_time=1, is_set_mask=True, dst_repeat_stride=1, src_block_stride=1, src_repeat_stride=8)`。

每个 32 B 数据块取一个最大值，一次完整的 256 B repeat 产生 8 个值。掩码、步长单位和架构限制见[固定归约参数](#固定归约参数)。

### `T.compute.block_reduce_min`

`out = T.compute.block_reduce_min(src, mask=None, repeat_time=1, is_set_mask=True, dst_repeat_stride=1, src_block_stride=1, src_repeat_stride=8)`。

每个 32 B 数据块取一个最小值，一次完整的 256 B repeat 产生 8 个值。掩码、步长单位和架构限制见[固定归约参数](#固定归约参数)。

### `T.compute.block_reduce_sum`

`out = T.compute.block_reduce_sum(src, mask=None, repeat_time=1, is_set_mask=True, dst_repeat_stride=1, src_block_stride=1, src_repeat_stride=8)`。

每个 32 B 数据块求一个和，一次完整的 256 B repeat 产生 8 个值。掩码、步长单位和架构限制见[固定归约参数](#固定归约参数)。

#### 固定归约参数

`block_reduce_*` 和 `whole_reduce_*` 的输入类型为 FP16 或 FP32。`repeat_time` 以指令重复次数计，`src_block_stride`、`src_repeat_stride` 以 32 B 块计。A2/A3 接受 0–255 次。设置掩码时，`mask` 可给有效元素数或两个整数构成的位掩码，省略时取满一个 256 B 向量。

A5 只支持结构展开。输入和输出须为同 dtype 的 UB 张量，`repeat_time` 取 1–255，`is_set_mask=True`，显式给连续有效元素数 `mask`（FP16 为 1–128，FP32 为 1–64）。`dst_repeat_stride=1` 紧密写入每次归约的输出，大于 1 时按每次输出的元素数乘步长前进，取 0 时只处理最后一次 repeat。VFSim 当前缺少该展开所需指令或状态，启用 CCE 计时会报错。[固定归约 handler](../../core/backend/tile_op_costmodel/ascend_c_api/_reduce.py)

### `T.compute.brcb`

例如 `out = T.compute.brcb(src, repeat_time=1, dst_block_stride=1, dst_repeat_stride=8)`。

建模 Brcb 块广播。`repeat_time` 是指令次数，省略时由 handler 从元素数推导。两个 stride 以 32 B 块计，省略时 DSL 会将它们写成 `None`，A5 handler 要求二者都是 uint16，因此应按源码显式传值。A5 的 E2B 分布式加载及块存储目前仅能构建指令描述，请求 VFSim 执行计时时会报错。

### `T.compute.broadcast`

`out = T.compute.broadcast(src, axis=0, shape=dst_shape)`，`axis` 也可作第二个位置参数。

在向量数据上沿指定轴广播。`shape` 指定输出形状并作为默认广播形状；显式 `broadcast_shape=` 可指定 MIR 的同名属性。tensor 尺寸按元素给出。

### `T.compute.cast`

`out = T.compute.cast(src, dtype="float32", round_mode="CAST_NONE")`，或 `T.compute.cast(src, dst=typed_slice, round_mode="CAST_NONE")`。

逐元素转换 dtype，目标 dtype 来自输出或 `dtype=`；省略两者会沿用输入 dtype。舍入模式须被目标架构的源/目的 dtype 组合支持。

### `T.compute.compare`

`out = T.compute.compare(a, b, compare_mode="EQ", overload="count", count=128, shape=(16,), dtype="uint8")` 将 128 个 FP16 元素的比较结果写为 16 字节的打包掩码。

`count` 是每个输入参与比较的元素数。A2/A3 的 count 形式要求显式给出。A5 的 count 形式要求 `count × 输入元素字节数` 为 256 的整数倍；省略 `count` 时，handler 从输出掩码的形状推导，可能低估比较范围或触发对齐错误。A5 目的为 UB 中打包的 INT8/UINT8。另一种 `overload="mask"` 形式使用 `mask=`、`is_set_mask=True`、`repeat_time=1`，并可指定以 32 B 块计的 `src0_block_stride=src1_block_stride=1`、`src0_repeat_stride=src1_repeat_stride=8`。[Compare handler](../../core/backend/tile_op_costmodel/ascend_c_api/compare.py)

### `T.compute.compare_scalar`

在 A5 上比较 UB 张量与一个标量，结果按每元素 1 bit 打包在 UINT8 UB 中。count 形式显式传入参与比较的元素数和输出形状。下面的示例比较 128 个 FP16 元素，产生 16 字节的掩码，可保存为 Python 文件运行。

```python
import tilesim as ts
from tilesim import T


@T.prim_func
def compare_zero():
    with T.task("compare", grid=(1,), core_type="AIV"):
        src = T.alloc.ub((128,), "float16")
        out = T.compute.compare_scalar(src, scalar=0, compare_mode="EQ", overload="count",
                                       count=128, shape=(16,), dtype="uint8")


result = ts.simulate_operator(
    compare_zero, target=ts.BuiltinHardwareTarget(ts.ArchName.N950PR_9579, aic_core_num=1, aiv_core_num=2),
    costmodel_selection=ts.CostModelSelection(suite=ts.CostModelSuite.ASCEND_C_API, fallback_suite=None),
)
assert result.tuning_result["event_summary"]["op_counts"]["compare_scalar"] == 1
```

**mask 形式。** DSL 默认 `overload="mask"`。A5 的这个分支限 16 位和 32 位输入，需要显式传 `mask=`，取连续有效元素数或两个位图值；`None` 会报错。`repeat_time` 为 0–255 次，默认 1，`is_set_mask` 默认 `True`，`src_block_stride=1`、`src_repeat_stride=8` 以 32 B 块计。在上例的 FP16 输入及 UINT8 输出上，改用 `overload="mask", mask=128` 或 `mask=(1, 1)` 可以展开指令，但当前配套 VFSim 在 `VLDS` 上收到两个源操作数，只接受一个，该配置下的 mask 形式尚不能计时。[CompareScalar handler](../../core/backend/tile_op_costmodel/ascend_c_api/compare_scalar.py)

### `T.compute.cumsum`

`out = T.compute.cumsum(src)`，或 `T.compute.cumsum(src, dst=out_slice)`。

建模前缀和，读取 `src` 并写结果区域。当前 DSL 降为单输入 `ts.cumsum`，此入口不传扫描轴、反向或 exclusive 属性。

### `T.compute.div`

`out = T.compute.div(a, b)`，或 `T.compute.div(a, b, dst=out_slice)`。

按元素除（`÷`），读取两个输入区域并写一个输出，生成 `ts.div`。

### `T.compute.duplicate`

`out = T.compute.duplicate(scalar=0, count=None, is_set_mask=True, shape=..., dtype=..., mem_loc="UB")`；标量也可作第一个位置参数。

将标量复制到输出，生成零输入的 `ts.duplicate`。`count` 以元素计。常量标量本身没有目标向量的元数据，建模时应指定目标形状、dtype 与位置。

### `T.compute.equal`

`out = T.compute.equal(a, b)`，或 `T.compute.equal(a, b, dst=out_slice)`。

按元素比较相等（`==`），读取两个输入区域并写一个输出，生成 `ts.equal`。输出的形状和 dtype 默认随 `a`；需要特定掩码布局时显式给出输出元数据。

### `T.compute.exp`

`out = T.compute.exp(src[, workspace], cal_count=None, is_reuse_source=False, taylor_expand_level=0, tmp_buffer_bytes=None)`。

计算指数并返回张量。Ascend C 高阶 Exp 的输入与输出须同为 FP16 或同为 FP32，`cal_count` 为非负元素数，不能超过任一端的长度。`taylor_expand_level=0` 时 handler 直接调用基础 Exp，计时不使用工作区。展开级别为 1–255 时，可将工作区作为第二个位置参数，若同时传 `tmp_buffer_bytes`，该值须等于工作区字节数。省略工作区时须指定正整数 `tmp_buffer_bytes`，以字节计。显式 `dst=` 会被 lowering 拒绝。

### `T.compute.extract`

`values, indices = T.compute.extract(sorted_pairs, repeat_time=r)`。

从已排序的交错数据提取数值和索引。一个输入须对应两个结果名；源数据采用 FP16/FP32 值的布局。`repeat_time` 以 32 个值为一组计，范围 0–255，handler 要求显式传入。

### `T.compute.fill`

`T.compute.fill(dst, value)` 或 `T.compute.fill(dst)`。

lowering 只读取第二个**位置**参数，省略取 `0.0`；传关键字 `value=` 不会作为填充值读取。当前将 `dst` 同时作为 `ts.muls` 的输入和输出，并把 `value` 写入 `scalar` 属性。建模 Ascend C `Duplicate` 的写入和计费应使用 `T.compute.duplicate`。

### `T.compute.gather_mask`

`out = T.compute.gather_mask(src, src1_pattern=p, repeat_time=r, reduce_mode=False, mask=0, src0_block_stride=1, src0_repeat_stride=8, src1_repeat_stride=0)`。

按立即数模式 `p`（1–7）选择元素，写一个结果。`repeat_time`（别名 `repeat_times`）为指令次数，stride 以 32 B 块计；handler 要求有效模式和重复数。A5 的完整执行需要 VSLDB/VSQZ 等语义，当前 Ascend C 路径会报告 VFSim 计时缺口。

### `T.compute.gelu`

`out = T.compute.gelu(src, workspace, data_size=n, high_precision=False, high_performance=False)`，也可用 `dst=out_slice` 写回。

两个位置参数均必需。临时 UB 作为读写区域计入依赖，`data_size` 以元素计。检查 FP16/FP32 数据、有效长度和临时空间；当前 handler 对缺少 Reciprocal 模型的 `high_performance=True` 路径报错。

### `T.compute.get_acc_val`

`reg = T.compute.get_acc_val(reduced)`，或 `T.compute.get_acc_val(reduced, dst=reg)` 写入已声明的标量寄存器。

保留对归约生产者的依赖，将累积结果读入 shape 为 `[1]` 的 FP32 `REG`。dav-c220 handler 校验单输入和标量寄存器结果。

### `T.compute.greater_equal`

`out = T.compute.greater_equal(a, b)`，或 `T.compute.greater_equal(a, b, dst=out_slice)`。

按元素比较大于等于（`>=`），读取两个输入区域并写一个输出，生成 `ts.greater_equal`。输出的形状和 dtype 默认随 `a`；需要特定掩码布局时显式给出输出元数据。

### `T.compute.init_global_memory`

`out = T.compute.init_global_memory(value, src=gm_template, count=None)`，初值也可写作 `value=`。

用常量初始化 GM 数据。`src=` 是生成输出元数据所需的模板，MIR 不把它列为读取操作数。目标须在 GM；`count` 为写入元素数，一维目标可以省略并由长度推导。

### `T.compute.layer_norm`

`out, mean, rstd = T.compute.layer_norm(x, gamma, beta, workspace, epsilon=e, a_length=m, r_length=n, r_length_with_padding=p)`。

归一化 `m` 行，每行 `n` 个有效元素，含 padding 的行长为 `p`。`epsilon` 用于方差稳定项。临时工作区读写，`mean` 和 `rstd` 是 `[m]` FP32 张量。可设 `is_reuse_source=False`、`is_no_gamma=False`、`is_no_beta=False`、`loop_round=1`；DSL 仍要求四个位置参数及三个结果名。

### `T.compute.leaky_relu`

`out = T.compute.leaky_relu(src, slope, count=None, is_set_mask=True)`，`slope` 也可写成 `scalar=`。

负半轴使用给定斜率，写一个输出。`count` 是元素数，`is_set_mask` 控制设置向量掩码；缺少斜率时 lowering 报错。

### `T.compute.ln`

`out = T.compute.ln(src)`，或 `T.compute.ln(src, dst=out_slice)`。

逐元素计算自然对数，读取 `src` 并写结果区域。赋值形式默认沿用输入的形状和 dtype。

### `T.compute.log`

`out = T.compute.log(src)`，或 `T.compute.log(src, dst=out_slice)`。

用 Ascend C `Log` 的模型计算对数，读取 `src` 并写结果区域。lowering 产生 `ts.log`；源码调用 `Ln` 时使用 `T.compute.ln`，以保留原操作码。

### `T.compute.max`

`out = T.compute.max(a, b)`，或 `T.compute.max(a, b, dst=out_slice)`。

按元素取较大值（`max`），读取两个输入区域并写一个输出，生成 `ts.max`。跨元素归约分别使用 `T.compute.reduce_max` 或 `T.compute.reduce_min`。

### `T.compute.merge_pairs`

`T.compute.merge_pairs(pairs, selection_indices, dst=packed_ub, queue_count=q, queue_length=n)`。

按选择索引合并已排序的 UB 队列，保留选择缓冲的读依赖。`q` 是队列数，`n` 是每队列的 pair 数，`packed_pairs=True` 为默认。输入/输出成对缓冲至少各容纳 `2*q*n` 个 32 位字，选择数组至少有 `q` 项。

### `T.compute.min`

`out = T.compute.min(a, b)`，或 `T.compute.min(a, b, dst=out_slice)`。

按元素取较小值（`min`），读取两个输入区域并写一个输出，生成 `ts.min`。跨元素归约分别使用 `T.compute.reduce_max` 或 `T.compute.reduce_min`。

### `T.compute.mrg_sort`

`out = T.compute.mrg_sort(q0, q1[, q2, q3], element_lengths=lengths, valid_bit=0b1111, repeat_time=r, if_exhausted_suspension=False)`。

合并已排序队列。`lengths` 必含四个以元素计的长度，`valid_bit` 用 `0b0011`、`0b0111` 或 `0b1111` 选两到四队列。`repeat_time` 为 0–255 次，别名 `repeat_times`。每队列长度上限为 A5 的 65535、A2/A3 的 4095；handler 校验队列配置。

### `T.compute.mul`

`out = T.compute.mul(a, b)`，或 `T.compute.mul(a, b, dst=out_slice)`。

按元素乘（`×`），读取两个输入区域并写一个输出，生成 `ts.mul`。右侧为立即数时可用 `T.compute.muls` 表达标量乘法。

### `T.compute.muls`

`out = T.compute.muls(src, scalar)`，或 `T.compute.muls(src, scalar, dst=out_slice)`。

生成单输入 `ts.muls`。第二个位置参数作为 `scalar` 属性；需要显式保留标量寄存器读依赖时使用 `T.compute.muls_register`。

### `T.compute.muls_register`

`T.compute.muls_register(src, scalar_reg, dst=out_slice, count=n)`，或省略 `dst=` 后用赋值接收。

逐元素乘运行时标量。向量和寄存器是两个 MIR 输入，成本请求保留标量生产依赖；`count` 为处理的元素数，DSL 默认 `None`。按源码有效长度传入。

### `T.compute.normalize`

`out, rstd = T.compute.normalize(mean, variance, x, gamma, beta, workspace, epsilon=e, a_length=m, r_length=n, r_length_with_padding=p)`。

用已给出的均值和方差归一化，写输出、`[m]` FP32 `rstd` 和工作区。`m` 是行数，`n`、`p` 是有效和分配的每行元素数。可设 `is_reuse_source=False`、`is_no_gamma=False`、`is_no_beta=False`；操作数顺序固定。

### `T.compute.power`

`out = T.compute.power(base, exponent[, workspace], cal_count=None, is_reuse_source=False, power_algo="DEFAULT", shared_tmp_bytes=None)`。

输入可为张量/张量、标量/张量、张量/标量。数值字面量可以直接识别，表达式可用 `scalar_side="base"` 或 `"exponent"` 指定，两个操作数不能同时为标量。可选第三个位置参数是显式工作区；`cal_count` 为元素数，`shared_tmp_bytes` 为字节。A5 按 dtype 和算法选择 `INTRINSIC` 或 `DOUBLE_FLOAT_TECH` 等路径，后者要求相应的共享 UB 工作区。

### `T.compute.reduce_max`

`out = T.compute.reduce_max(src, axis=0, keepdim=False)`。Ascend C 形式为 `out = T.compute.reduce_max(src[, workspace], overload=..., cal_index=False, ...)`。

沿轴取最大值时，`axis=` 须能在 lowering 时解析为整数，否则会报类型错误。整数轴也可作为第二个位置参数，尚未解析的第二个位置参数会被当作工作区。用 `shape=` 标注实际输出。省略 `independent_reductions` 时为 False。当前 lowering 会把显式传入的 `independent_reductions=False` 也记为 True，因此仅在需要独立归约时传 `independent_reductions=True`。

Ascend C 的 `high_level` 可给 `pattern="DEFAULT"`、`src_shape=[first,last]`（元素数）、`src_inner_pad=False`、`is_reuse_source=False`。可选工作区作为读写操作数。基础 `count` 形式给 `count=`（元素数），`mask`/`basic` 形式给 `mask=`、`repeat_time=`、`src_repeat_stride=`（32 B 块），是否支持由目标 handler 决定。`cal_index` 表达是否计算索引，此 DSL 入口仍只有一个结果。

### `T.compute.reduce_min`

`out = T.compute.reduce_min(src, axis=0, keepdim=False)`。Ascend C 形式为 `out = T.compute.reduce_min(src[, workspace], overload=..., cal_index=False, ...)`。

沿轴取最小值时，`axis=` 须能在 lowering 时解析为整数，否则会报类型错误。整数轴也可作为第二个位置参数，尚未解析的第二个位置参数会被当作工作区。用 `shape=` 标注实际输出。省略 `independent_reductions` 时为 False。当前 lowering 会把显式传入的 `independent_reductions=False` 也记为 True，因此仅在需要独立归约时传 `independent_reductions=True`。

Ascend C 的 `high_level` 可给 `pattern="DEFAULT"`、`src_shape=[first,last]`（元素数）、`src_inner_pad=False`、`is_reuse_source=False`。可选工作区作为读写操作数。基础 `count` 形式给 `count=`（元素数），`mask`/`basic` 形式给 `mask=`、`repeat_time=`、`src_repeat_stride=`（32 B 块），是否支持由目标 handler 决定。`cal_index` 表达是否计算索引，此 DSL 入口仍只有一个结果。

### `T.compute.reduce_sum`

`out = T.compute.reduce_sum(src, axis=0, keepdim=False)`。Ascend C 形式为 `out = T.compute.reduce_sum(src[, workspace], overload=..., is_set_mask=False, ...)`。

沿轴求和时，`axis=` 须能在 lowering 时解析为整数，否则会报类型错误。整数轴也可作为第二个位置参数，尚未解析的第二个位置参数会被当作工作区。用 `shape=` 标注实际输出。省略 `independent_reductions` 时为 False。当前 lowering 会把显式传入的 `independent_reductions=False` 也记为 True，因此仅在需要独立归约时传 `independent_reductions=True`。

Ascend C 的 `high_level` 可给 `pattern="DEFAULT"`、`src_shape=[first,last]`（元素数）、`src_inner_pad=False`、`is_reuse_source=False`。可选工作区作为读写操作数。基础 `count` 形式给 `count=`（元素数），`mask`/`basic` 形式给 `mask=`、`repeat_time=`、`src_repeat_stride=`（32 B 块），是否支持由目标 handler 决定。`is_set_mask` 控制设置掩码。

### `T.compute.relu`

`out = T.compute.relu(src)`，或 `T.compute.relu(src, dst=out_slice)`。

逐元素计算 `max(x, 0)`，读取 `src` 并写结果区域。赋值形式默认沿用输入的形状和 dtype。

### `T.compute.rsqrt`

`out = T.compute.rsqrt(src, overload="count", count=None)`，或 `T.compute.rsqrt(src, dst=out_slice, overload="mask", mask=None, repeat_time=1, is_set_mask=True)`。

逐元素取平方根的倒数。dav-c220 的 Ascend C handler 接受同 dtype 的 FP16/FP32 UB 输入输出。`count` 按元素，`mask` 为活动元素数或两段位掩码；块距 `dst_block_stride=src_block_stride=1`、重复间步长 `dst_repeat_stride=src_repeat_stride=8` 均以 32 B 块计，`repeat_time` 为 0–255 次。传 `dst=` 时必须独立调用，输出形状、dtype 和存储层由切片决定。

### `T.compute.scalar_aiv`

`T.compute.scalar_aiv()`。

在 task 中产生一个无张量输入输出的 AIV 标量工作事件，可带 `pipeline_stage=` 等性能标注。需要表达具体标量值的依赖和计算时查 `T.compute.scalar_expr`。

### `T.compute.scalar_expr`

`reg_out = T.compute.scalar_expr(reg_in, operation=op, scalar=None)`，或 `T.compute.scalar_expr(reg_in, dst=reg_out, operation=op, scalar=None)` 写入已声明的标量寄存器。

在一个 FP32 REG 输入上建模有依赖的标量表达式，返回 `[1]` FP32 REG。dav-c220 路径识别 `neg`、`add`、`sqrt`、`reciprocal`；如 `operation="add", scalar=epsilon`。缺少对应架构指令计时或未知操作时报错。

### `T.compute.select`

`out = T.compute.select(a, b)`，或 `T.compute.select(a, b, dst=out_slice)`。

DSL 的该分支只取两个输入，生成两输入的 `ts.select`。需要显式字节掩码、标量候选和临时缓冲时使用 `T.compute.select_with_bytes_mask`；三参 `where(mask, a, b)` 不在此签名中。

### `T.compute.select_with_bytes_mask`

`out = T.compute.select_with_bytes_mask(src, mask, workspace, scalar=v, scalar_side=side, first_axis=m, src_last_axis=n, mask_last_axis=p, is_reuse_mask=True, tmp_buffer_bytes=None)`。

按字节掩码在张量与标量之间选择。`side` 必须为 `"src0"` 或 `"src1"`，三项轴长以元素计，`p >= n`。显式工作区及可复用 mask 的读写进入依赖，`tmp_buffer_bytes` 是字节数，传入时须与工作区大小匹配。

### `T.compute.set_cmp_mask`

`T.compute.set_cmp_mask(mask_tensor)`。

用一个张量设置向量比较掩码状态，生成 `ts.set_cmp_mask`，无张量结果；位置操作数必须正好一个。

### `T.compute.set_value`

`T.compute.set_value(reg, dst=ub_slice, dependency_source="scalar_ub")`。

将一个 FP32 标量从 REG 写到一个元素的 FP32 UB 切片，产生写效应。来自累加器的结果可用 `dependency_source="accumulator"`；目标范围或存储层不符时 handler 报错。

### `T.compute.sigmoid`

`out = T.compute.sigmoid(src[, workspace], cal_count=None, is_reuse_source=False, tmp_buffer_bytes=None)`。

计算 Sigmoid 并返回张量。可选的第二操作数切换到显式临时缓冲；省略时为框架分配模式。`cal_count` 以元素计，`tmp_buffer_bytes` 以字节计。A5 要求匹配的 FP16/FP32 输入和输出；显式工作区须满足其 UB/dtype 要求。

### `T.compute.softmax`

`out = T.compute.softmax(src[, workspace], tiling=tiling, shape_info=info)`；`out, exp_sum, row_max = T.compute.softmax(src[, workspace], tiling=tiling, shape_info=info, stats_shape=shape, stats_dtype=dtype)`。

输出个数选择普通或带统计量的 overload，第二个输入选择显式工作区。`tiling` 和 `shape_info` 描述实际分块和逻辑尺寸，统计量形状按元素给出。可设 `is_reuse_source=False`、`is_basic_block=False`、`config=None`。两输出或缺少多输出路径要求的统计量描述时无法得到所需签名。

### `T.compute.softmax_flash_v2`

`out, exp_sum, row_max = T.compute.softmax_flash_v2(src[, workspace], ...)`；更新形式为 `out, exp_sum, row_max, rescale = T.compute.softmax_flash_v2(src, old_sum, old_max[, workspace], ...)`。

两种形式均传 `tiling=`、`shape_info=`、`stats_shape=` 和 `stats_dtype=`。输入输出个数决定 `is_update`；更新形式读取旧统计量，第四个输出使用源 dtype。`stats_shape` 以元素计。`is_basic_block`、`is_data_format_nz`、`is_output_reduce_max` 默认 `False`，`config` 默认 `None`。要与所选架构的数据格式、统计宽度和有效长度一致。

### `T.compute.sort`

`values, indices = T.compute.sort(src, src_index, workspace, count=n, is_reuse_source=False, sort_type="RADIX_SORT", is_descend=False)`。

`count` 为排序元素数；工作区会被读写。返回值分别继承数值和索引输入的 dtype。A5 的 `MERGE_SORT` 分支要求 FP16/FP32 及相应的元素数对齐；可用类型随架构和排序算法变化。

### `T.compute.sort32`

`pairs = T.compute.sort32(src, src_index, repeat_time=r)`，索引也可写成 `src1=src_index`。

每轮排序 32 个值及关联索引，产出交错的值和索引。API 的索引输入用于表达 32 位索引，缺少第二操作数会报错。`repeat_time` 为 0–255 次，成本 handler 要求显式传入。

### `T.compute.sort_pairs`

`T.compute.sort_pairs(keys, indices, dst=packed_ub, count=n)`。

将两个 UB 输入的 32 位 key/index 排序后写成成对的数据。`packed_pairs=True` 为默认。`n` 含 padding，以元素计，必须为 32 的倍数，目标至少容纳 `2*n` 个 32 位字。必须显式指定 UB 输出。

### `T.compute.sqrt`

`out = T.compute.sqrt(src)`，或 `T.compute.sqrt(src, dst=out_slice)`。

逐元素开平方，读取 `src` 并写结果区域。赋值形式默认沿用输入的形状和 dtype。

### `T.compute.sub`

`out = T.compute.sub(a, b)`，或 `T.compute.sub(a, b, dst=out_slice)`。

按元素减（`−`），读取两个输入区域并写一个输出，生成 `ts.sub`。

### `T.compute.swish`

`out = T.compute.swish(src, data_size=n, scalar_value=beta, is_reuse_source=False)`。

在 `n` 个元素上模拟带系数 `beta` 的 Swish。`scalar_value` 要求数值，`data_size` 要求正整数；源或输出切片太小时 A5 handler 报错。

### `T.compute.tanh`

`out = T.compute.tanh(src, cal_count=None, is_reuse_source=False)`。

计算双曲正切。`cal_count` 以元素计，A5 要求正整数及匹配的 FP16/FP32 输入输出；此 DSL 入口只接收一个张量操作数。

### `T.compute.topk`

单输出形式面向通用 `ts.topk`。例如输入为 `(M, 128)`，每行取 8 项时写 `out = T.compute.topk(src, src, shape=(M, 8))`，也可用 `T.compute.topk(src, src, dst=out_buf[0:M, 0:8])`。第二个位置参数必须给出，MIR 只读取第一个输入。910B1 的 PLAIN handler 近似计算 radix 趟数，从同秩输出的末轴推导 `k`。省略输出形状和目的切片时沿用源形状，示例中的 `k` 就变为 128。此形式的 `k=`、`dim=`、`sorted=` 都不会传入成本模型。[PLAIN TopK handler](../../core/backend/tile_op_costmodel/plain_ops/vec_op.py)

Ascend C 双输出形式为 `values, indices = T.compute.topk(src, src_index, finish, workspace, k=k, outter=m, inner=n_aligned, n=n_valid, topk_tiling=tiling)`，生成 `ts.topk_ascend_c`。四个输入和五个关键字必填。`outter` 是行数，`inner`、`n`、`k` 分别是每行对齐后的、有效的和选出的元素数。两个输出的默认形状均为 `[outter, k]`，可用 `output_shape=` 覆盖，索引输出为 int32。默认值为 `is_largest=True`、`sorted=True`、`is_init_index=False`、`is_has_finish=False`、`is_reuse_src=False`、`topk_mode="TOPK_NORMAL"`、`algo="DEFAULT"`、`order="UNSET"`。

MIR 将 `src` 和临时缓冲 `workspace` 均登记为读写。`is_largest` 选择取最大或最小，`sorted` 指定是否对选中项排序。A5 在 `is_init_index=False` 时生成索引，取 `True` 时使用 `src_index`。`topk_tiling` 是随调用记录的 tiling 描述，当前 handler 直接读取 `outter`、`inner`、`n` 和 `k` 计算规模。`finish` 在 `is_has_finish=False` 时也须提供。当前 A5 展开未按 finish 内容裁剪行数。

A2/A3 以 Sort 和两次 UB→UB 搬运展开。A5 要求输入输出均在 UB，值的输入输出 dtype 一致，索引输入和输出均为 int32。`outter` 须为正且源至少有 `outter × inner` 个元素，`inner` 是 32 的正整数倍，`0 < n <= inner` 且 `0 < k <= inner`。`TOPK_NORMAL` 的 `inner <= 4096`，`TOPK_NSMALL` 要求 `inner == 32`。A5 的 radix 直方图与 gather 展开仍有计时缺口，例如单行 FP32 的 `TOPK_NORMAL, sorted=False` 在启用 CCE 计时时会报错。[A2/A3 TopK handler](../../core/backend/tile_op_costmodel/ascend_c_api/high_level_extra.py) · [A5 TopK handler](../../core/backend/tile_op_costmodel/ascend_c_api/topk.py)

### `T.compute.view`

`out = T.compute.view(src, shape=..., offsets=...)`。

建立 UB 子区域视图，生成 `ts.view`，结果位置为 UB。`shape` 和各轴 `offsets` 以元素计，形状默认随输入，偏移默认为各轴 0。用于描述区间；跨层搬运用 `T.copy`。

### `T.compute.whole_reduce_max`

`out = T.compute.whole_reduce_max(src, mask=None, repeat_time=1, is_set_mask=True, dst_repeat_stride=1, src_block_stride=1, src_repeat_stride=8, order="ORDER_VALUE_INDEX")`。

每次 repeat 归约出最大值及其索引。`order` 可取 `ORDER_VALUE_INDEX`、`ORDER_INDEX_VALUE`、`ORDER_ONLY_VALUE` 或 `ORDER_ONLY_INDEX`。按所选布局给出结果形状。掩码、步长单位和架构限制见[固定归约参数](#固定归约参数)。

### `T.compute.whole_reduce_min`

`out = T.compute.whole_reduce_min(src, mask=None, repeat_time=1, is_set_mask=True, dst_repeat_stride=1, src_block_stride=1, src_repeat_stride=8, order="ORDER_VALUE_INDEX")`。

每次 repeat 归约出最小值及其索引。`order` 可取 `ORDER_VALUE_INDEX`、`ORDER_INDEX_VALUE`、`ORDER_ONLY_VALUE` 或 `ORDER_ONLY_INDEX`。按所选布局给出结果形状。掩码、步长单位和架构限制见[固定归约参数](#固定归约参数)。

### `T.compute.whole_reduce_sum`

`out = T.compute.whole_reduce_sum(src, mask=None, repeat_time=1, is_set_mask=True, dst_repeat_stride=1, src_block_stride=1, src_repeat_stride=8)`。

每次 repeat 将向量中参与归约的元素求和，写一个和。掩码、步长单位和架构限制见[固定归约参数](#固定归约参数)。

## 从 DSL 查到 MIR 和成本模型

遇到 trace 中的操作名，可按下表回查模型。实际分派还取决于目标架构、suite 和版本。

| DSL 工作 | lowering 结果 | 核对内容 |
| --- | --- | --- |
| `T.task`、`for i in T.serial(...)` | `TaskOp`、`ForOp` | grid 控制实例数，循环控制每个实例内的工作次数。 |
| `T.copy(src, dst)` | `ts.copy` | 源和目的 region 决定存储路径与字节数。 |
| `T.compute.add(a, b)` | `ts.add` | OpDef 对应 `TileOpCode.ADD`。 |
| `T.compute.gemm(a, b, acc, ...)` | `ts.mmad` 或 `ts.gemm` | 按两侧输入所在存储区区分，见 [T.compute.gemm](#tcomputegemm)。 |
| `pipe.push(...)`、`pipe.pop(...)` | `ts.channel_push`、`ts.channel_pop` | 核对 channel、token、stage 和逻辑读者。 |
| `T.sync.barrier_all()` | `ts.barrier_all` | 核对屏障两侧的事件依赖。 |

查询其他原语时，从 [DSL lowering](../../core/frontend/dsl/ast_to_mir.py) 确定该调用生成的 MIR 操作，在 [OpDef](../../core/frontend/ir/mir/op_defs.py) 找到对应的 `TileOpCode`，再按目标架构和 suite 查询对应的 handler。[TileOp registry](../costmodel/tileop_costmodel_registry.md)

## 单块 MatMul 示例

将下面的代码保存为 Python 文件后运行。这个 AIC task 计算一个 16 × 16 输出块，A、B 从 GM 经 L1 搬到 L0A、L0B，结果从 L0C 写回 GM。

```python
import tilesim as ts
from tilesim import T


@T.prim_func
def matmul(A: T.Tensor((16, 16), "float16"),
           B: T.Tensor((16, 16), "float16"),
           C: T.Tensor((16, 16), "float32")):
    with T.task("compute", grid=(1,), core_type="AIC") as tile:
        a_l1 = T.alloc.l1((16, 16), "float16")
        b_l1 = T.alloc.l1((16, 16), "float16")
        a_l0 = T.alloc.l0a((16, 16), "float16")
        b_l0 = T.alloc.l0b((16, 16), "float16")
        acc = T.alloc.l0c((16, 16), "float32")
        T.copy(A[0:16, 0:16], a_l1)
        T.copy(B[0:16, 0:16], b_l1)
        T.copy(a_l1, a_l0)
        T.copy(b_l1, b_l0)
        T.compute.gemm(a_l0, b_l0, acc, init=True)
        T.copy(acc, C[0:16, 0:16])


target = ts.BuiltinHardwareTarget(ts.ArchName.N910B1, aic_core_num=1, aiv_core_num=2)
result = ts.simulate_operator(matmul, target=target)
print(result.latency)
```

多块 tiling、分核和流水交接见[算子建模指南](../guides/operator_modeling_guide.md)。
