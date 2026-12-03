# TS-MIR Specification

TS-MIR 是 TileSim Modeling IR。它表达 tile 级建模语义，不承诺通用编译器能力。

## 1. 基本对象

### Module

包含多个 `FuncOp`。第一阶段通常一个 module 只有一个 kernel function。

### FuncOp

字段：

- `name`
- `args`
- `symbols`
- `body`
- `channels`
- `attrs`

### Value

表示 SSA value 或命名对象引用。

字段：

- `name`
- `type`
- `origin_name`
- `attrs`

### Symbol

表示动态 shape、tiling、dtype、mem_loc 等外部绑定值。

字段：

- `name`
- `type`: `index | int | bool | dtype | memloc`
- `constraints`
- `source`

## 2. 核心节点

### TaskOp

结构化 task region。

字段：

- `name`
- `indices`
- `ranges`
- `body`
- `attrs`

常用 attrs：

- `core_type`: `AIC | AIV | MIX`
- `mapping`
- `cv_group_expr`
- `aiv_lane_expr`
- `order_expr`
- `sync_scope`

`TaskOp` 保存工作模板与索引范围。Planner 按范围展开 `SubTask` 实例，并以实例为单位绑定核和排序。硬件核组数量来自 backend config，执行类型由 `core_type` 指定。[DSL 的 task 与 grid](../reference/dsl_api_reference.md#task-与-grid)

### ForOp

结构化循环。默认不在前端静态展开。

字段：

- `index`
- `start`
- `end`
- `step`
- `body`
- `iter_args`
- `attrs`

`iter_args` 第一阶段可选；当存在 online softmax、scan、accumulate 等 loop-carried state 时必须显式表达。

### IfOp

结构化条件分支。

字段：

- `condition`
- `then_body`
- `else_body`
- `results`
- `attrs`

第一阶段可限制：不支持复杂 if-result；分支后需要继续使用的标量再引入 `yield`。

### MirOp

统一 tile/tensor/host op。

字段：

- `op`
- `inputs`
- `outputs`
- `attrs`
- `effects`
- `loc`

每个操作在 [op_defs.py](../../core/frontend/ir/mir/op_defs.py) 按 MIR 名称登记一个 [OpDef](../../core/frontend/ir/mir/schema.py)，声明对应的 `TileOpCode`、输入输出、属性和 effects。`normalize_attrs` 填充默认值，并检查必填项、未知属性和取值类型。[verify_op](../../core/frontend/ir/mir/verifier.py) 按定义检查操作数，再检查专用约束、effects 和内存位置。新增共享操作时，在此定义契约并同步修改对应前端的 lowering。完整校验规则见 [Verifier](verifier_rules.md)。

通道同步操作用属性指定 channel、token 和 stage。可选属性按操作区分。

- `ts.channel_push` 接受 `workspace_slot` 和 `fanout`。
- `ts.channel_pop` 接受 `consumer`。
- `ts.barrier_all`

它们主要影响 SubTaskGraph/EventEvaluator 的依赖关系，不一定生成有耗时的计算 event。

矩阵计算根据输入存储位置选择 MIR 操作。

- `ts.mmad`: L0A/L0B -> L0C，映射 `TileOpCode.MMAD`。
- `ts.gemm`: L1/L1 -> L0C 或更高层 GEMM 建模，映射 `TileOpCode.GEMM`。

DSL `T.compute.gemm` lowering 时会根据输入 mem_loc 选择 `ts.mmad` 或 `ts.gemm`。

## 3. Channel

`ChannelDef` 表达 task 间 token 依赖。

字段：

- `name`
- `mode`: `fifo | broadcast`
- `capacity`
- `fanout`
- `producers`
- `bind`: `same_cv_group | global`
- `attrs`

`QueuePipe` 对应 `mode=fifo, fanout=1`。`BroadcastPipe` 对应 `mode=broadcast`，由多个逻辑读者消费同一 token。两者都可用 `producers` 声明同一 token 的生产者数。固定槽 pipe 的 DSL 参数 `slot` 下沉为 `ts.channel_push` 的 `workspace_slot` 属性。

## 4. TensorRegion

`TensorRegion` 是依赖分析核心。

字段：

- `base`: storage identity
- `offsets`
- `sizes`
- `mem_loc`
- `dtype`
- `layout`
- `alias_set`

依赖分析必须使用 `base + offsets + sizes + alias_set`，不能只依赖 tensor name。

## 5. Effects

每个会访问 tensor 的 op 必须声明 effects：

- `read(region)`
- `write(region)`
- `read_write(region)`

`mmad(acc, a, b)` 通常是：

```text
read(a), read(b), read_write(acc)
```

`copy(dst, src)` 通常是：

```text
read(src), write(dst)
```

## 6. SSA 边界

TS-MIR 只对标量、shape、task index、临时 value 做 SSA。tensor storage 不通过普通 SSA 版本号表示写入历史，写入历史由 effects 和 Event View trackers 管理。

## 7. SubTaskGraph 边界

SubTaskGraph 阶段只求值：

- task grid/range。
- subtask index。
- channel push/pop token。
- 基于 channel 的 producer/consumer 依赖。

SubTask body 内的 for/if/op 不在这个阶段全量展开。它们等到 EventEvaluator 选中 subtask 后再局部求值。

## 8. Verifier 最小规则

第一阶段 verifier 至少检查：

- task index 和 ranges 数量一致。
- tensor region offsets/sizes 维度一致。
- effect 必须引用合法 tensor region。
- op schema 中必需 attrs 存在。
- `cv_group/aiv_lane` 不直接写死到 DSL primitive 中，只能作为 attrs 或 mapping 产物。
- channel pop 必须能找到匹配 producer，或被声明为外部输入 token。
