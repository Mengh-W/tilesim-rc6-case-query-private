# TileSim DSL TileOp 与 CostModel 对照表

本文档说明 TileSim DSL 的公开写法，以及每一种 DSL 写法如何映射到 TS-MIR、TileOpCode 和后端 costmodel。

DSL 采用按语义域分层的 API：

| 语义域 | 写法 | 含义 |
|---|---|---|
| 调度 | `T.task(...)` | 定义可调度 task、grid、core type。 |
| 存储 | `T.alloc.gm/ub/l1/l0a/l0b/l0c(...)` | 声明建模用 storage。 |
| 搬运 | `T.copy(src, dst, ...)` | 显式数据搬运。 |
| 计算 | `T.compute.*(...)` | 所有会进入计算类 TileOp costmodel 的 DSL 入口。 |
| 同步 | `T.sync.barrier_all()`、`QueuePipe/BroadcastPipe` | 表达同步、channel 和 producer-consumer 依赖。 |
| 标量/结构 | `T.serial/T.ceildiv/T.min/T.max` | loop、grid、tail 边界等结构表达。 |

重要原则：是否会计时由 TS-MIR op、TileOpCode 和后端 costmodel 决定，不由 namespace 名字猜测。`T.compute.gemm`、`T.compute.reduce_sum`、`T.compute.add` 都是计算 TileOp；`T.copy` 是搬运 TileOp；`T.alloc.*` 和 task/channel 主要是建模结构。

旧写法 `T.tile.*`、`T.gemm_v0`、`T.reduce_*`、`T.broadcast`、`T.alloc_*`、`T.barrier_all`、`T.Task` 不再作为 DSL 公开 API，也不在 v2 lowerer 中兼容。

## CostModel 状态

| 状态 | 含义 |
|---|---|
| 真实 | 后端存在参数化 costmodel，使用带宽、CCE vector cycle、cube cycle 或 roofline 逻辑。 |
| 近似 | 以已有 TileOp 近似表达，能计时，但语义不是完全独立建模。 |
| 占位 | handler 存在，但返回零 latency/cycles；只能用于迁移连续性，不能用于精度结论。 |
| 元数据 / 不计时 | 结构、alloc、view 或 sync dependency 当前不产生运行时成本。 |
| 不支持 | DSL 入口存在或计划存在，但 lowering / schema / costmodel 尚未完整接入。 |

## Suite / Fallback 选择规则

TileOp costmodel 通过两层 suite 查找，由 `TileOpModelSelection`（`core/backend/tile_op_costmodel/entity.py`）和 `TileOpRegistry.resolve_with_selection`（`core/backend/tile_op_costmodel/tile_op_registry.py`）实现：

1. **按 requested suite 查找**：先用 `selection.suite` 指定的 model type（如 `plain` / `ascend_c_api` / `roofline`）在 registry 里按 op / arch / version 查找。
2. **requested suite 不存在时按 fallback suite 查找**：若上一步未命中注册项，改用 `selection.fallback_suite` 再查一次（version 取该 suite 的最高版本）。
3. **fallback suite 有默认值**：`TileOpModelSelection` 默认 `suite=plain`、`fallback_suite=default`；`default` 在 dispatcher 里等价于 bundled `plain` costmodel。
4. **两层都找不到则报错**：requested 与 fallback 都未命中注册时抛 `KeyError`，错误信息同时包含两个 suite 名与各自失败原因。

约束：

- **fallback 只由“注册缺失”触发**：handler 自身抛出的异常会原样上抛，不会回退到 fallback suite。
- **不引入 strict 开关**：本轮不提供“禁止 fallback”的硬开关；需要精确匹配时直接用 `dispatch_tileop`（单 suite，未命中即报错，不回退）。
- **不在本轮引入微架构参数配置标准化**：suite/fallback 只决定选哪个 costmodel，不涉及微架构参数。

调用入口：

- `predict_tileop` / `dispatch_tileop`：单 suite，未命中直接报错，不回退。
- `predict_tileop_with_selection` / `dispatch_tileop_with_selection`：走 suite → fallback 两层。

返回的 `TileOpDispatchMetadata` 中 `fallback=True` 表示用到了 fallback suite，`reason` 记录 requested suite 的失败原因。

## 当前 DSL 覆盖面

| DSL 写法 | 语义域 | timed TileOp 类别 | TS-MIR op | TileOpCode | 主要资源 / pipe | CostModel 状态 | 后端说明 |
|---|---|---|---|---|---|---|---|
| `T.compute.add(lhs, rhs)` | compute | Vector compute | `ts.add` | `ADD` | `VEC` | 真实 | plain CCE vector cycle model，映射 `VecOpType.VADD`。 |
| `T.compute.sub(lhs, rhs)` | compute | Vector compute | `ts.sub` | `SUB` | `VEC` | 真实 | 映射 `VecOpType.VSUB`。 |
| `T.compute.mul(lhs, rhs)` | compute | Vector compute | `ts.mul` | `MUL` | `VEC` | 真实 | 映射 `VecOpType.VMUL`。 |
| `T.compute.div(lhs, rhs)` | compute | Vector compute | `ts.div` | `DIV` | `VEC` | 真实 | 映射 `VecOpType.VDIV`。 |
| `T.compute.max(lhs, rhs)` | compute | Vector compute | `ts.max` | `MAX` | `VEC` | 真实 | 映射 `VecOpType.VMAX`。 |
| `T.compute.min(lhs, rhs)` | compute | Vector compute | `ts.min` | `MIN` | `VEC` | 真实 | 映射 `VecOpType.VMIN`。 |
| `T.compute.equal(lhs, rhs)` | compute | Vector compare | `ts.equal` | `EQUAL` | `VEC` | 真实 | 映射 `VecOpType.CMPV_EQ`。 |
| `T.compute.greater_equal(lhs, rhs)` | compute | Vector compare | `ts.greater_equal` | `GREATER_EQUAL` | `VEC` | 真实 | 映射 `VecOpType.VCMPV_GE`。 |
| `T.compute.select(mask, value)` | compute | Vector select | `ts.select` | `SELECT` | `VEC` | 真实 | 映射 `VecOpType.VSEL`；当前按二元 op 携带 mask/value operand。 |
| `T.compute.muls(src, scalar)` | compute | Vector scalar compute | `ts.muls` | `MULS` | `VEC` | 真实 | 第二个输入可为 scalar-like 值。 |
| `T.compute.abs(src)` | compute | Vector unary compute | `ts.abs` | `ABS` | `VEC` | 真实 | 映射 `VecOpType.VABS`。 |
| `T.compute.exp(src)` | compute | Vector unary compute | `ts.exp` | `EXP` | `VEC` | 真实 | 映射 `VecOpType.VEXP`。 |
| `T.compute.log(src)` | compute | Vector unary compute | `ts.log` | `LOG` | `VEC` | 真实 | 映射 `VecOpType.LOG`。 |
| `T.compute.sqrt(src)` | compute | Vector unary compute | `ts.sqrt` | `SQRT` | `VEC` | 真实 | 映射 `VecOpType.VSQRT`。 |
| `T.compute.cast(src, dtype=...)` | compute | Vector conversion | `ts.cast` | `CAST` | `VEC` | 真实但有 caveat | 支持的 dtype pair 走真实 conversion cycle；同 size cast 可能返回 0。 |
| `T.compute.reduce_sum(src, axis=...)` | compute | Vector reduction | `ts.reduce_sum` | `REDUCE_SUM` | `VEC` | 真实 | plain reduction model，使用 VADD + VCGADD 风格 cycle。 |
| `T.compute.reduce_max(src, axis=...)` | compute | Vector reduction | `ts.reduce_max` | `REDUCE_MAX` | `VEC` | 真实 | 使用 VMAX + VCGMAX 风格 cycle。 |
| `T.compute.reduce_min(src, axis=...)` | compute | Vector reduction | `ts.reduce_min` | `REDUCE_MIN` | `VEC` | 真实 | 使用 VMIN + VCGMAX 风格 reduction path。 |
| `T.compute.broadcast(src, axis=...)` | compute | Vector rearrange / expand | `ts.broadcast` | `BROADCAST` | `VEC` | 真实 | 映射 `VecOpType.VBRCB`。 |
| `T.compute.gemm(a, b, acc)` 且输入为 L0A/L0B | compute | Cube compute | `ts.mmad` | `MMAD` | `CUBE` | 真实 | 显式 MMAD 建模路径。 |
| `T.compute.gemm(a, b, acc)` 且输入不是 L0A/L0B | compute | Cube compute + 隐式搬运 | `ts.gemm` | `GEMM` | `CUBE` + 可能的 MTE component | 真实 | 使用现有 GEMM costmodel，unit latency 可能包含 copy component。 |
| `T.compute.topk(src, src)` | compute | Vector selection / sort-like compute | `ts.topk` | `TOPK` | `VEC` | 近似 | 当前使用 bitonic-sort 风格迁移模型，尚未完成指令数量、数据量和组件时间精度校验，见 [KNOWN_ISSUES.md](../development/known_issues.md)。 |
| `T.compute.fill(dst, value)` | compute | Vector init / fill | `ts.muls` | `MULS` | `VEC` | 近似 | 当前 lowering 为 `muls(dst, value)`，还不是独立 fill/dup costmodel。 |
| `T.compute.scalar_aiv()` | compute marker | Scalar placeholder | `ts.scalar_aiv` | `SCALAR_AIV` | 理论 evaluator 中无资源占用 | 占位 / 仅拟合 | 仅用于 `FloorDiv`/`PadV3` 等旧 scalar 占位算子；理论 evaluator 跳过 TileOp dispatch，由 `SCALAR_TIME` post-fit 提供 latency。 |
| `T.compute.axpy(...)` | compute | Vector fused compute | N/A | N/A | N/A | 不支持 | DSL namespace 有 stub，但 v2 lowering/schema 未实现。 |
| `T.copy(src, dst)` | copy | Memory movement 或 UB copy | `ts.copy` | `COPY` | MTE / VEC / FIXPIPE | 真实 | 根据 src/dst mem path 选择资源和带宽/VCOPY/FIXPIPE costmodel。 |
| `T.alloc.ub(shape, dtype)` | alloc | 元数据 | `ts.alloc` | `ALLOC` | none | 元数据 / 不计时 | 声明 UB storage。 |
| `T.alloc.gm(shape, dtype)` | alloc | 元数据 | `ts.alloc` | `ALLOC` | none | 元数据 / 不计时 | 声明建模用 GM workspace。 |
| `T.alloc.l1(shape, dtype)` | alloc | 元数据 | `ts.alloc` | `ALLOC` | none | 元数据 / 不计时 | 声明 L1 storage。 |
| `T.alloc.l0a(shape, dtype)` | alloc | 元数据 | `ts.alloc` | `ALLOC` | none | 元数据 / 不计时 | 声明 L0A storage。 |
| `T.alloc.l0b(shape, dtype)` | alloc | 元数据 | `ts.alloc` | `ALLOC` | none | 元数据 / 不计时 | 声明 L0B storage。 |
| `T.alloc.l0c(shape, dtype)` | alloc | 元数据 | `ts.alloc` | `ALLOC` | none | 元数据 / 不计时 | 声明 L0C storage。 |
| `T.QueuePipe(...).push/pop` | sync/channel | 依赖建模 | `ts.channel_push` / `ts.channel_pop` | `SET_FLAG` / `WAIT_FLAG` | 当前 none | 元数据 / 不计时 | 只表达 producer-consumer readiness；workspace 数据搬运必须用显式 `T.copy`。 |
| `T.BroadcastPipe(...).push/pop` | sync/channel | 依赖建模 | `ts.channel_push` / `ts.channel_pop` | `SET_FLAG` / `WAIT_FLAG` | 当前 none | 元数据 / 不计时 | 支持一个 producer 对多个 consumer，例如 AIC push 一次、两个 AIV lane pop。 |
| `T.sync.barrier_all()` | sync | 同步 | `ts.barrier_all` | `BARRIER` | 当前 none | 元数据 / 不计时 | 当前只表达依赖 / 同步，不建模显式 barrier latency。 |
| Tensor slicing / region view | Python expression | 元数据 view | region attrs / 需要时 `ts.view` | `VIEW` | none | 元数据 / 不计时 | region effects 用于 RAW/WAR/WAW 依赖分析和 data-transfer size 计算。 |
| `T.task(...)` | schedule | 调度结构 | `TaskOp` | N/A | Event 阶段映射到 AIC/AIV/MIX resource | 不是 TileOp | 定义 task grid、core type 和 index space。 |
| `T.serial(n)` | structure | 静态 loop 结构 | `ForOp` | N/A | N/A | 不是 TileOp | subtask body eval 阶段展开 / 求值。 |
| `T.ceildiv/T.min/T.max` | scalar helper | index expression | expression | N/A | N/A | 不是 TileOp | 用于 grid、tile、tail 和边界表达式。 |

## Adaptor 专用 MIR 覆盖面

下面这些 TS-MIR schema 主要给 TTIR、HIVM、PyTorch tracing 等外部 adaptor 使用。除非上面的公开 DSL 表里已经有明确 `T.compute.*` 入口，否则不建议把它们当作对外推荐的 DSL 写法。

| 源端 / adaptor 写法 | TS-MIR op | TileOpCode | 主要资源 / pipe | CostModel 状态 | 说明 |
|---|---|---|---|---|---|
| PyTorch / TTIR / HIVM 的 elementwise scalar 变体 | `ts.adds`, `ts.subs`, `ts.divs`, `ts.maxs`, `ts.mins` | `ADDS`, `SUBS`, `DIVS`, `MAXS`, `MINS` | `VEC` | 真实 | 用于保留源 IR 语义；公开 DSL 默认优先用 `T.compute.add/sub/div/max/min`，确实需要 scalar form 时再扩展前端。 |
| PyTorch / TTIR / HIVM 的 not-equal compare | `ts.not_equal` | `NOT_EQUAL` | `VEC` | 真实 | compare 类 adaptor schema。 |
| PyTorch / TTIR layout op | `ts.transpose` | `TRANSPOSE` | `VEC` | 真实 | 当源图把 transpose 当作有时间成本的算子时，按 unary vector rearrange op lower。 |
| PyTorch rsqrt | `ts.rsqrt` | `RSQRT` | `VEC` | 真实 | 由 plain unary costmodel path 支撑。 |
| PyTorch cumulative sum | `ts.cumsum` | `CUMSUM` | `VEC` | 真实 | plain model 当前按 vector add 加 UB/register movement 建模。 |
| PyTorch round | `ts.round` | `ROUND` | `VEC` | 真实 | plain vector model。 |
| PyTorch cat/assemble | `ts.assemble` | `ASSEMBLE` | none | 占位 / 近似元数据 | 当前 plain handler 返回零 latency；用于 graph 连续性，不能直接用于精度结论。 |
| PyTorch store marker | `ts.store` | `STORE` | theoretical copy-out marker | 理论 marker | 理论 roofline evaluator 用它触发输出搬运统计。 |
| PyTorch load marker | `ts.load` | `LOAD` | theoretical copy-in marker | 理论 marker | 为 adaptor 完整性保留。 |
| HIVM scalar AIC marker | `ts.scalar_aic` | `SCALAR_AIC` | 理论 evaluator 中无资源占用 | 占位 / 仅拟合 | 与 `ts.scalar_aiv` 对应，用于 AIC 侧 scalar placeholder。 |

## 推荐对外 DSL 约定

新算子统一按语义域写：

```python
with T.task("softmax", grid=(blocks, 2), core_type="AIV") as (bid, lane):
    x_ub = T.alloc.ub((tile_m, tile_n), dtype)
    T.copy(x[...], x_ub, aiv_lane=lane)
    m = T.compute.reduce_max(x_ub, axis=-1, shape=(tile_m, 1), aiv_lane=lane)
    y = T.compute.exp(T.compute.sub(x_ub, m, aiv_lane=lane), aiv_lane=lane)
    T.copy(y, out[...], aiv_lane=lane)
```

不要再新增或使用以下旧 DSL 写法：

- `T.tile.*`
- `T.gemm_v0`
- `T.reduce_sum/reduce_max/reduce_min`
- `T.broadcast`
- `T.alloc_ub/alloc_L1/alloc_L0A/...`
- `T.barrier_all`
- `T.Task`

## 当前已知缺口

- `T.compute.topk` 当前已有近似 costmodel，但尚未完成精度校验。
- `T.compute.fill` 当前建模为 `MULS`；如果精度需要，后续应补真实 fill / dup costmodel。
- `T.compute.scalar_aiv` 只是迁移期 scalar placeholder marker，不建议作为精度建模用的公开 primitive。
- `T.compute.axpy` 目前只是 namespace stub，DSL 不能 lowering。
- `T.sync.barrier_all`、channel push/pop、alloc、view 当前都是零时延建模结构。如果硬件同步成本重要，需要显式补 sync costmodel。

## 高层算子注册说明

- `OpType.FfnSwiglu` 是理论极限 SwiGLU FFN 模型的高层算子 enum。它从 `OpType.AddMM` 中拆出，避免 AddMM 和 FFN 在 backend registry 中相互覆盖。
