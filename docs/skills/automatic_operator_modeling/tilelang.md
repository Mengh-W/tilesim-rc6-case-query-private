# Tilelang 自动化建模 Skill 分支

本文档用于 tilelang / tilelang-ascend 来源算子的 TileSim 建模。

## 参考路径

- tilelang-ascend 源码：用户提供的 `$TILELANG_ASCEND_ROOT`
- TileSim 工程可达算子：`ops/eng/`
- TileSim trace / summary 工具：`core/common/trace_export.py`、`core/common/eval_summary.py`

## 基本判断

tilelang 风格源码通常更接近 TileSim 当前 DSL 的用户体验，但仍不能假设源码级 API 与硬件指令一一对应。尤其是：

- `gemm` 可能 lowering 成 MTE1 + MMAD + FIXPIPE 的组合。
- 高阶 copy / layout transform 可能对应多个 MTE 指令。
- task / kernel 写法不一定显式暴露 CV group、AIC/AIV lane、barrier 或 pipeline 细节。

自动建模时应同时看：

1. tilelang 源码。
2. 若可获得，tilelang generated code / trace。
3. CAModel / profile 结果。
4. TileSim 已有相似算子。

## DSL 对齐原则

TileSim DSL 不追求完整复刻 tilelang 语法。建议按 TileSim 当前公开语义表达：

| tilelang 侧概念 | TileSim 建议表达 |
| --- | --- |
| kernel/task grid | `T.task(..., grid=..., core_type=...)` |
| task 内串行循环 | `for i in T.serial(n)` |
| L1/L0/UB storage | `T.alloc.l1/l0a/l0b/l0c/ub` |
| 搬运 / fixpipe | `T.copy` |
| cube compute | `T.compute.gemm` 或 L0A/L0B/L0C 下的 `ts.mmad` lowering |
| vector compute | `T.compute.add/sub/mul/div/exp/reduce_*` |
| AIC/AIV 生产消费 | `T.QueuePipe` / `T.BroadcastPipe` 的 `push/pop` |

## Task / Kernel / Scope

TileSim 当前不建议额外引入独立 `Scope` 层。原 tilelang 中的 scope 或 kernel 信息，应优先落到：

- `T.task(..., core_type="AIC")`
- `T.task(..., core_type="AIV")`
- `T.task(..., core_type="MIX")`
- task name / attrs / channel token

如果 tilelang kernel 内包含多个可调度阶段，例如 FA 的 QK、Softmax、PV、update，应显式拆成多个 `T.task` 或一个更接近真实 kernel 的 `MIX` task。选择依据是要对齐的 trace 粒度：

- 对齐单 kernel / single-task trace：优先一个 `MIX` task 内表达 AIC + AIV lane。
- 做 task 顺序寻优：显式拆 task，并用 channel 维护生产消费依赖。

## CV 同步

跨 AIC/AIV 的中间结果不要只用裸 `T.copy` 到 workspace 再读回来。应使用：

- `T.QueuePipe`：一个 token 被一个 consumer 消费。
- `T.BroadcastPipe`：一个 producer push，一组 AIV lane pop。
- 数据 pipe 的 `pipe[...]` 选取 workspace 访问区域，`push/pop` 同步生产和消费。

典型模式：

```python
pipe = T.BroadcastPipe("scores", shape=(BM, BN), dtype="float32", capacity=2, fanout=2, bind="same_cv_group")

with T.task("qk", grid=(blocks,), core_type="AIC") as bid:
    scores_l0c = T.alloc.l0c((BM, BN), "float32")
    ...
    T.copy(scores_l0c[0:BM, 0:BN], pipe[0:BM, 0:BN])
    pipe.push(token=bid)

with T.task("sfmx", grid=(blocks, 2), core_type="AIV") as (bid, lane):
    pipe.pop(token=bid, consumer=lane)
    rows = T.ceildiv(BM, 2)
    start = lane * rows
    end = T.min(start + rows, BM)
    scores_ub = T.alloc.ub((rows, BN), "float32")
    T.copy(pipe[start:end, 0:BN], scores_ub[0:end - start, 0:BN])
    ...
```

## 精度对齐优先级

与 tilelang/CAModel/profile 对比时，按以下顺序排查：

1. task/subtask 数量是否一致。
2. MMAD / FIXPIPE / VEC / MTE 指令数量是否一致。
3. 每条指令操作的数据量是否一致。
4. 去除或解释 overlap 后，component busy time 是否一致。
5. E2E latency 差异是否能由 pipeline overlap、resource serialization、sync 或 costmodel 曲线解释。

不要在指令数量不一致时先调 costmodel 参数。

## 常见陷阱

- tilelang 高阶 `gemm` 不一定等于 TileSim 里的单个 `ts.mmad`。
- 为了图省事把 AIC/AIV 通信写成普通 `T.copy` 会丢失同步依赖。
- `T.serial` 是 task 内串行循环，不会生成新的 subtask。
- task grid 决定分核/调度粒度；不要把 task 内循环错误提升成 task grid，也不要把需要寻优的 task 顺序隐藏在一个不可拆的大函数里。
- 对 FA 这类算子，single-task accuracy 版本和多 task scheduling 版本都可能有价值，但要明确比较对象。
