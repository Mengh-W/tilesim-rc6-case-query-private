# TileSim DSL 编程说明

task、grid、token 和通道参数统一定义在 [DSL API 参考](../reference/dsl_api_reference.md)。下文通过算子示例说明如何选用这些构造。

本文面向写算子模型的人，而不是面向 TileSim 内部实现者。目标是说明如何用当前 TileSim DSL 写一个能进入 TS-MIR、EventEval 或 RooflineEval 的算子模型。

TileSim DSL 是面向性能建模的 Python DSL。它鼓励显式描述 local buffer、数据搬运、计算 TileOp、同步关系和可调度 task。写 DSL 时要把它当成硬件执行过程的模型，而不是普通数学表达式或代码生成模板。

## 先记住这张图

```mermaid
flowchart LR
    A["Python DSL"] --> B["TS-MIR"]
    B --> C["SubTaskGraph"]
    C --> D["ExecutionPlan"]
    D --> E["EventEvaluator"]
    E --> F["OperatorResult"]
    B --> G["LogicalGraph"]
    G --> H["RooflineEval"]
    H --> F
```

写 DSL 时需要关心三件事：

1. 数据在哪里：GM、UB、L1、L0A、L0B、L0C。
2. 硬件做了什么：`T.copy`、`T.compute.*`、`T.sync.*`。
3. 这些事情怎么调度：`T.task` 的 grid、core type、pipe 依赖和可选的 core mapping。

## 基本心智模型

| 概念 | TileSim 写法 | 含义 |
|---|---|---|
| 算子函数 | `@T.prim_func` | 一个可 lowering 的 DSL 函数。 |
| 输入输出张量 | `T.Tensor(shape, dtype)` | GM 上的算子参数。 |
| 工作模板 | `T.task(name, grid=..., core_type=...)` | 每个 grid 坐标展开为一个可调度的 SubTask。 |
| 本地存储 | `T.alloc.ub/l1/l0a/l0b/l0c(...)` | 显式声明片上 buffer。 |
| 数据搬运 | `T.copy(src, dst, ...)` | 进入搬运类 TileOp costmodel。 |
| 计算 | `T.compute.*(...)` | 进入计算类 TileOp costmodel。 |
| task 内静态循环 | `for k in T.serial(n)` | 在 subtask 求值时展开。 |
| CV 通信 | `T.QueuePipe` / `T.BroadcastPipe` | 表达 producer-consumer 依赖和 fanout。 |

下面的 QK 模板展开为 `blocks` 个实例，Softmax 模板展开为 `blocks × 2` 个实例。核和 lane 由 placement 绑定。[task 与 grid](../reference/dsl_api_reference.md#task-与-grid)

```python
with T.task("qk", grid=(blocks,), core_type="AIC") as bid:
    ...

with T.task("softmax", grid=(blocks, 2), core_type="AIV") as (bid, lane):
    ...
```

## 最小工程可达模型

下面是一个向量加法模型。它表达了最常见的 AIV 算子结构：GM 到 UB，UB 计算，再写回 GM。

```python
from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)


@T.prim_func
def add_l0(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)

    with T.task("add", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start

        x1_ub = T.alloc.ub((lane_rows, COL), dtype_x)
        x2_ub = T.alloc.ub((lane_rows, COL), dtype_x)

        T.copy(x1[row_start:row_end, 0:COL], x1_ub[0:row_count, 0:COL])
        T.copy(x2[row_start:row_end, 0:COL], x2_ub[0:row_count, 0:COL])
        out_ub = T.compute.add(x1_ub[0:row_count, 0:COL], x2_ub[0:row_count, 0:COL])
        T.copy(out_ub, y[row_start:row_end, 0:COL])
```

写法要点：

- `T.define_symbol(5)` 给动态 shape、dtype、tiling 参数留下符号入口。
- `T.task(..., core_type="AIV")` 说明这个 task 使用 vector lane。
- `grid=(...)` 决定会展开多少个 subtask。
- slice 的大小会影响搬运数据量和 compute shape。
- 对一维张量，`x[i]` 只选择一个元素。搬运整块请写显式切片，例如 `x[i * block:(i + 1) * block]`。
- 计算类 TileOp 统一写成 `T.compute.xxx`，顶层 `T.xxx` 只保留给结构化 DSL 入口。

## Cube / Matmul 模型

下面是一个 L0 级 matmul 模型。TileSim 用 `T.compute.gemm` 统一表达 cube 计算，lowering 根据两个输入 buffer 的存储位置选择高阶 GEMM 或底层 MMAD。

```python
from core.frontend.dsl import T


M, N, K, input_dtype, output_dtype, tm, tn, tk0 = T.define_symbol(8)


@T.prim_func
def matmul_l0(
    A: T.Tensor((M, K), input_dtype),
    B: T.Tensor((K, N), input_dtype),
    C: T.Tensor((M, N), output_dtype),
):
    m_tiles = T.ceildiv(M, tm)
    n_tiles = T.ceildiv(N, tn)
    k_tiles = T.ceildiv(K, tk0)

    with T.task("matmul_l0", grid=(m_tiles, n_tiles), core_type="AIC") as (mi, ni):
        row_start = mi * tm
        col_start = ni * tn
        row_end = T.min(row_start + tm, M)
        col_end = T.min(col_start + tn, N)
        row_size = row_end - row_start
        col_size = col_end - col_start

        A_l1 = T.alloc.l1((tm, tk0), input_dtype)
        B_l1 = T.alloc.l1((tk0, tn), input_dtype)
        A_l0a = T.alloc.l0a((tm, tk0), input_dtype)
        B_l0b = T.alloc.l0b((tk0, tn), input_dtype)
        C_l0c = T.alloc.l0c((tm, tn), output_dtype)

        for ki in T.serial(k_tiles):
            k_start = ki * tk0
            k_end = T.min(k_start + tk0, K)
            k_size = k_end - k_start

            T.copy(A[row_start:row_end, k_start:k_end], A_l1[0:row_size, 0:k_size])
            T.copy(B[k_start:k_end, col_start:col_end], B_l1[0:k_size, 0:col_size])
            T.copy(A_l1[0:row_size, 0:k_size], A_l0a[0:row_size, 0:k_size])
            T.copy(B_l1[0:k_size, 0:col_size], B_l0b[0:k_size, 0:col_size])
            if ki == 0:
                T.compute.gemm(A_l0a[0:row_size, 0:k_size], B_l0b[0:k_size, 0:col_size],
                               C_l0c[0:row_size, 0:col_size], init=True)
            else:
                T.compute.gemm(A_l0a[0:row_size, 0:k_size], B_l0b[0:k_size, 0:col_size],
                               C_l0c[0:row_size, 0:col_size], init=False)

        T.copy(C_l0c[0:row_size, 0:col_size], C[row_start:row_end, col_start:col_end])
```

`T.compute.gemm` 有两个常见 lowering：

- 两个输入分别位于 L0A、L0B 时生成 `ts.mmad`。示例用 L0C 作累加目标。
- 输入不是 L0A/L0B：lowering 为更高阶的 `ts.gemm`，可能包含隐式搬运成分。

做精度对齐时，如果 CAModel trace 里看的是 MMAD、MTE1、FIXPIPE 等底层事件，优先显式写 L1 到 L0A/L0B、`T.compute.gemm`、L0C 写回。

## CV 融合和 pipe

下面以每个 CV group 配置一个 AIC、两个 AIV lane 为例。AIC 生产一个中间块，两个 AIV 读者各读一段非空行。`consumer=lane` 是这个 token 的逻辑读者编号，实际核绑定取决于 placement。

```python
score_pipe = T.BroadcastPipe("score_workspace", shape=(BM, BN), dtype="float32",
                             capacity=2, fanout=2, bind="same_cv_group")

with T.task("qk", grid=(tiles,), core_type="AIC") as i:
    score_l0c = T.alloc.l0c((BM, BN), "float32")
    ...
    T.copy(score_l0c[0:BM, 0:BN], score_pipe[0:BM, 0:BN])
    score_pipe.push(token=i)

with T.task("softmax", grid=(tiles, 2), core_type="AIV") as (i, lane):
    score_pipe.pop(token=i, consumer=lane)
    rows = T.ceildiv(BM, 2)
    start = lane * rows
    end = T.min(start + rows, BM)
    score_ub = T.alloc.ub((rows, BN), "float32")
    T.copy(score_pipe[start:end, 0:BN], score_ub[0:end - start, 0:BN])
```

这里有两个动作：

- `push/pop` 表达同步、容量、fanout、同一 CV group 绑定。
- `pipe[...]` 表达真实 workspace 搬运地址和数据量。

`BroadcastPipe(fanout=2)` 表达 AIC push 一次，AIV0/AIV1 各 pop 一次。`QueuePipe` 适合一个 producer 对一个 consumer，或者多个 producer 共同满足一个 token 的场景。

不要用下面的写法表达 CV 通信：

```python
T.copy(score_l0c, workspace[...])  # AIC task
T.copy(workspace[...], score_ub)   # AIV task
```

这种写法最多能通过 GM region 猜到部分 RAW/WAR/WAW 关系，但表达不了 fanout、容量、背压和 CV 绑定。

同一 task 实例也可以在同一通道消费已有 token、发布另一个 token，前提是生产消费匹配且容量足够。如果要在同一物理槽上转换**同一个 token**，使用单生产者固定槽 Queue。转换实例先 `pop(token=t, stage=0)`，读写该槽后再 `push(token=t, slot=s, stage=1)`。通道规则适用于 AIC、AIV 和 MIX。[通用语法](../reference/dsl_api_reference.md#跨-task-通道) · [FlashAttention 的同槽示例](cv_pipe_modeling_guide.md#flashattention-的同槽分阶段发布)

## MIX task 什么时候用

多数工程可达模型推荐拆成多个 `AIC` / `AIV` task，因为这样更利于调度寻优和 trace 对齐。

如果一个真实执行过程更像“同一个逻辑分块内 AIC 和 AIV 紧密协同”，也可以使用：

```python
with T.task("fa_single_s1", grid=(q_tiles,), core_type="MIX") as qb:
    ...
```

## 理论极限模型

理论极限模型更关注总计算量、总搬运量和 roofline 上界，通常不需要详细 task 排布。它仍然可以使用同一套 `@T.prim_func`、`T.Tensor` 和 `T.compute.*`：

```python
@T.prim_func
def add_theoretical(
    x1: T.Tensor((M, N), dtype),
    x2: T.Tensor((M, N), dtype),
    y: T.Tensor((M, N), dtype),
):
    out = T.compute.add(x1, x2, shape=(M, N), dtype=dtype)
    T.copy(out, y)
```

如果模型不关心调度，可以不写 `T.task`。如果需要表达某种分块或局部复用，也可以写 task，但不要为了理论极限硬造复杂的 CV 同步。

## 算子文件应该放在哪里

工程算子通常在 `ops/eng/<op>/<arch>/` 中按职责拆成两个文件。以 A2/A3 Add 为例：

- `dsl.py` 中的 `add_l0` 声明符号、分块、搬运和计算。[Add DSL](../../ops/eng/add/a2a3/dsl.py)
- `operator.py` 中的 `EngAdd` 用 `operator_dsl = add_l0` 绑定入口，校验输入并通过 `_dynamic_shape_assign()` 提供形状、dtype 和 tiling 值。[Add 工程算子](../../ops/eng/add/a2a3/operator.py)

## 常用 API

task、内存分配、搬运、计算与通道的参数和默认值见 [DSL API 参考](../reference/dsl_api_reference.md)。

[TileOp 分派与注册](../costmodel/tileop_costmodel_registry.md)说明如何从 TileOp 找到目标架构的 handler。

## 编程原则

1. 写硬件事件，不写数学公式。
   DSL 不是 NumPy 计算图。`T.compute.exp`、`T.compute.reduce_sum`、`T.copy` 都会影响 trace 和 costmodel。

2. 计算类 TileOp 统一写 `T.compute.*`。
   顶层 `T.xxx` 保留给结构化 DSL，例如 `T.task`、`T.Tensor`、`T.copy`、`T.serial`、pipe。

3. 跨 CV task 的依赖必须用 pipe。
   裸 workspace copy 不足以表达 AIC push 一次、AIV 多 lane pop 多次。

4. 优先对齐指令数量，再看时间。
   精度校验顺序建议是：指令数量、数据量、组件 busy time、E2E latency。

5. 新 op 先确认 costmodel。
   前端能写不代表后端能准确计时。没有 costmodel 的 op 不应静默给常数时间。

## 常见错误

| 不推荐写法 | 推荐写法 |
|---|---|
| `T.tile.add(a, b)` | `T.compute.add(a, b)` |
| `T.add(a, b)` | `T.compute.add(a, b)` |
| `T.gemm_v0(a, b, c)` | `T.compute.gemm(a, b, c)` |
| `T.alloc_ub(shape, dtype)` | `T.alloc.ub(shape, dtype)` |
| `T.barrier_all()` | `T.sync.barrier_all()` |
| `T.copy(workspace, ub)` 表达 CV 同步 | `pipe.pop(...)` 后再 `T.copy(pipe[0:m, 0:n], ub)` |
| 在算子入口类文件里写 `@T.prim_func` | 放到 `ops/eng/<op>/<arch>/dsl.py` |

## 最小验证命令

结构检查：

```bash
PYTHONPATH=. pytest tests/ut/ops/engineering_model/test_ops_structure.py -q
```

如果做精度对齐，建议导出 chrome tracing JSON，并按以下顺序看：

1. 每类指令数量。
2. 每类指令数据量。
3. 每个 pipeline 的非 overlap busy time。
4. 端到端 latency。
