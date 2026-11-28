# TileSim DSL 编程说明

本文面向写算子模型的人，而不是面向 TileSim 内部实现者。目标是说明如何用当前 TileSim DSL 写一个能进入 TS-MIR、EventEval 或 RooflineEval 的算子模型。

TileSim DSL 是面向性能建模的 Python DSL。它鼓励显式描述 local buffer、数据搬运、计算 TileOp、同步关系和可调度 task。写 DSL 时要把它当成硬件执行过程的模型，而不是普通数学表达式或代码生成模板。

## 先记住这张图

```mermaid
flowchart LR
    A["Python DSL"] --> B["TS-MIR"]
    B --> C["SubTaskGraph"]
    C --> D["ExecutionPlan"]
    D --> E["EventEvaluator / RooflineEval"]
    E --> F["OperatorResult"]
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
| 可调度单元 | `T.task(name, grid=..., core_type=...)` | Eval 和 Optim 看到的基本 task。 |
| 本地存储 | `T.alloc.ub/l1/l0a/l0b/l0c(...)` | 显式声明片上 buffer。 |
| 数据搬运 | `T.copy(src, dst, ...)` | 进入搬运类 TileOp costmodel。 |
| 计算 | `T.compute.*(...)` | 进入计算类 TileOp costmodel。 |
| task 内静态循环 | `for k in T.serial(n)` | 在 subtask 求值时展开。 |
| CV 通信 | `T.QueuePipe` / `T.BroadcastPipe` | 表达 producer-consumer 依赖和 fanout。 |

`T.task` 是 TileSim DSL 的核心。每个 task 表达一个后端可以展开、排布、调度和评估的工作单元：

```python
with T.task("qk", grid=(blocks,), core_type="AIC") as bid:
    ...

with T.task("softmax", grid=(blocks, 2), core_type="AIV") as (bid, lane):
    ...
```

这样做的好处是调度、排布、流水和生产消费关系可以在 task/subtask 层面被后端明确看见。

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
- 单下标遵循 Python 语义：`x[i]` 只表示 1 个元素，不会按 `grid` 自动推导块大小；搬运整块请写显式切片，例如 `x[i * block:(i + 1) * block]`。
- 计算类 TileOp 统一写成 `T.compute.xxx`，顶层 `T.xxx` 只保留给结构化 DSL 入口。

## Cube / Matmul 模型

下面是一个 L0 级 matmul 模型。TileSim 用 `T.compute.gemm` 统一表达 cube 计算，由输入和输出 buffer 的 memory location 决定 lower 到高阶 GEMM 还是底层 MMAD。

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
            T.compute.gemm(
                A_l0a[0:row_size, 0:k_size],
                B_l0b[0:k_size, 0:col_size],
                C_l0c[0:row_size, 0:col_size],
                init=(ki == 0),
            )

        T.copy(C_l0c[0:row_size, 0:col_size], C[row_start:row_end, col_start:col_end])
```

`T.compute.gemm` 有两个常见 lowering：

- 输入是 L0A/L0B，acc 是 L0C：lowering 为 `ts.mmad`，适合对齐硬件 MMAD 指令粒度。
- 输入不是 L0A/L0B：lowering 为更高阶的 `ts.gemm`，可能包含隐式搬运成分。

做精度对齐时，如果 CAModel trace 里看的是 MMAD、MTE1、FIXPIPE 等底层事件，优先显式写 L1 到 L0A/L0B、`T.compute.gemm`、L0C 写回。

## CV 融合和 pipe

NPU 上一个 CV group 可以理解为 `1 AIC + 2 AIV`。如果 AIC 生产一个中间结果，AIV0 和 AIV1 都要消费，不能只靠 workspace 地址别名来猜依赖，应该使用 pipe：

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

## MIX task 什么时候用

多数工程可达模型推荐拆成多个 `AIC` / `AIV` task，因为这样更利于调度寻优和 trace 对齐。

如果一个真实执行过程更像“同一个逻辑分块内 AIC 和 AIV 紧密协同”，也可以使用：

```python
with T.task("fa_single_s1", grid=(q_tiles,), core_type="MIX") as qb:
    ...
```

MIX task 适合表达一个 subtask 内部的 AIC/AIV 本地协同。跨 task 的 CV 通信仍然用 `bind="same_cv_group"`；同一个 task 内不得对同一 channel 同时执行 push 和 pop。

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

工程可达模型推荐把 DSL kernel 和算子入口类分开：

```text
ops/eng/
  dsl_kernels/
    basic_vec_ops.py
    matmul_ops.py
    flash_attention_ops.py
  vec_op/
  cube_op/
  cv_fused_op/
```

规则：

- `dsl_kernels/**` 放 `@T.prim_func`、`T.define_symbol`、`T.task`、`T.copy`、`T.compute.*`、pipe。
- `vec_op/**`、`cube_op/**`、`cv_fused_op/**` 放算子入口类、注册、输入检查、动态 shape 绑定、tiling、core mapping。
- 算子入口类通过 `operator_dsl = kernel_func` 引用 DSL，不要在入口类文件里直接写 DSL kernel。

算子入口类示例：

```python
from core.common.register import Register
from core.common.type import OpType
from core.ops import EngineeringOperator
from ops.eng.add.a2a3.dsl import add_l0


@Register.Operator(OpType.Add)
class Add(EngineeringOperator):
    operator_dsl = add_l0

    def _input_check(self):
        ...

    def _dynamic_shape_assign(self):
        shape = self._input_shape("x1")
        return {
            "ROW": shape[0],
            "COL": shape[1],
            "TM": self.tiling.get("tm", 128),
            "dtype_x": self._input_dtype("x1"),
            "dtype_y": self._output_dtype("y"),
        }
```

## 常用 API

| API | 用法 |
|---|---|
| `T.define_symbol(n)` | 声明 DSL 里使用的符号参数。 |
| `@T.prim_func` | 标记一个函数为 TileSim DSL kernel。 |
| `T.Tensor(shape, dtype)` | 标记函数参数的 shape 和 dtype。 |
| `T.task(name, grid=..., core_type="AIC/AIV/MIX")` | 声明可调度 task。 |
| `T.serial(n)` | task 内串行循环。 |
| `T.alloc.gm/ub/l1/l0a/l0b/l0c(shape, dtype)` | 声明 storage。 |
| `T.copy(src, dst, **attrs)` | 数据搬运。 |
| `T.compute.add/sub/mul/div/max/min(...)` | 二元 vector compute。 |
| `T.compute.abs/exp/log/sqrt/relu/cast/muls(...)` | 一元或 scalar vector compute。 |
| `T.compute.reduce_sum/reduce_max/reduce_min(...)` | reduction compute。 |
| `T.compute.broadcast/view(...)` | broadcast 或 view。 |
| `T.compute.gemm(...)` | cube compute，L0A/L0B/L0C 下可对齐 MMAD。 |
| `T.compute.topk/fill/cumsum(...)` | 已接入或近似接入的特殊 vector op，使用前看覆盖表。 |
| `T.scatter(src, dst, ...)` | scatter 搬运/写入类建模入口，使用前看覆盖表。 |
| `T.QueuePipe(...)` | 一对一或多 producer token channel。 |
| `T.BroadcastPipe(...)` | 一对多 token channel。 |
| `T.sync.barrier_all()` | 显式 barrier 依赖，目前主要是零时延同步结构。 |
| `T.ceildiv/T.min/T.max` | shape、grid、tail 计算。 |

完整 costmodel 覆盖情况见：

- `docs/reference/tileop_dsl_costmodel_matrix_cn.md`
- `docs/reference/tileop_costmodel_coverage.md`
- `docs/development/known_issues.md`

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
| 在算子入口类文件里写 `@T.prim_func` | 放到 `ops/eng/<op>/<arch>/dsl.py**` |

## 最小验证命令

结构检查：

```bash
PYTHONPATH=. pytest tests/ut/ops/eng/test_ops_structure.py -q
```

TileOp 覆盖表检查：

```bash
PYTHONPATH=. python scripts/maintenance/generate_tileop_coverage.py --check
```

如果做精度对齐，建议导出 chrome tracing JSON，并按以下顺序看：

1. 每类指令数量。
2. 每类指令数据量。
3. 每个 pipeline 的非 overlap busy time。
4. 端到端 latency。
