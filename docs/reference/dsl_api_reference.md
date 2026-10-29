# DSL API 参考

TileSim 前端 DSL 入口对象 `T`（`from core.frontend.dsl import T`）。本文列出全部 API 的签名与用途；完整写法与示例见 [../guides/dsl_programming_guide_cn.md](../guides/dsl_programming_guide_cn.md)，DSL ↔ TileOp ↔ costmodel 对照见 [tileop_dsl_costmodel_matrix_cn.md](tileop_dsl_costmodel_matrix_cn.md)。

> 实现位于 `core/frontend/dsl/language.py`（声明）+ `ast_to_mir.py` / `builders.py`（lowering）。下列签名是**约定用法**（DSL 方法以 `*args/**kwargs` 透传到 builder）。

## 顶层：`T.*`

| API | 签名 | 说明 |
|---|---|---|
| `T.prim_func` | `@T.prim_func def f(args...)` | 装饰器，把 Python 函数标记为 TileSim 算子 DSL 入口 |
| `T.Tensor` | `T.Tensor(shape, dtype)` | 形参张量声明，如 `Q: T.Tensor((B,H,S,D), "float16")` |
| `T.define_symbol` | `syms = T.define_symbol(n)` | 声明 n 个待定符号（由调用方 `input_dict` 赋值），解包为多个变量 |
| `T.task` | `with T.task(name, grid=(...), core_type="AIC"\|"AIV") as (i, j, ...):` | 定义一个 task（按 grid 展开 subtask），`core_type` 决定落在 AIC 还是 AIV |
| `T.copy` | `T.copy(src_region, dst_region)` | 搬运（GM↔L1↔UB 等），切片用 `A[b, i0:i1, 0:D]` |
| `T.scatter` | `T.scatter(...)` | 分散搬运 |
| `T.serial` | `with T.serial(end):` | 静态串行循环（编译期展开成多个 event） |
| `T.ceildiv` | `T.ceildiv(a, b)` | 整数向上取整除法 `(a+b-1)//b` |
| `T.min` / `T.max` | `T.min(a, b)` / `T.max(a, b)` | 静态整数 min/max |

`T.task` 的 `grid` 每个维度对应一个循环索引，元组解包拿到索引值；`core_type="AIC"` 走 cube/mte 资源，`"AIV"` 走 vector 资源。

## 内存分配：`T.alloc.*`

| API | 说明 |
|---|---|
| `T.alloc.gm(shape, dtype)` | Global Memory（片外） |
| `T.alloc.ub(shape, dtype)` | UB（AIV 统一缓冲） |
| `T.alloc.l1(shape, dtype)` | L1（AIC） |
| `T.alloc.l0a(shape, dtype)` | L0A（AIC cube 输入 A） |
| `T.alloc.l0b(shape, dtype)` | L0B（AIC cube 输入 B） |
| `T.alloc.l0c(shape, dtype)` | L0C（AIC cube 累加器） |

返回 buffer 对象，后续 `T.copy` / `T.compute.*` 用切片 region 引用，如 `Q_L1 = T.alloc.l1((M, D), "float16"); T.copy(Q[...], Q_L1[0:m, 0:D])`。

## 计算：`T.compute.*`

逐元素 / 归约 / cube 计算，结果写入一个（通常预分配的）输出 region。

**逐元素**

| API | 说明 |
|---|---|
| `T.compute.add` / `sub` / `mul` / `div` | 加/减/乘/除 |
| `T.compute.max` / `min` | 逐元素 max/min |
| `T.compute.muls` | 标量乘（x × scalar） |
| `T.compute.axpy` | `y = a*x + y` |
| `T.compute.fill` | 填充常量 |
| `T.compute.cast` | dtype 转换 |
| `T.compute.abs` / `exp` / `log` / `sqrt` / `relu` | 一元数学 |
| `T.compute.equal` / `greater_equal` | 比较（产 mask） |
| `T.compute.select` | 按 mask 选择 |
| `T.compute.broadcast` | 广播 |
| `T.compute.view` | 改 shape（不改数据） |

**归约**

| API | 说明 |
|---|---|
| `T.compute.reduce_sum` / `reduce_max` / `reduce_min` | 沿指定维归约 |
| `T.compute.cumsum` | 前缀和 |
| `T.compute.topk` | Top-K 选择（bitonic-sort 风格近似模型，精度校验见 [known_issues](../development/known_issues.md)） |

**Cube**

| API | 说明 |
|---|---|
| `T.compute.gemm` | 矩阵乘（AIC cube）。两种用法：① 工程风格——写入预分配 region：`T.compute.gemm(a_region, b_region, out_l0c_region, init=True)`；② 理论风格——返回新 buffer：`out = T.compute.gemm(a, b, shape=(M,N), dtype=...)`。操作数语义见 [tileop_dsl_costmodel_matrix_cn.md](tileop_dsl_costmodel_matrix_cn.md) |

**其它**

| API | 说明 |
|---|---|
| `T.compute.scalar_aiv` | AIV 标量操作 |

## 同步：`T.sync.*`

| API | 说明 |
|---|---|
| `T.sync.barrier_all` | 当前 subtask 内全部前序事件完成后再继续（barrier） |

flag 式同步（set/wait flag）通过 op 级 API 表达；同步语义总览见 [../guides/sync_ops_guide.md](../guides/sync_ops_guide.md)。

## 通道（pipe）：`T.Pipe` / `T.QueuePipe` / `T.BroadcastPipe`

跨 task 生产消费**必须**用 pipe 表达（不要靠裸 GM region 猜依赖，见 [../guides/cv_pipe_modeling_guide.md](../guides/cv_pipe_modeling_guide.md)）。

```python
q_pipe = T.Pipe("workspace_1", shape=(128, 128), dtype="float32",
                capacity=2, bind="same_cv_group")
p_pipe = T.QueuePipe(capacity=2, bind="same_cv_group", producers=2)
```

构造参数：

| 参数 | 说明 |
|---|---|
| `capacity` | 通道容量（背压） |
| `bind` | `"same_cv_group"` / 全局，决定 producer/consumer 匹配范围 |
| `fanout` | `BroadcastPipe`：一个 token 广播给几个 consumer |
| `producers` | `QueuePipe`：多生产者合并 |
| `shape` / `dtype` / `mem_loc` | `T.Pipe` 作为 workspace tensor 时的张量属性 |
| `workspace` 或首个位置参数 | `T.Pipe` 绑定的 workspace 名 |

实例方法：

| API | 签名 | 说明 |
|---|---|---|
| `pipe[...]` | `pipe[0:m, 0:n]` | 作为 workspace tensor 使用，仅表达 copy 读写地址 |
| `pipe.push` | `pipe.push(token=<expr>)` | 生产一个 token |
| `pipe.pop` | `pipe.pop(token=<expr>)` | 消费一个 token |

`token` 是生产者/消费者匹配键；同一 `(channel, token, bind_group)` 的 push/pop 建立跨 task 依赖。
跨 task 同一数据的读写必须通过 `push/pop` 显式排序；`pipe[...]` 只说明数据放在哪里，不参与同步匹配。

## 完整片段

```python
from core.frontend.dsl import T

M, N, K, DTYPE = T.define_symbol(4)

@T.prim_func
def matmul(A: T.Tensor((M, K), DTYPE), B: T.Tensor((K, N), DTYPE), C: T.Tensor((M, N), DTYPE)):
    with T.task("compute", grid=(1,), core_type="AIC") as (i,):
        A_L0A = T.alloc.l0a((M, K), DTYPE)
        B_L0B = T.alloc.l0b((K, N), DTYPE)
        C_L0C = T.alloc.l0c((M, N), DTYPE)
        T.copy(A[0:M, 0:K], A_L0A[0:M, 0:K])
        T.copy(B[0:K, 0:N], B_L0B[0:K, 0:N])
        T.compute.gemm(A_L0A[0:M, 0:K], B_L0B[0:K, 0:N], C_L0C[0:M, 0:N], init=True)
```

> 上述为示意结构；真实算子的 tiling、分核、pipeline、pipe 传递见 `ops/eng/` 下的实现与 [../guides/operator_modeling_guide.md](../guides/operator_modeling_guide.md)。
