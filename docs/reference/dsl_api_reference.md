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
| `T.serial` | `for i in T.serial(end):` | 静态串行循环（编译期展开成多个 event） |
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

## 跨 task 通道

每个 token 有一个读者时用 `T.QueuePipe`，有多个读者时用 `T.BroadcastPipe`。两者都可以让多个生产者写同一份数据。生产者先写 `pipe[...]` 再发布，消费者先独立执行 `pop` 再读 `pipe[...]`。[CV Pipe 建模说明](../guides/cv_pipe_modeling_guide.md)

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
| `capacity` | `fanout` | 绑定范围内的槽数，也是同时存活的 token 上限，取正整数。 |
| `producers` | `1` | 发布同一 token 所需的不同生产者 task 实例数，取正整数。全部发布后 token 可消费。普通 Queue 的每个本地 token 需要恰好一次 `pop`。 |
| `fanout` | Queue 为 `1`，Broadcast 为 `2` | Queue 固定为 1。Broadcast 至少为 2，表示每次发布的默认读者数，也是上限。 |
| `bind` | `"same_cv_group"` | `"same_cv_group"` 按 CV 组分别匹配 token 并计算容量。`"global"` 在所有组间共享这两项。 |
| `fixed_slots` | `False` | 启用后，生产者为 token 指定物理槽。 |
| `ordered_tokens` | `False` | 仅固定槽可启用。同一绑定域、同一物理槽按整数 token 升序首次占用。 |

| 场景 | 签名 |
|---|---|
| 普通发布 | `pipe.push(token=t)` |
| Broadcast 为本次发布指定读者数 | `pipe.push(token=t, fanout=n)`，固定槽还需传入 `slot=s` |
| 固定槽发布 | `pipe.push(token=t, slot=s)` |
| 固定槽 Queue 分阶段交接 | `pipe.push(token=t, slot=s, stage=k)`、`pipe.pop(token=t, stage=k)` |
| Queue 消费 | `pipe.pop(token=t)` |
| Broadcast 消费 | `pipe.pop(token=t, consumer=i)` |
| 具名数据视图 | `sub_view = pipe.view(shape=..., dtype=..., strides=...)` |

`token` 可作为首个位置参数，缺省为 0，用于匹配交接。固定槽号 `slot` 取非负整数，同一 token 的所有生产者指定同一槽。广播的每个逻辑读者使用不同的整数编号。

同一 task 在一个绑定范围内向同一 pipe 发布多个不同的 token 时，每个 token 各占一个槽。多个生产者发布同一 token 只占一个槽。该 task 的 `pop` 释放的槽可供本次发布使用。例如，一个 task 向普通 Broadcast 连续发布两个 token，由其他 task 分别消费，即使两次都指定 `fanout=1`，也至少需要 `capacity=2`。

本次 `push` 的 `fanout` 可取 1 到声明上限，省略时继承声明值。同一绑定域内发布同一 token 的所有生产者必须使用相同的有效值，实际读者数须与之相等。按次指定读者数时，其值和决定该 token 参与者的分支条件须在 task 展开后可求值。

每个绑定范围内，等大槽的总分配字节数为 `capacity × prod(shape) × 每元素字节数`。`slot` 选物理槽，`pipe[...]` 选该槽的有效区间。固定槽须在第一次写入前被该 token 独占。默认由先获准执行的生产者取得空槽。启用 `ordered_tokens=True` 时，只对实际发布到同槽的 token 排序，编号允许有间隔。较小 token 暂未就绪时为它留槽，其他槽可独立推进。各消费者按 token 继承槽号，最后一个读者用完整槽或自己的切片后才释放整槽。

`QueuePipe` 和 `BroadcastPipe` 的 `push/pop` 表达 task 实例间的依赖。普通 pipe 和固定槽 pipe 均只允许在 task 的循环外调用，也可以写在循环外的条件分支中。分块搬运时，生产者在 `for` 循环中写完各块再 `push`，读者先 `pop` 再在循环中读各块。同一实例对同一固定槽 pipe 最多发布一个 token，可以消费多个 token。[分块读写示例](../guides/cv_pipe_modeling_guide.md#flashattention-的同槽分阶段发布)

`stage` 使用 DSL lowering 时可确定的非负整数，默认为 0。单生产者、单消费者的固定槽 Queue 可以分阶段发布同一 token。阶段从 0 连续编号，每阶段有一次发布和一次消费，所有发布指定同一槽。中间阶段的消费者可以在同槽写入新布局，再发布下一阶段。其他 token 复用该槽时，首写等待最终消费者的实际读取完成。

直接切片 `pipe[...]` 使用声明的布局。`pipe.view()` 从同一槽首地址解释数据，省略的 `shape`、`dtype` 继承声明。`strides` 以视图元素为单位，默认连续，切片保留父视图步幅。例如，对 `(64, 1024)` 的 FP32 槽调用 `pipe.view(dtype="float16")`，得到相同形状的 128 KiB 视图。创建视图没有分配、搬运或数值转换。任务内按逻辑切片追踪依赖，跨 dtype 或布局原地覆写时，由算子保证访问顺序和槽容量。

`T.copy` 的源或目的引用 pipe（包括先赋给局部变量的切片）时，显式传入 `slot`、`gm_slot`、`workspace_slot`、`gm_allocation` 均在 DSL lowering 报错。广播的 `consumer` 表达式须在 task 展开后得到整数逻辑读者编号。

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
