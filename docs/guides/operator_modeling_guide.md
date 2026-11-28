# TileSim 算子建模指南

本文档描述当前主路径的建模方式。旧版工程可达、旧版 DSL 工程可达、旧版 DSL 理论极限入口已经移除；新算子统一基于 Python DSL lowering 到 TS-MIR，再进入工程可达 EventEval 或理论极限 RooflineEval。

## 主路径

工程可达：

```text
EngineeringOperator.operator_dsl
  -> core.frontend.dsl.ast_to_mir.dsl_to_mir
  -> TS-MIR FuncOp/TaskOp/MirOp
  -> SubTaskGraph
  -> core.backend.planning.ExecutionPlan
  -> EventEvaluator
  -> TileOp costmodel
  -> OperatorResult
```

理论极限：

```text
TheoreticalOperator.operator_dsl
  -> TS-MIR
  -> LogicalGraph
  -> RooflineEval
  -> OperatorResult
```

## DSL 基本写法

```python
from core.frontend.dsl import T

M, N, K, DTYPE = T.define_symbol(4)


@T.prim_func
def matmul_l0(
    A: T.Tensor((M, K), DTYPE),
    B: T.Tensor((K, N), DTYPE),
    C: T.Tensor((M, N), DTYPE),
):
    with T.task("mm", grid=(1,), core_type="AIC") as _:
        A_L1 = T.alloc.l1((M, K), DTYPE)
        B_L1 = T.alloc.l1((K, N), DTYPE)
        A_L0 = T.alloc.l0a((M, K), DTYPE)
        B_L0 = T.alloc.l0b((K, N), DTYPE)
        C_L0 = T.alloc.l0c((M, N), "float32")
        T.copy(A[0:M, 0:K], A_L1)
        T.copy(B[0:K, 0:N], B_L1)
        T.copy(A_L1, A_L0)
        T.copy(B_L1, B_L0)
        T.compute.gemm(A_L0, B_L0, C_L0, init=True)
        T.copy(C_L0, C[0:M, 0:N])
```

建模规则：

- `T.task(name, grid=..., core_type="AIC|AIV|MIX")` 表达最小可调度单元。
- `T.alloc.ub/l1/l0a/l0b/l0c` 表达本地存储。
- `T.copy` 表达真实搬运或 fixpipe，不用于裸表达跨 CV task 同步。
- `T.compute.*` 表达可计时计算 TileOp，例如 `gemm/add/mul/div/exp/reduce_sum/broadcast`。
- 动态 shape 由算子类 `_dynamic_shape_assign()` 绑定到 `T.define_symbol()` 的符号。

## CV 通信

跨 AIC/AIV task 的中间结果必须使用 pipe 表达生产消费关系：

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

`push/pop` 负责同步、容量、fanout 和 SubTaskGraph 依赖；`T.copy(..., pipe[...])` / `T.copy(pipe[...], ...)` 负责真实 workspace 搬运事件。

禁止写法：

```python
T.copy(score_l0c, workspace_s[...])  # AIC task
T.copy(workspace_s[...], score_ub)   # AIV task
```

这种写法虽然能通过 RAW/WAR/WAW 猜出部分顺序，但不能表达 channel 容量、fanout、同一 CV group 绑定和 AIC push 一次 / AIV 多 lane pop 多次的语义。

## 分核与执行计划

基础分核在 `core.backend.planning`：

- `by_index(lambda i, j: ...)`：用户按 task index 定义 `cv_group`。
- 返回 `CoreBinding(cv_group=..., lane=..., physical_core=...)` 可显式指定 AIV lane 或非 CV fallback。
- `ExecutionPlan` 是 Planning 与 Eval 的交接结构；当前基础版接受固定 `subtask_order` 和 `placement.bindings`。

Eval 只理解固定结构，不理解任意 policy 语义。优化模块如果存在，应先产出确定的 subtask 顺序与 placement，再交给 Eval。

## TileOp 与 costmodel

新增 DSL op 前必须确认后端支持：

- 有真实 TileOp costmodel：可以进入主路径。
- 只有 placeholder/approximation：必须在代码和文档中标注。
- 无 costmodel：不要静默 fallback 到常数时间。

修改 TileOp 或 costmodel registry 后运行：

```bash
PYTHONPATH=. python scripts/maintenance/generate_tileop_coverage.py
PYTHONPATH=. python scripts/maintenance/generate_tileop_coverage.py --check
```

相关文档：

- `docs/reference/tileop_dsl_costmodel_matrix_cn.md`
- `docs/reference/tileop_costmodel_coverage.md`
- `docs/development/known_issues.md`

## 验证标准

单算子最低验证：

- DSL lowering 到 TS-MIR 成功。
- Eval 返回 `latency > 0`。
- `tuning_result["channel_actions"]` 能体现预期 push/pop。
- trace 能导出 chrome tracing JSON。
- 工程可达 smoke 脚本通过：`PYTHONPATH=. python scripts/validation/dsl_migration_smoke.py`。

精度/正确性验证顺序：

1. 指令数量是否对齐。
2. 每条指令的数据量是否对齐。
3. 去除 overlap 后的组件 busy time 是否对齐。
4. 最后再看 E2E latency。
