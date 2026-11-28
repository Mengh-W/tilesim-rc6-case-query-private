# TileSim DSL Programming Guide

This guide is for people who write operator models. It explains how to write the current TileSim DSL so that it can lower to TS-MIR and run through EventEval or RooflineEval.

TileSim DSL is a Python DSL for performance modeling. It encourages explicit local buffers, data movement, compute TileOps, synchronization, and schedulable tasks. Treat it as a model of hardware execution, not as a plain mathematical expression or a code generation template.

## The Short Version

```mermaid
flowchart LR
    A["Python DSL"] --> B["TS-MIR"]
    B --> C["SubTaskGraph"]
    C --> D["ExecutionPlan"]
    D --> E["EventEvaluator / RooflineEval"]
    E --> F["OperatorResult"]
```

When writing a DSL model, describe three things:

1. Where data lives: GM, UB, L1, L0A, L0B, L0C.
2. What the hardware does: `T.copy`, `T.compute.*`, `T.sync.*`.
3. How work is scheduled: `T.task` grids, core types, pipe dependencies, and optional core mapping.

## Mental Model

| Concept | TileSim API | Meaning |
|---|---|---|
| Operator function | `@T.prim_func` | A DSL function that can be lowered. |
| Input/output tensors | `T.Tensor(shape, dtype)` | Operator arguments in GM. |
| Schedulable unit | `T.task(name, grid=..., core_type=...)` | The basic task visible to Eval and Optim. |
| Local storage | `T.alloc.ub/l1/l0a/l0b/l0c(...)` | Explicit on-chip buffers. |
| Data movement | `T.copy(src, dst, ...)` | Timed by movement TileOp costmodels. |
| Compute | `T.compute.*(...)` | Timed by compute TileOp costmodels. |
| Static loop inside a task | `for k in T.serial(n)` | Expanded when a subtask body is evaluated. |
| CV communication | `T.QueuePipe` / `T.BroadcastPipe` | Producer-consumer dependencies and fanout. |

`T.task` is the central TileSim DSL construct. Each task describes a unit of work that the backend can expand, place, schedule, and evaluate:

```python
with T.task("qk", grid=(blocks,), core_type="AIC") as bid:
    ...

with T.task("softmax", grid=(blocks, 2), core_type="AIV") as (bid, lane):
    ...
```

This makes scheduling, placement, pipelining, and producer-consumer relations explicit at the task/subtask level.

## Minimal Engineering Model

The following vector add model shows the common AIV pattern: load from GM to UB, compute in UB, and store back to GM.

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

Notes:

- `T.define_symbol(5)` creates symbolic inputs for dynamic shapes, dtypes, and tiling parameters.
- `T.task(..., core_type="AIV")` marks this work as vector-side work.
- `grid=(...)` determines how many subtasks will be created.
- Slices affect both data movement size and compute shape.
- Single indexes follow Python semantics: `x[i]` means one element. TileSim does not infer block size from `grid`; use explicit slices such as `x[i * block:(i + 1) * block]` for block movement.
- Timed compute TileOps should use `T.compute.xxx`. Top-level `T.xxx` is reserved for structured DSL entries.

## Cube / Matmul Model

The following L0 matmul model uses `T.compute.gemm` as the public cube compute entry. The input and output buffer memory locations determine whether it lowers to high-level GEMM or lower-level MMAD.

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

`T.compute.gemm` has two common lowering paths:

- L0A/L0B inputs with an L0C accumulator: lowers to `ts.mmad`, which is useful when matching hardware MMAD traces.
- Non-L0 inputs: lowers to higher-level `ts.gemm`, which may include implicit movement components.

For accuracy work against CAModel traces that expose MMAD, MTE1, and FIXPIPE events, prefer explicit L1 to L0A/L0B copies, `T.compute.gemm`, and L0C writeback.

## CV Fusion and Pipes

On the target NPU, a CV group can be modeled as `1 AIC + 2 AIV`. If AIC produces one intermediate result and both AIV0 and AIV1 consume it, do not rely on workspace address aliasing to infer dependencies. Use a pipe:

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

There are two separate meanings here:

- `push/pop` models synchronization, capacity, fanout, and CV-group binding.
- `pipe[...]` models the workspace address and data amount for real movement cost.

`BroadcastPipe(fanout=2)` means AIC pushes once and AIV0/AIV1 each pop once. `QueuePipe` is suitable for one producer to one consumer, or for multiple producers satisfying one logical token.

Avoid this pattern for CV communication:

```python
T.copy(score_l0c, workspace[...])  # AIC task
T.copy(workspace[...], score_ub)   # AIV task
```

It may let region analysis infer some RAW/WAR/WAW ordering, but it cannot express fanout, capacity, backpressure, or CV binding.

## When To Use MIX Tasks

For most engineering models, prefer separate `AIC` and `AIV` tasks. This makes scheduling search and trace comparison easier.

Use a `MIX` task when the real kernel behaves like tightly coupled AIC/AIV work inside the same logical tile:

```python
with T.task("fa_single_s1", grid=(q_tiles,), core_type="MIX") as qb:
    ...
```

A `MIX` task is useful for local AIC/AIV collaboration within one subtask. Cross-task CV communication still uses `bind="same_cv_group"`. One task must not both push and pop the same channel.

## Theoretical-Limit Models

Theoretical-limit models usually care about total compute, total movement, and roofline limits, not detailed task scheduling. They can still use `@T.prim_func`, `T.Tensor`, and `T.compute.*`:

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

If scheduling is irrelevant, omit `T.task`. If a theoretical model needs tiling or local reuse, a task is allowed, but do not add complex CV synchronization unless it matters to the model.

## Where To Put Operator Code

For engineering models, keep DSL kernels separate from operator entry classes:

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

Rules:

- `dsl_kernels/**` owns `@T.prim_func`, `T.define_symbol`, `T.task`, `T.copy`, `T.compute.*`, and pipes.
- `vec_op/**`, `cube_op/**`, and `cv_fused_op/**` own operator entry classes, registration, input checks, dynamic shape binding, tiling, and core mapping.
- Operator entry classes should reference kernels via `operator_dsl = kernel_func`.
- Do not define DSL kernels inside operator entry class files.

Operator entry class skeleton:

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

## Common APIs

| API | Usage |
|---|---|
| `T.define_symbol(n)` | Declare symbolic parameters used in DSL code. |
| `@T.prim_func` | Mark a function as a TileSim DSL kernel. |
| `T.Tensor(shape, dtype)` | Annotate function argument shape and dtype. |
| `T.task(name, grid=..., core_type="AIC/AIV/MIX")` | Declare schedulable work. |
| `T.serial(n)` | Serial loop inside a task. |
| `T.alloc.gm/ub/l1/l0a/l0b/l0c(shape, dtype)` | Declare storage. |
| `T.copy(src, dst, **attrs)` | Model data movement. |
| `T.compute.add/sub/mul/div/max/min(...)` | Binary vector compute. |
| `T.compute.abs/exp/log/sqrt/relu/cast/muls(...)` | Unary or scalar vector compute. |
| `T.compute.reduce_sum/reduce_max/reduce_min(...)` | Reduction compute. |
| `T.compute.broadcast/view(...)` | Broadcast or view. |
| `T.compute.gemm(...)` | Cube compute; L0A/L0B/L0C path can match MMAD. |
| `T.compute.topk/fill/cumsum(...)` | Special vector ops; check coverage before using them for accuracy work. |
| `T.scatter(src, dst, ...)` | Scatter-like modeling entry; check coverage first. |
| `T.QueuePipe(...)` | One-to-one or multi-producer token channel. |
| `T.BroadcastPipe(...)` | One-to-many token channel. |
| `T.sync.barrier_all()` | Explicit barrier dependency; currently mostly zero-latency sync structure. |
| `T.ceildiv/T.min/T.max` | Shape, grid, tile-tail, and bound helpers. |

Costmodel coverage:

- `docs/reference/tileop_dsl_costmodel_matrix.md`
- `docs/reference/tileop_costmodel_coverage.md`
- `docs/development/known_issues.md`

## Programming Principles

1. Write hardware events, not just math.
   TileSim DSL is not a NumPy graph. `T.compute.exp`, `T.compute.reduce_sum`, and `T.copy` affect trace and costmodel results.

2. Put timed compute in `T.compute.*`.
   Keep top-level `T.xxx` for structured DSL concepts such as `T.task`, `T.Tensor`, `T.copy`, `T.serial`, and pipes.

3. Use pipes for cross-CV-task dependencies.
   Plain workspace copies cannot express AIC push once and multiple AIV-lane pops.

4. Match instruction counts before matching time.
   A good accuracy workflow is: instruction count, data amount, component busy time, then E2E latency.

5. Confirm costmodel support before adding a new op.
   A frontend spelling does not mean the backend can time it accurately. Unsupported ops should not silently fall back to constant latency.

## Common Mistakes

| Not recommended | Use |
|---|---|
| `T.tile.add(a, b)` | `T.compute.add(a, b)` |
| `T.add(a, b)` | `T.compute.add(a, b)` |
| `T.gemm_v0(a, b, c)` | `T.compute.gemm(a, b, c)` |
| `T.alloc_ub(shape, dtype)` | `T.alloc.ub(shape, dtype)` |
| `T.barrier_all()` | `T.sync.barrier_all()` |
| `T.copy(workspace, ub)` as CV sync | `pipe.pop(...)`, then `T.copy(pipe[0:m, 0:n], ub)` |
| `@T.prim_func` inside operator entry class files | Put kernels under `ops/eng/<op>/<arch>/dsl.py**` |

## Minimal Verification

Structure guard:

```bash
PYTHONPATH=. pytest tests/ut/ops/eng/test_ops_structure.py -q
```

TileOp coverage check:

```bash
PYTHONPATH=. python scripts/maintenance/generate_tileop_coverage.py --check
```

For accuracy work, export a Chrome tracing JSON and inspect:

1. Instruction counts by type.
2. Data amount per instruction type.
3. Non-overlapped busy time per pipeline.
4. End-to-end latency.
