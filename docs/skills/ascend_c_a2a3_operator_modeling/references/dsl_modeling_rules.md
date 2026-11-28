# TileSim DSL Modeling Rules For Ascend C A2/A3

## Data Movement And Synchronization

Use separate constructs for data and dependencies:

| Purpose | DSL |
|---|---|
| Real data movement | `T.copy(...)` |
| Compute | `T.compute.*`, `T.tile.*`, `T.mmad`/`T.compute.gemm` |
| Cross-task dependency token | `pipe.push(...)`, `pipe.pop(...)` |
| Shared logical storage | `pipe[...]` on a `T.QueuePipe` or `T.BroadcastPipe` with a declared shape |

Rules:

- `push/pop` never implies memory copy.
- If producer data is consumed by another task/core/pipeline, model the actual storage path with explicit copy or a supported TileOp.
- A producer can push after multiple small copies. The token means the logical tile is ready, not that there was one copy.
- A consumer can pop once and then perform multiple reads, or multiple consumers can pop from a broadcast pipe.
- Do not use `copy + workspace` as a substitute for synchronization. Use `push/pop`.

Example:

```python
qk_pipe = T.QueuePipe("qk_workspace", shape=(BM, BN), dtype="float32", capacity=2, bind="same_cv_group")

with T.task("bmm1_qk", grid=(B, H, q_tiles, kv_tiles), core_type="AIC") as (b, h, qb, kb):
    token = (((b * H + h) * q_tiles + qb) * kv_tiles + kb)
    ...
    T.compute.gemm(...)
    T.copy(score_l0c[0:q_count, 0:k_count], qk_pipe[0:q_count, 0:k_count])
    qk_pipe.push(token=token)

with T.task("vec1_softmax", grid=(B, H, q_tiles, kv_tiles), core_type="AIV") as (b, h, qb, kb):
    token = (((b * H + h) * q_tiles + qb) * kv_tiles + kb)
    qk_pipe.pop(token=token)
    T.copy(qk_pipe[0:q_count, 0:k_count], score_ub[0:q_count, 0:k_count])
    ...
```

## Core Types

Use `core_type` deliberately:

| `core_type` | Use For |
|---|---|
| `AIC` | Cube/matmul/fixpipe-dominant stage |
| `AIV` | Vector/copy-dominant stage on vector lanes |
| `MIX` | Source stage truly binds one AIC with one or more AIV lanes in the same logical stage |

For 1AIC+2AIV CV groups:

- Map AIC stage to `cv_group`.
- Map AIV stage to `cv_group + lane`.
- Do not assume AIV0/AIV1 split rows unless source proves it. Some kernels assign a complete logical q-block to each lane.
- Implement `core_mapping` from source `blockIdx/splitFactorSize` rules, not from round-robin guesswork.

## Loops And Static Expansion

Use `T.serial` for DSL loops that are part of the modeled kernel body. It distinguishes DSL static/structured loops from Python loops used to generate code.

Use Python-side branching in the wrapper for branch selection and shape normalization. Use DSL `if`/`T.serial` only when the branch/loop belongs to the modeled kernel and must be visible to MIR/eval.

## Algorithmic Approximation Labels

If a model intentionally uses coarse algorithmic stages, state it in the modeling note:

```text
Task granularity: algorithmic-stage approximation.
Accuracy expectation: useful for scheduling/search trends, not source-instruction count.
Refinement path: split by source logical tile and pipeline stage invocation.
```

Do not mix this with source-faithful claims in the same report.

## Required DSL Checks

Before comparing latency, verify:

- Task grids match source logical work count.
- `push/pop` token domains match producer/consumer logical tile domains.
- Workspace slots match source ping-pong/triple-buffer behavior where relevant.
- Every cross-task read/write sharing path has an explicit `push/pop` dependency edge.
- Memory paths are explicit and have correct source/destination mem loc.
- AIC/AIV/MIX placement follows source core mapping.
