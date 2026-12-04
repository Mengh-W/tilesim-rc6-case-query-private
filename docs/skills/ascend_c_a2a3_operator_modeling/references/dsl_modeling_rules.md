# TileSim DSL Modeling Rules For Ascend C A2/A3

Use the common definitions of [task and grid](../../../reference/dsl_api_reference.md#task-与-grid) and [pipe, token, slot and stage](../../../reference/dsl_api_reference.md#跨-task-通道). The examples below map them to A2/A3 source kernels.

## Data Movement And Synchronization

Use separate constructs for data and dependencies:

| Purpose | DSL |
|---|---|
| Real data movement | `T.copy(...)` |
| Compute | `T.compute.*` including `T.compute.gemm` |
| Cross-task dependency token | `pipe.push(...)`, `pipe.pop(...)` |
| Shared logical storage | `pipe[...]` on a `T.QueuePipe` or `T.BroadcastPipe` with a declared shape |

Rules:

- `push/pop` never implies memory copy.
- If producer data is consumed by another task/core/pipeline, model the actual storage path with explicit copy or a supported TileOp.
- A producer can push after multiple small copies. The token means the logical tile is ready, not that there was one copy.
- A consumer can pop once and then perform multiple reads, or multiple consumers can pop from a broadcast pipe.
- Do not use `copy + workspace` as a substitute for synchronization. Use `push/pop`.

### GM slot reuse in arch22 FlashAttention

The kernel reuses the FP32 QK workspace for packed FP16/BF16 probabilities. The model uses a single-producer fixed-slot Queue with four GM slots per CV group (two ping-pong slots per AIV lane). The token identifies `(b, n, qb, kb)`. The lane and source pipeline iteration determine `gm_slot`. [Kernel model](../../../../ops/eng/flash_attention/a2a3_ascend_c/dsl.py) · [Workspace layout and source assumptions](../../../../ops/eng/flash_attention/a2a3_ascend_c/MODELING.md)

| Task instance | Reads, writes and token handoff |
| --- | --- |
| BMM1 | Fixpipe writes all QK column blocks, then `score_pipe.push(token=token, slot=gm_slot, stage=0)` publishes QK. |
| Vec1 | `score_pipe.pop(token=token, stage=0)` admits the QK reads. Each row block computes softmax, casts and writes P through a half-precision view of the same storage. After the loop, `score_pipe.push(token=token, slot=gm_slot, stage=1)` publishes P. |
| BMM2 | `score_pipe.pop(token=token, stage=1)` precedes the P reads into L1. |

Publishing P with `score_pipe.push(token=token, slot=gm_slot)` is incorrect here. The default stage repeats the stage-0 publication for the same token. BMM2 needs the completed P tile at stage 1. Using a second, independent workspace for P also loses the source's physical slot reuse. In the trace, BMM2's first P read must follow Vec1's last P write. [Worked pipe example](../../../guides/cv_pipe_modeling_guide.md#flashattention-的同槽分阶段发布) · [Trace regression](../../../../tests/ut/ops/engineering_model/test_flash_attention_ascend_c_pipe_sync.py)

## Core Types

Use `core_type` deliberately:

| `core_type` | Use For |
|---|---|
| `AIC` | Cube/matmul/fixpipe-dominant stage |
| `AIV` | Vector/copy-dominant stage on vector lanes |
| `MIX` | Source stage truly binds one AIC with one or more AIV lanes in the same logical stage |

For 1AIC+2AIV CV groups:

- Map AIC stage to `cv_group`.
- Bind each AIV instance to its CV group and the source-selected AIV lane in that group.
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
