# TileSim DSL TileOp and CostModel Matrix

This document describes the public TileSim DSL surface and how each DSL spelling maps to TS-MIR, TileOpCode, and backend costmodel support.

DSL is grouped by semantic domain:

| Domain | Spelling | Meaning |
|---|---|---|
| Scheduling | `T.task(...)` | Defines a schedulable task, grid, and core type. |
| Storage | `T.alloc.gm/ub/l1/l0a/l0b/l0c(...)` | Declares modeled storage. |
| Data movement | `T.copy(src, dst, ...)` | Explicit copy/move behavior. |
| Compute | `T.compute.*(...)` | All compute TileOp DSL entries. |
| Sync | `T.sync.barrier_all()`, `QueuePipe/BroadcastPipe` | Synchronization, channels, and producer-consumer dependencies. |
| Scalar/structure | `T.serial/T.ceildiv/T.min/T.max` | Loops, grids, tails, and bounds. |

Timing is determined by the lowered TS-MIR op, TileOpCode, and backend costmodel, not by guessing from namespace names. `T.compute.gemm`, `T.compute.reduce_sum`, and `T.compute.add` are compute TileOps; `T.copy` is a movement TileOp; `T.alloc.*` and task/channel constructs are mostly modeling structure.

Legacy spellings `T.tile.*`, `T.gemm_v0`, `T.reduce_*`, `T.broadcast`, `T.alloc_*`, `T.barrier_all`, and `T.Task` are no longer public DSL API and are not accepted by the v2 lowerer.

## CostModel Status

| Status | Meaning |
|---|---|
| Real | Backend has a parameterized costmodel using bandwidth, CCE vector cycles, cube cycles, or roofline logic. |
| Approximation | Timed through an existing TileOp, but the operation is not modeled as an independent hardware primitive yet. |
| Placeholder | A handler exists but intentionally returns zero latency/cycles. Useful for migration continuity, not accuracy conclusions. |
| Metadata / No runtime cost | Structural metadata, allocation, view, or sync dependency with no runtime cost in the current evaluator. |
| Unsupported | The DSL entry exists or is planned, but lowering/schema/costmodel is not complete. |

## Suite / Fallback Selection

TileOp costmodels are resolved through a two-layer suite lookup, implemented by `TileOpModelSelection` (`core/backend/tile_op_costmodel/entity.py`) and `TileOpRegistry.resolve_with_selection` (`core/backend/tile_op_costmodel/tile_op_registry.py`):

1. **Requested suite lookup**: look the registry up by op / arch / version using `selection.suite` (e.g. `plain` / `ascend_c_api` / `roofline`).
2. **Fallback suite lookup**: if the requested suite has no registered entry, retry with `selection.fallback_suite` (using that suite's highest version).
3. **Fallback suite has a default**: `TileOpModelSelection` defaults to `suite=plain`, `fallback_suite=default`; `default` maps to the bundled `plain` costmodel in the dispatcher.
4. **Error if both miss**: when neither requested nor fallback suite is registered, a `KeyError` is raised carrying both suite names and their respective failure reasons.

Constraints:

- **Fallback is triggered only by missing registration**: an exception raised by the handler itself propagates as-is and never falls back.
- **No strict switch**: this round does not add a "disable fallback" hard switch. Use `dispatch_tileop` (single suite, no fallback) when an exact match is required.
- **No microarch config standardization this round**: suite/fallback only selects which costmodel to use; it does not standardize microarch parameters.

Entry points:

- `predict_tileop` / `dispatch_tileop`: single suite; a miss raises immediately, no fallback.
- `predict_tileop_with_selection` / `dispatch_tileop_with_selection`: the two-layer suite → fallback path.

The returned `TileOpDispatchMetadata` sets `fallback=True` when the fallback suite was used; `reason` carries the requested suite's failure reason.

## Current DSL Surface

| DSL spelling | Domain | Timed TileOp category | TS-MIR op | TileOpCode | Main resource / pipe | CostModel status | Backend notes |
|---|---|---|---|---|---|---|---|
| `T.compute.add(lhs, rhs)` | compute | Vector compute | `ts.add` | `ADD` | `VEC` | Real | Plain CCE vector cycle model via `VecOpType.VADD`. |
| `T.compute.sub(lhs, rhs)` | compute | Vector compute | `ts.sub` | `SUB` | `VEC` | Real | Via `VecOpType.VSUB`. |
| `T.compute.mul(lhs, rhs)` | compute | Vector compute | `ts.mul` | `MUL` | `VEC` | Real | Via `VecOpType.VMUL`. |
| `T.compute.div(lhs, rhs)` | compute | Vector compute | `ts.div` | `DIV` | `VEC` | Real | Via `VecOpType.VDIV`. |
| `T.compute.max(lhs, rhs)` | compute | Vector compute | `ts.max` | `MAX` | `VEC` | Real | Via `VecOpType.VMAX`. |
| `T.compute.min(lhs, rhs)` | compute | Vector compute | `ts.min` | `MIN` | `VEC` | Real | Via `VecOpType.VMIN`. |
| `T.compute.equal(lhs, rhs)` | compute | Vector compare | `ts.equal` | `EQUAL` | `VEC` | Real | Via `VecOpType.CMPV_EQ`. |
| `T.compute.greater_equal(lhs, rhs)` | compute | Vector compare | `ts.greater_equal` | `GREATER_EQUAL` | `VEC` | Real | Via `VecOpType.VCMPV_GE`. |
| `T.compute.select(mask, value)` | compute | Vector select | `ts.select` | `SELECT` | `VEC` | Real | Via `VecOpType.VSEL`; currently modeled as a binary op carrying mask/value operands. |
| `T.compute.muls(src, scalar)` | compute | Vector scalar compute | `ts.muls` | `MULS` | `VEC` | Real | Second operand may be scalar-like. |
| `T.compute.abs(src)` | compute | Vector unary compute | `ts.abs` | `ABS` | `VEC` | Real | Via `VecOpType.VABS`. |
| `T.compute.exp(src)` | compute | Vector unary compute | `ts.exp` | `EXP` | `VEC` | Real | Via `VecOpType.VEXP`. |
| `T.compute.log(src)` | compute | Vector unary compute | `ts.log` | `LOG` | `VEC` | Real | Via `VecOpType.LOG`. |
| `T.compute.sqrt(src)` | compute | Vector unary compute | `ts.sqrt` | `SQRT` | `VEC` | Real | Via `VecOpType.VSQRT`. |
| `T.compute.cast(src, dtype=...)` | compute | Vector conversion | `ts.cast` | `CAST` | `VEC` | Real with caveats | Supported dtype pairs use conversion cycles; same-size casts may return zero. |
| `T.compute.reduce_sum(src, axis=...)` | compute | Vector reduction | `ts.reduce_sum` | `REDUCE_SUM` | `VEC` | Real | Plain reduction model using VADD + VCGADD-style cycles. |
| `T.compute.reduce_max(src, axis=...)` | compute | Vector reduction | `ts.reduce_max` | `REDUCE_MAX` | `VEC` | Real | VMAX + VCGMAX-style cycles. |
| `T.compute.reduce_min(src, axis=...)` | compute | Vector reduction | `ts.reduce_min` | `REDUCE_MIN` | `VEC` | Real | VMIN + VCGMAX-style reduction path. |
| `T.compute.broadcast(src, axis=...)` | compute | Vector rearrange/expand | `ts.broadcast` | `BROADCAST` | `VEC` | Real | Via `VecOpType.VBRCB`. |
| `T.compute.gemm(a, b, acc)` with L0A/L0B inputs | compute | Cube compute | `ts.mmad` | `MMAD` | `CUBE` | Real | Explicit MMAD modeling path. |
| `T.compute.gemm(a, b, acc)` with non-L0 inputs | compute | Cube compute plus implicit movement | `ts.gemm` | `GEMM` | `CUBE` + possible MTE component | Real | Existing GEMM costmodel; unit latency may include copy components. |
| `T.compute.topk(src, src)` | compute | Vector selection/sort-like compute | `ts.topk` | `TOPK` | `VEC` | Approximation | Uses a bitonic-sort-style migration model; instruction count, data amount, and component time still need accuracy validation. See [KNOWN_ISSUES.md](../development/known_issues.md). |
| `T.compute.fill(dst, value)` | compute | Vector init/fill | `ts.muls` | `MULS` | `VEC` | Approximation | Currently lowered as `muls(dst, value)`, not a dedicated fill/dup model. |
| `T.compute.scalar_aiv()` | compute marker | Scalar placeholder | `ts.scalar_aiv` | `SCALAR_AIV` | none in theoretical evaluator | Placeholder / fit-only | Used only for legacy scalar placeholder operators such as `FloorDiv`/`PadV3`; theoretical evaluator skips TileOp dispatch and lets `SCALAR_TIME` post-fit provide latency. |
| `T.compute.axpy(...)` | compute | Vector fused compute | N/A | N/A | N/A | Unsupported | Namespace stub only; no DSL lowering/schema yet. |
| `T.copy(src, dst)` | copy | Memory movement or UB copy | `ts.copy` | `COPY` | MTE / VEC / FIXPIPE | Real | Resource and model depend on src/dst memory path. |
| `T.alloc.ub(shape, dtype)` | alloc | Metadata | `ts.alloc` | `ALLOC` | none | Metadata / No runtime cost | Declares UB storage. |
| `T.alloc.gm(shape, dtype)` | alloc | Metadata | `ts.alloc` | `ALLOC` | none | Metadata / No runtime cost | Declares modeled GM workspace. |
| `T.alloc.l1(shape, dtype)` | alloc | Metadata | `ts.alloc` | `ALLOC` | none | Metadata / No runtime cost | Declares L1 storage. |
| `T.alloc.l0a(shape, dtype)` | alloc | Metadata | `ts.alloc` | `ALLOC` | none | Metadata / No runtime cost | Declares L0A storage. |
| `T.alloc.l0b(shape, dtype)` | alloc | Metadata | `ts.alloc` | `ALLOC` | none | Metadata / No runtime cost | Declares L0B storage. |
| `T.alloc.l0c(shape, dtype)` | alloc | Metadata | `ts.alloc` | `ALLOC` | none | Metadata / No runtime cost | Declares L0C storage. |
| `T.QueuePipe(...).push/pop` | sync/channel | Dependency modeling | `ts.channel_push` / `ts.channel_pop` | `SET_FLAG` / `WAIT_FLAG` | none currently | Metadata / No runtime cost | Models producer-consumer readiness only; use explicit `T.copy` for workspace data movement. |
| `T.BroadcastPipe(...).push/pop` | sync/channel | Dependency modeling | `ts.channel_push` / `ts.channel_pop` | `SET_FLAG` / `WAIT_FLAG` | none currently | Metadata / No runtime cost | Supports fanout, e.g. one AIC producer and two AIV consumers. |
| `T.sync.barrier_all()` | sync | Synchronization | `ts.barrier_all` | `BARRIER` | none currently | Metadata / No runtime cost | Dependency/sync only; no explicit barrier latency yet. |
| Tensor slicing / region view | Python expression | Metadata view | region attrs / `ts.view` where used | `VIEW` | none | Metadata / No runtime cost | Region effects drive RAW/WAR/WAW dependencies and transfer size. |
| `T.task(...)` | schedule | Scheduling structure | `TaskOp` | N/A | maps to AIC/AIV/MIX resources at Event stage | Not a TileOp | Defines task grid, core type, and index space. |
| `T.serial(n)` | structure | Static loop structure | `ForOp` | N/A | N/A | Not a TileOp | Expanded/evaluated when subtask body is evaluated. |
| `T.ceildiv/T.min/T.max` | scalar helper | Index expression | expression | N/A | N/A | Not a TileOp | Used for grid, tiling, tails, and bounds. |

## Adaptor-Only MIR Coverage

The following TS-MIR schemas are accepted for external adaptors such as TTIR, HIVM, or PyTorch tracing. They are not recommended public DSL spellings unless an explicit `T.compute.*` frontend entry exists above.

| Source/adaptor spelling | TS-MIR op | TileOpCode | Main resource / pipe | CostModel status | Notes |
|---|---|---|---|---|---|
| PyTorch / TTIR / HIVM elementwise scalar variants | `ts.adds`, `ts.subs`, `ts.divs`, `ts.maxs`, `ts.mins` | `ADDS`, `SUBS`, `DIVS`, `MAXS`, `MINS` | `VEC` | Real | Accepted to preserve source IR semantics; public DSL should prefer `T.compute.add/sub/div/max/min` unless scalar form is required. |
| PyTorch / TTIR / HIVM not-equal compare | `ts.not_equal` | `NOT_EQUAL` | `VEC` | Real | Adaptor schema for compare ops. |
| PyTorch / TTIR layout op | `ts.transpose` | `TRANSPOSE` | `VEC` | Real | Lowered as a unary vector rearrange op when the source graph treats transpose as timed. |
| PyTorch rsqrt | `ts.rsqrt` | `RSQRT` | `VEC` | Real | Supported by the plain unary costmodel path. |
| PyTorch cumulative sum | `ts.cumsum` | `CUMSUM` | `VEC` | Real | Plain model expands to vector add plus UB/register movement. |
| PyTorch round | `ts.round` | `ROUND` | `VEC` | Real | Plain vector model. |
| PyTorch cat/assemble | `ts.assemble` | `ASSEMBLE` | none | Placeholder / metadata-like | Current plain handler returns zero latency; useful for graph continuity, not accuracy conclusions. |
| PyTorch store marker | `ts.store` | `STORE` | theoretical copy-out marker | Theoretical marker | Used by the theoretical roofline evaluator to trigger output movement accounting. |
| PyTorch load marker | `ts.load` | `LOAD` | theoretical copy-in marker | Theoretical marker | Accepted for adaptor completeness. |
| HIVM scalar AIC marker | `ts.scalar_aic` | `SCALAR_AIC` | none in theoretical evaluator | Placeholder / fit-only | Mirrors `ts.scalar_aiv` for AIC-side scalar placeholders. |

## Recommended Public DSL Convention

Use semantic domains in new operator models:

```python
with T.task("softmax", grid=(blocks, 2), core_type="AIV") as (bid, lane):
    x_ub = T.alloc.ub((tile_m, tile_n), dtype)
    T.copy(x[...], x_ub, aiv_lane=lane)
    m = T.compute.reduce_max(x_ub, axis=-1, shape=(tile_m, 1), aiv_lane=lane)
    y = T.compute.exp(T.compute.sub(x_ub, m, aiv_lane=lane), aiv_lane=lane)
    T.copy(y, out[...], aiv_lane=lane)
```

Do not use or add these legacy DSL spellings:

- `T.tile.*`
- `T.gemm_v0`
- `T.reduce_sum/reduce_max/reduce_min`
- `T.broadcast`
- `T.alloc_ub/alloc_L1/alloc_L0A/...`
- `T.barrier_all`
- `T.Task`

## Current Known Gaps

- `T.compute.topk` has an approximate costmodel, but it still needs accuracy validation.
- `T.compute.fill` is modeled as `MULS`; a real fill/dup costmodel may be needed if accuracy requires it.
- `T.compute.scalar_aiv` is a migration-only marker for scalar placeholder operators, not a public modeling primitive for accuracy work.
- `T.compute.axpy` is a namespace stub only and is not lowerable in DSL.
- `T.sync.barrier_all`, channel push/pop, alloc, and view are zero-time modeling constructs. If hardware sync cost matters, a sync costmodel should be added explicitly.

## High-Level Operator Registry Notes

- `OpType.FfnSwiglu` is a high-level operator enum for the theoretical SwiGLU FFN model. It was split from `OpType.AddMM` so that AddMM and FFN no longer overwrite each other in the backend registry.
