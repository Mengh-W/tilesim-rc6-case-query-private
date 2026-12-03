# Task Modeling For Ascend C A2/A3 Kernels

## Map source work to task instances

A `T.task` declaration defines a template. Each grid index tuple creates one subtask instance. In an A2/A3 pipeline where a stage hands off one logical tile at a time, one instance can represent one invocation of that stage for that tile. Determine the grid from the source loop bounds and keep loops that reuse the same core binding inside the instance. [Task and grid](../../../reference/dsl_api_reference.md#task-与-grid)

For example, the arch22 FlashAttention `bmm1_qk` task has grid `(B, N, q_tiles, kv_tiles)`. With `B=N=1`, two query tiles and three KV tiles, the planner creates six BMM1 instances. Within each instance, `T.serial(bmm1_chunks)` iterates over base-N blocks, issuing MMAD and Fixpipe for each block. Moving this loop index into the grid would turn the blocks into independently schedulable work and change the tile-level handoff to Vec1. [Kernel model](../../../../ops/eng/flash_attention/a2a3_ascend_c/dsl.py) · [Ascend C source mapping](../../../../ops/eng/flash_attention/a2a3_ascend_c/TILEOP_SOURCE_MAPPING.md)

## First Find The Source Logical Tile

Before writing `T.task`, identify the source loop domain that creates real work. Typical signals:

- `blockIdx`, `GetBlockIdx()`, `multiCoreInnerIdx`, `splitFactorSize`.
- `s2LoopCount`, `kvLoop`, `tileIdx`, `mIdx`, `nIdx`, `kIdx`.
- `taskId`, `extraInfo`, ring buffer indices, ping-pong/triple-buffer slots.
- Calls like `SetExtraInfo(...)` that bind all offsets for one tile.

For FlashAttention-style source, a logical tile may be:

```text
(batch, head, q_block, kv_block)
```

The source `taskId` is often a pipeline time-step for this logical tile. It is not automatically a TileSim task, but it is usually the best count reference.

## Then Find Pipeline Stage Invocations

A logical tile can flow through multiple stages:

```text
BMM1(tile) -> Vec1(tile) -> BMM2(tile) -> Vec2(tile)
```

In source, these may appear as:

- `IterateBmm1(extraInfo[t])`
- `ProcessVec1(extraInfo[t])`
- `IterateBmm2(extraInfo[t])`
- `ProcessVec2(extraInfo[t])`

TileSim may model these as separate stage tasks:

| TileSim task | Source stage | Count basis |
|---|---|---|
| `bmm1_*` | BMM1/Matmul stage | logical tile count |
| `vec1_*` | softmax/update vector stage | logical tile count |
| `bmm2_*` | second Matmul stage | logical tile count |
| `vec2_*` | accumulation/output vector stage | logical tile count |

Compare the number of active stage invocations with the model's instances for the same tile domain. For a guarded instance, count the work on the branch that actually executes.

## Algorithmic-Stage Modeling Is Allowed

It is valid to model by algorithmic stages such as QK, Softmax, PV, Update when:

- The goal is early design-space exploration.
- The user is studying tiling/order/search rather than source-level profiling accuracy.
- Source pipeline details are unavailable or intentionally abstracted.
- The model clearly marks this as an algorithmic-stage approximation.

Constraint:

> When validating against Ascend C source/CAModel/msprof, any mismatch must be investigated by refining from algorithmic stages toward source logical tiles and stage invocations.

Do not claim source-faithful task count from an algorithmic-stage model unless the source loops prove equivalence.

## Variant Tasks

It is acceptable to split one source stage into multiple DSL task variants to avoid complex `if/else` inside one task:

```text
vec1_first + vec1_mid + vec1_last == all ProcessVec1 invocations
vec2_first + vec2_mid + vec2_last == all ProcessVec2 invocations
```

These variants are implementation specializations, not new algorithmic stages.

Always write a count formula. Example:

```text
logical_tile_count = B * H * q_tiles * kv_tiles
bmm1_count = logical_tile_count
vec1_count = first_count + mid_count + last_count = logical_tile_count
bmm2_count = logical_tile_count
vec2_count = first_count + mid_count + last_count = logical_tile_count
```

Handle degenerate cases explicitly. For example, if `kv_tiles == 1`, do not accidentally generate both `first` and `last` work for the same source tile unless the source does both.

## Drain/Fake/Empty Work

Many Ascend C kernels have software pipeline drain loops, fake pairs, or empty messages:

- They may issue waits or flags.
- They may occupy scalar/control time.
- They usually do not create new compute/memory tile work.

Record them separately:

| Source construct | TileSim representation |
|---|---|
| pipeline drain loop | scheduler/order/sync only, or ignored with note if no timing impact |
| fake pair / empty message | no compute TileOp; optional zero-cost sync token |
| ping-pong slot | `push(token=t, slot=s)` on a fixed-slot data pipe, or an explicit buffer index |
| triple buffer `extraInfo[3]` | in-flight pipeline metadata, not three task kinds |

## Required Task Table

Every source-faithful model must include a table like:

| TileSim task/variant | Source stage | Source lines | Core | Grid/index | Token | Input workspace | Output workspace | Expected count |
|---|---|---|---|---|---|---|---|---|
| `bmm1_qk` | `IterateBmm1` | file:line | AIC/MIX | `(b,h,qb,kb)` | tile token | Q,K GM | QK workspace | formula |
| `vec1_first/mid/last` | `ProcessVec1` | file:line | AIV | `(b,h,qb,kb)` | same tile token | QK workspace | P workspace/state | formula |

Validation fails if task counts cannot explain source loop counts, TileSim event counts, or CAModel instruction counts.

For a ring with N physical slots, trace at least N+1 tiles. Check the last read and the next write to the same slot, including all logical readers of paired tiles and the valid readers of the tail. Repeat with two CV groups and verify the storage and core placement against the [pipe modeling checklist](../../../guides/cv_pipe_modeling_guide.md#检查清单).
