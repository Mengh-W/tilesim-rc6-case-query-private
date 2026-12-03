---
name: ascend_c_a2a3_operator_modeling
description: Build and validate TileSim engineering models from Ascend C A2/A3 operator source. Use when translating arch22/v220/Ascend 910B-style Ascend C kernels into TileSim DSL/TS-MIR tasks, mapping 1AIC+2AIV CV groups, modeling push/pop workspace dependencies, checking TileOp costmodel support, collecting msprof/CAModel artifacts, or debugging accuracy against Ascend C A2/A3 source.
---

# Ascend C A2/A3 Operator Modeling

Use this skill to build a source-faithful TileSim engineering model from Ascend C **A2/A3** source and validate it with TileSim traces, msprof, or CAModel artifacts.

Scope:

- Target: Ascend C A2/A3 / 910B-style kernels, typically source arch tags such as `arch22`, `v220`, or `dav_c220`.
- Resource pattern: usually CV group style modeling with 1 AIC + 2 AIV lanes.
- Non-target: A5/Ascend 950/arch35 VF modeling. Use a VF/A5-specific skill or guide for those kernels.

The objective is not only to write DSL. The objective is a closed loop:

```text
Confirm case and architecture
  -> Read host tiling and kernel source
  -> Identify logical tiles, stages, core mapping, and sync
  -> Write TileSim DSL + wrapper
  -> Verify TileOp costmodel support
  -> Generate TileSim traces
  -> Compare against msprof/CAModel in L0-L6 order
  -> Classify and fix the first real mismatch
```

## Core Rules

1. Case consistency is mandatory. Do not make accuracy claims until Ascend C source case, TileSim case, and profiling/CAModel case are confirmed to be the same shape, dtype, branch, tiling, architecture, and core launch.
2. Normalize architecture names before reading source. Record product name, source arch tag, and TileSim arch enum/config. This skill is for A2/A3-style Ascend C; do not use A5/arch35/VF code to explain A2/A3/arch22 kernels.
3. Derive task boundaries and grid extents from source logical tiles, stage invocations and handoffs. Compare the resulting subtask instance counts with the kernel's work for the same tiling. [Task and grid](../../reference/dsl_api_reference.md#task-与-grid)
4. Modeling by algorithmic stages is allowed for design-space exploration and coarse tuning. For source-accuracy validation, mark this explicitly and refine toward source logical tiles/stages when mismatch appears.
5. Match each source handoff to a logical token and the storage its readers access. Model traffic with explicit copies or a TileOp that accounts for the transfer. [Channel and token semantics](../../reference/dsl_api_reference.md#跨-task-通道)
6. Before using any DSL TileOp, confirm backend costmodel support. If unsupported, fail loudly and tell the user which TileOp/MicroAPI costmodel must be implemented; never silently substitute mock latency.
7. Do not tune a TileOp to one full operator case. If timing is wrong after L0-L5 match, use source decomposition and micro-benchmarks to improve the reusable TileOp/costmodel.

## Workflow

### 1. Establish Facts

Collect:

- TileSim repo path and current branch/commit.
- Ascend C source repo path, branch/commit, and target files.
- Operator name, target branch/tiling key, shape, dtype, layout, optional inputs/outputs.
- Architecture tuple: product name, source arch tag, TileSim arch enum/config.
- Profiling source: none, existing artifact, SSH server, CANN Lab, `msprof op`, or `msprof op simulator`.
- Expected deliverables: DSL model only, E2E TileSim run, Chrome trace, CAModel comparison, or accuracy report.

Read [architecture_and_environment.md](references/architecture_and_environment.md) for architecture naming and artifact-source rules.

### 2. Read Ascend C Source

Start from public op contract and host tiling, then reach the target kernel:

1. API/infer-shape and dtype/layout constraints.
2. Host tiling guard, tiling key, blockDim, workspace, and tile sizes.
3. Kernel entry dispatch and target arch implementation.
4. Kernel loops, logical tile indices, AIC/AIV/MIX branches, queues, workspace, `SetFlag`/`WaitFlag`, and high-level APIs.
5. MicroAPI/CCE lowering for high-level vector/copy/reduce/softmax APIs when costmodel precision matters.

Read [task_modeling.md](references/task_modeling.md) before deciding `T.task` boundaries.

### 3. Build The TileSim Model

Implement:

- DSL kernel under the appropriate `ops/eng/...` operator directory.
- EngineeringOperator wrapper with input normalization, branch validation, dynamic symbols, backend profile, and core mapping.
- Explicit `T.copy` for memory movement.
- `T.QueuePipe`/`T.BroadcastPipe` plus `push/pop` for cross-task dependency tokens.
- Source-backed TileOps only.

Read [dsl_modeling_rules.md](references/dsl_modeling_rules.md) for coding rules and [tileop_costmodel_rules.md](references/tileop_costmodel_rules.md) before adding or using TileOps.

### 4. Validate Locally First

Before profiling comparison:

- Run the operator through `EngineeringOperator.run()`.
- Export machine trace and Chrome trace when useful.
- Check task counts, active core mapping, CV group/lane binding, pipe topology, and local DAG acyclicity.
- Check instruction counts and memory bytes from TileSim summaries.

Read [validation_workflow.md](references/validation_workflow.md) for the L0-L6 validation order.

### 5. Compare With msprof/CAModel

Use existing artifacts if supplied. If collection is required, select an environment profile instead of assuming a fixed server.

Do not confuse:

- `msprof op`: hardware profiling.
- `msprof op simulator`: CAModel/simulator profiling.
- `visualize_data.bin` alone: not sufficient proof of CAModel success.
- `trace.json`: usually required for event-level CAModel comparison.

Preserve raw artifacts and compare from raw CSV/JSON/bin-derived summaries, not from second-hand summaries only.

### 6. Classify Mismatches

When a mismatch appears, classify it as one of:

- Case/architecture/profiling mismatch.
- DSL/source dataflow mismatch.
- Task count/core mapping/tiling mismatch.
- Dependency or eval scheduler bug.
- TileOp lowering mismatch.
- TileOp costmodel or microarchitecture curve mismatch.
- Unsupported communication, atomic, cross-card, or source detail.

Fix the earliest failed layer first. Do not patch total latency while instruction count, data volume, dependency, or core count is still wrong.

## Required Output For A Modeling Task

Produce or update a modeling note with:

- Source files and line ranges inspected.
- Architecture tuple and profiling source.
- Branch/tiling contract.
- Task/stage table with source logical tile count.
- Pipe/workspace table.
- Backend support status for each TileOp used by this operator on the target architecture.
- TileSim run command and trace paths.
- L0-L6 validation status.
- Known gaps and next fixes.
