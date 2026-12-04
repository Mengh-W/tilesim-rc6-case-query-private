---
name: tileop_costmodel_from_microbench
description: Build or revise TileSim TileOp costmodels from Ascend C/CANN source, CCE intrinsic decomposition, and 910B micro-benchmark results. Use when adding ASCEND_C_API/plain TileOp costmodels, refreshing vec/cube/bandwidth YAML parameters, or debugging TileOp timing accuracy without per-operator overfitting.
---

# TileOp Costmodel From Micro-benchmark

Use measured cycles, case parameters and source intrinsics to fit or revise reusable TileOp parameters. For a new API lowering or handler, see [building an Ascend C API costmodel](../ascend_c_api_tileop_costmodel/SKILL.md). To collect a matching device baseline, see [NPU validation](../validate_ascend_c_api_costmodel/SKILL.md).

Use this skill when a TileSim TileOp or `ASCEND_C_API` costmodel must be made source-faithful and backed by micro-benchmark data. The goal is reusable TileOp-level modeling, not single-operator fitting.

## Core Rule

Never tune a TileOp by matching one full operator case. Work in this order:

1. Identify the real source path and CCE intrinsic sequence.
2. Verify instruction count and repeat/data size against CAModel or msprof raw data.
3. Fit or refresh the microarchitecture curve from micro-benchmark data.
4. Update TileSim YAML/costmodel.
5. Re-run operator validation only as an integration check.

## Inputs To Gather

- TileSim source: current repository root, or `$TILESIM_ROOT` when running from another directory.
- Source implementation: Ascend C / TileLang / PyPTO source path for the target operator or API.
- CCE/MicroAPI source snippets from installed CANN headers or previously collected source mapping docs.
- Micro-benchmark raw data and fit reports, usually under:
  `$MICRO_BENCH_ROOT/bandwidth_microbench_910b3/output/`.
- Raw validation artifacts for integration, for example:
  `output/accuracy/fa_ascendc_raw_msprof/`.

## Workflow

### 1. Source Decomposition

For each high-level API, find the real CCE path:

- Start from operator DSL/source call.
- Follow Ascend C helper templates until reaching CCE-like intrinsic calls such as `BlockReduceSum`, `WholeReduceMax`, `Brcb`, `Copy`, `Add`, `Exp`, `DataCopy`, `Fixpipe`.
- Record branch predicates such as `srcK == 512`, `srcK == 1024`, dtype, mask mode, repeat count, and whether the API stays within one pipeline.

TileOp rule:

- One TileOp costmodel may contain multiple low-level instructions, but only for one pipeline type.
- Split cross-pipeline behavior into multiple TileOps/events.
- Do not pass frontend-only semantic labels to the backend just to choose a special costmodel. Prefer shape/dtype/mem/pipeline-derived decisions.

### 2. Micro-benchmark Fit

For vector intrinsic fits, prefer `vec_report.md` for final fitted parameters and inspect `vec_pred.csv/results_vec*.jsonl` for raw sanity checks.

Important pitfalls:

- A report summary can be internally inconsistent. Cross-check at least one small and one large repeat against raw CSV.
- If a fitted row excludes outliers, `vec_pred.csv` may still list those excluded points. Do not blindly recompute a global fit without checking the `excluded` column.
- `VCOPY` on 910B3 is not linear. Model it from measured repeat anchor points plus tail extrapolation; do not use a constant `cycles_per_beat`.
- `VSUBS` and `VDIVS` are not native 910B3 CCE intrinsics; use `VADDS` with negative scalar and `VMULS` with reciprocal scalar.
- `VTRANS` is 16-bit only on 910B3; `VTRANS/FP32` must be marked unsupported instead of silently falling back to old 910B1 CSV.

### 3. Update TileSim

Common files:

- Vector predictor models: `core/arch/performance/vector.py`.
- 910B3 vector parameters: `core/config/arc_config/910B3/vec_910B3.yaml`.
- Ascend C API CCE sequence helpers:
  `core/backend/tile_op_costmodel/ascend_c_api/`. Common vector paths belong in
  `vector_ops.py` and reusable softmax sequence builders in `softmax_steps.py`;
  do not create a separate `ascend_c_micro_api` suite or directory.
- Plain fallback vector mapping:
  `core/backend/tile_op_costmodel/plain_ops/vec_op.py`.
- To look up the registered handler for an architecture and suite, see the [TileOp registry](../../costmodel/tileop_costmodel_registry.md).

Recommended implementation patterns:

- Use `linear_repeat_v1` for stable linear repeat curves.
- Use `exp_fill_v1` for cast fill curves.
- Use a measured point/interpolation model when the intrinsic has non-linear or discontinuous repeat behavior.
- Add `unsupported_intrinsics` in the YAML when an intrinsic/dtype is known unsupported by the target architecture.
- Keep lowered CCE/VInst instructions in `TileOpLatency.cce_list`; diagnostic values such as `raw_cycles` and adjusted cycles stay in trace metadata and must not be used as DSL semantics.

### 4. Validate In Layers

Run unit tests first:

```bash
PYTHONPATH=. .venv/bin/pytest \
  tests/ut/core/arch/test_910b3_performance.py \
  tests/ut/core/backend/tile_op_costmodel/test_ascend_c_api.py \
  -q
```

Then run the relevant operator integration validation. For FlashAttentionAscendC raw msprof:

```bash
PYTHONPATH=. .venv/bin/python \
  output/accuracy/fa_ascendc_raw_msprof/scripts/refresh_tilesim_precision_from_raw.py
```

Inspect:

- `output/accuracy/fa_ascendc_raw_msprof/derived/pipe_from_raw.csv`
- `output/accuracy/fa_ascendc_raw_msprof/derived/instruction_count_from_raw.csv`
- `output/accuracy/fa_ascendc_raw_msprof/derived/data_transfer_from_raw.csv`
- `output/accuracy/fa_ascendc_raw_msprof/derived/e2e_from_raw.csv`

For VEC pipeline validation, prefer per-active-lane p50/max ratios over raw mean when msprof rows include uneven tails or partial active lanes.

### 5. Acceptance

A change is acceptable only when:

- The low-level instruction sequence is source-backed.
- Required intrinsics have architecture-specific micro-benchmark curves or are explicitly marked unsupported.
- No operator-specific magic coefficient is introduced without micro-benchmark evidence.
- Unit tests pass.
- Integration report explains remaining gaps by category: DSL/source mismatch, backend model gap, or TileSim/eval bug.
