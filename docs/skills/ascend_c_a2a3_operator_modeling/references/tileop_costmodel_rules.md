# TileOp Costmodel Rules For Ascend C A2/A3

## Mandatory Support Check

Before using a DSL TileOp, verify that the backend has a matching costmodel for the selected architecture and costmodel suite.

Required information:

- DSL op name and attrs.
- TileOp category: compute, copy, sync, scalar, ASC MicroAPI, placeholder.
- Pipeline: AIC MTE1/MTE2/MTE3/FIXPIPE/CUBE or AIV MTE2/MTE3/VEC.
- Dtype, shape, mem loc, transpose/layout, repeat or tile size.
- Backend suite and fallback suite.
- Whether the costmodel is real, placeholder, or unsupported.

If unsupported, stop and report:

```text
Unsupported TileOp:
  op: <dsl/costmodel op>
  pipeline: <pipeline>
  arch: <tilesim_arch>
  suite: <suite>
  source API: <Ascend C API or MicroAPI>
  missing evidence: <source lowering / microbench curve / registry entry>

Suggested fix:
  1. Trace Ascend C API to CCE/MicroAPI implementation.
  2. If it maps to existing TileOps, rewrite DSL/costmodel mapping.
  3. Otherwise implement a new reusable TileOp costmodel.
  4. Add architecture YAML/micro-benchmark parameters.
  5. Exercise the registered handler with a representative TileOp request.
```

Do not use mock latency in production `OperatorResult`.

## High-Level API Lowering

Ascend C high-level APIs may lower to multiple CCE/MicroAPI instructions. Examples:

- `SoftmaxFlashV2` can include scale, reduce max, subtract, exp, reduce sum, online max/sum update, cast, and copy.
- `ReduceSum/ReduceMax` may lower through block/whole reduce helpers to CCE instructions such as grouped reduce and final reduce.
- `Matmul` API may hide GM/L1/L0A/L0B staging, MMAD, and FIXPIPE behavior.

Rules:

- Do not map a high-level API to one arbitrary primitive unless source or microbenchmark proves it.
- A reusable Ascend C MicroAPI TileOp may contain multiple lower-level steps, but only within one pipeline type.
- Split cross-pipeline behavior into multiple TileOps/events.
- Keep Matmul special: it may need a dedicated lowering/costmodel path rather than generic ASC MicroAPI.

## Costmodel Suite Resolution

Use the current TileSim suite selection:

1. Look up the TileOp in the requested suite.
2. If missing, look up the fallback suite.
3. If still missing, look for a `DEFAULT_TILEOP`-level fallback only when one is explicitly registered for that op category.
4. If not found, raise an error.

Avoid adding extra strict/override modes unless the user explicitly asks. Prefer explicit config files and enum-backed arch/suite selection.

## When To Add A New TileOp Costmodel

Add or revise a TileOp costmodel when:

- The source API has a reusable CCE/MicroAPI sequence not covered by existing TileOps.
- CAModel/msprof L3 instruction count matches, L4 data volume matches, but L5 per-pipeline time is consistently wrong.
- The mismatch appears across multiple operators or micro-benchmark cases.
- Existing placeholder coverage prevents meaningful validation.

Use the companion skill `tileop_costmodel_from_microbench` for the detailed costmodel workflow.

## Documentation Updates

When adding/changing TileOps:

- Check the selected handler and its status for the target architecture and suite. [TileOp registry](../../../costmodel/tileop_costmodel_registry.md)
- Record unsupported intrinsic/dtype/arch combinations.
- Add source snippets or source line references.
- Add tests covering registry lookup and one smoke E2E use.
