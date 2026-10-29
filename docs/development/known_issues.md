# TileSim Known Issues

This document records known modeling gaps that are intentionally left in the codebase during migration.

## TOPK TileOp CostModel Is Approximate

- Status: open
- Area: TileOp CostModel / DSL migration
- Affected op: `moe_gating_topk`
- Code path:
  - `core/backend/tile_op_costmodel/plain_ops/vec_op.py::plain_topk`
  - `core/frontend/ir/mir/op_defs.py::ts.topk`
  - `ops/eng/<op>/a2a3/dsl.py::moe_gating_topk_l0_v2`

`TileOpCode.TOPK` is registered in the legacy plain costmodel and currently uses a simplified bitonic-sort-style migration model. It is no longer a zero-latency placeholder, but it still must not be treated as an accuracy-validated TileOp until it is checked against instruction count, data amount, and component time.

Required follow-up:

- Validate the TopK model against instruction count, data amount, and component time.
- Add shape/K-aware modeling if partial TopK behavior differs materially from full-sort behavior.
