# 910B3 Microarchitecture Model Source

This directory keeps the TileSim runtime configuration derived from the
Ascend 910B3 bare-CCE micro-benchmark project.

Source project:

`/Users/wangxingkai/CLionProjects/micro-benchmark/ascend_a2a3_microbench`

Source summary:

`/Users/wangxingkai/CLionProjects/micro-benchmark/ascend_a2a3_microbench/output/reports/ALL_DATA_REVIEW.md`

Runtime files:

- `910B3.yaml`: hardware facts, topology, clocks, and config references.
- `bandwidth_910B3.yaml`: copy/load/fixpipe bandwidth paths fitted from `output/params/bandwidth_percore_params.json`.
- `cube_910B3.yaml`: MMAD periodic-tail pipeline model. The latest benchmark exposes extra `group_len`/barrier/API-mode dimensions; those are not yet represented in this runtime profile.
- `vec_910B3.yaml`: vector repeat models fitted from `output/params/vec_params.yaml`; `VCOPY` keeps the curated piecewise-repeat model because the latest linear `vcopy` fit is explicitly invalid.

Notes:

- `vec_intrinsics` and `vec_no_bank_conflict_intrinsics` in `910B3.yaml` are fallback tables for instructions not covered by the current 910B3 vector micro-benchmark.
- The performance functions live under `core/arch/performance`; TileOp costmodels should call those functions and should not interpret fitted parameters directly.
- Raw benchmark data and plot/report artifacts stay in the micro-benchmark project, not in the TileSim runtime package.
