# A5 MatMulV3 modeling scope

This model covers the supplied rank-2 `MatMulV3` cases under the explicit
contract BF16/BF16 -> BF16, ND/ND, `transpose_x1=false`,
`transpose_x2=true`, and no bias.  The second public shape is therefore
`[N, K]`, while the logical result is `[M, N]`.

## Source routing

The [950PR_9599 MatMul tiling reference](matmul_tiling_950pr_9599.md) describes the Ascend C strategies across input types.

The source baseline is `ops-nn` commit
`896567f7501fac91387bcbfac6f87a66e1ad09da`.  The Arch35 host strategy order is `K_EQUAL_ZERO`, FP32 `TO_MUL`, FP32
`TO_MULTI_MUL`, `BASIC_STREAM_K`, then `BASIC_ASWT`.  For BF16, only the last
two apply.  The replay implements the Stream-K threshold/core-occupancy gate,
the ASWT base-block rebalance, L1 step-K selection, A/B L1 full-load gates, and
the Arch35 L0C-to-output predicate from:

- `ops-nn/matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_strategy.h`
- `matmul_v3_basic_streamk_tiling.cpp`
- `matmul_v3_asw_tiling.cpp`
- `matmul_v3_basic_aswt_tiling.cpp`
- `matmul_v3_tiling_helper.cpp`

Kernel routing is checked against
`ops-nn/matmul/mat_mul_v3/op_kernel/arch35/mat_mul_v3.cpp`.  The modeled
pipeline emits GM-to-L1 ND2NZ copies, dav_c310 standard 2D L1-to-L0 matrix
loads, BF16 cube MAD, and BF16 fixpipe output.  `ASCEND_C_API` is the primary
cost-model suite; the validation requires zero fallbacks and placeholders.

## Evidence and limitations

- Structural: host priority, tiling predicates, base blocks, full-load labels,
  split-K count, memory levels, transpose semantics, and primitive ordering.
- Costed: GM/L1/L0 transfers, BF16 MAD, and L0C output using the checked-in A5
  performance tables.
- Approximate: tail tiles execute their aligned source tile size, matching
  padded cube work but not every source tail-splitting optimization.
- Stream-K: split cube work is represented.  FP32 workspace staging and the
  final AIV workspace reduction are currently unpriced and disclosed in
  `branch_summary`; the missing work is a downward bias, although other
  conservative tile costs can still dominate the net error.
- Full-load: the source branch is selected and reported, but cross-round L1
  residency is not represented by a cache shortcut; repeated per-tile loads
  make those comparisons conservative.

No measured latency, fixed empirical correction, or shape-specific fit enters
the branch or cost calculation.
