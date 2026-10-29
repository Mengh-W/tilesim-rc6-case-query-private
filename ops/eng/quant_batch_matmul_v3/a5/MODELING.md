# QuantBatchMatmulV3 A5 model

## Source baseline

- TileSim: `dev_zsh/asc_api` at `ee663183ee7ae7f77b4dbb2f7f60cf0f9d9f50e1`
- CANN operator source: `ops-nn`, `master` at
  `896567f7501fac91387bcbfac6f87a66e1ad09da`
- Operator root: `matmul/quant_batch_matmul_v3`
- Public API source: `ascend_c_api_lib`, `a5_vf` at
  `ffe2e6e57e6615fa5e2c9caf36ff6257853d1241`, dav_c310 `LoadData` implementation

The host predicate and tiling replay come from
`op_host/op_tiling/arch35/quant_batch_matmul_v3_tiling_util.h` and
`adaptive_sliding_window_mx_basic_api_tiling.cpp`.  The kernel sequence comes
from `op_kernel/arch35/qbmm_mx_basic_api_cmct.h` and its CMCT block helpers.
The two-leaf MX load lowering is grounded in
`source_api/basic_core/LoadData.generic.hpp` and
`cann_api/basic_api/impl/dav_c310/kernel_operator_mm_impl.h`.

## Supported branch

This model covers the Arch35 rank-2 MXFP4 branch used by the supplied cases:

- `x1: [M, K]`, `FLOAT4_E2M1`, `transpose_x1=false`
- `x2: [N, K]`, `FLOAT4_E2M1`, `transpose_x2=true`
- `scale: [N, ceil(K/64), 2]`, `FLOAT8_E8M0`
- `pertoken_scale: [M, ceil(K/64), 2]`, `FLOAT8_E8M0`
- no offset, no bias, `y: [M, N]` in FP32

Other QuantBatchMatmulV3 modes are rejected explicitly.

## Source-to-model mapping

| Source decision/API | Model representation | Evidence status |
| --- | --- | --- |
| `IsMxBasicApiCapable`: both inputs FP4 and MX per-group | strict input predicate | structural |
| `BaseBlockCalculator(DEFAULT)` | 256x256x256 default; false/true under-utilization split replay | structural |
| `L1TilingDataCalculator` | depth/step-K replay, max step-K 4, scale window replay | structural |
| `DataCopy` ND2NZ for packed A/B | `T.compute.data_copy(overload="nd2nz")` | structural |
| E8M0-pair reinterpret + Dn2Nz for scales | FP16 physical-pair proxy plus `overload="dn2nz"` | structural |
| MX `LoadData` | packed S4 leaf plus MX scale leaf | structural bandwidth |
| `Mmad` | FP8 tensor with packed K/2; this preserves FP4 K/64 cube fractals | structural |
| `DataCopyCO12Dst` with NZ2ND and NoQuant | `overload="co12dst"` to FP32 GM | structural |

The model selects `ASCEND_C_API`.  The current host strategy chooses BASIC or
BLAZE from the installed `asc-devkit` version; this implementation models the
CMCT BASIC branch (`QbmmMxBasicApiKernel`).  A devkit >= 9.1 can select the
Tensor-API/BLAZE kernel instead and is outside this branch's validation claim.

No hardware-derived fit coefficient or shape-specific correction is used.

## Validation boundary

The MX S4/MX LoadData leaves are source-exact, but `950PR_9599` currently has no
MX-specific MTE1 timing curve.  They therefore use the configured generic
L1-to-L0 structural bandwidth paths.  The DSL also serializes reuse of its
named L1/L0 tensors more conservatively than the source's four-buffer L1 and
ping-pong L0 event choreography.  Hardware comparisons must consequently be
reported as uncalibrated structural validation, not hardware-accurate timing.
