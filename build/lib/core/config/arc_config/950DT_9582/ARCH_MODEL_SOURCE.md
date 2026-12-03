# 950DT_9582

Copied from 950PR_9579. Hardware topology/capacity uses installed CANN 9.1.0
`platform_config/Ascend950DT_9582.ini`: 32 AIC, 64 AIV, nominal 1650 MHz,
96 GiB GM and 128 MiB L2. Local memory sizes and Cube/Vector assumptions
match the PR profile; UB specification is not usable kernel capacity.

CAModel cross-check (installed CANN 9.1.0): no dedicated DT_9582 model was found.
The shared `x86_64-linux/simulator/dav_3510/lib/1982_cloud_config.toml`
agrees on L1=512 KiB, L0A/L0B=64 KiB and L0C=256 KiB. Its UB=256 KiB and
L2 geometry (24 × 16384 × 512 B = 192 MiB) differ from the SKU platform
specification; its 1 AIC / 2 AIV settings are not chip topology. Therefore
these shared defaults do not override DT_9582 capacities or core counts.
The installed `Ascend950pr_9599_model.toml` targets another SKU and is not
a DT_9582 source. Nominal frequency remains from the DT_9582 platform INI;
The original capacity review did not calibrate Cube or Vector timing.

Bandwidth is a user-requested extrapolation, not DT hardware measurement:
- GM->UB, GM->L1 (all instructions), UB->GM and L2->GM: entire per-core
  bandwidth curve multiplied by 2.5. Bandwidth coefficients multiply by 2.5,
  time coefficients divide by 2.5; byte thresholds and dimensionless exponents
  are unchanged. No extra runtime scaling is applied.
- Other paths retain PR per-core curves and parameters at measured core counts.
- For additional DT counts, tables hold the highest measured per-core parameter
  set through 32 AIC / 64 AIV; the last HIT core group extends through 64.
  This is an unvalidated extrapolation, not new samples. Shared-channel total
  bandwidth may therefore be optimistic. Existing PR odd-core interpolation remains.
- L2->GM retains the PR profile's historical L0C->GM reuse calibration naming;
  it is scaled because GM is an endpoint, as requested.

Select with `load_arch_config("950DT_9582")`. Cube MAD timing uses the calibration
below. The legacy Vector fallback is inherited.

Current-branch integration (2026-09-20): add L0C->GM as an alias of
the supplied L2->GM curve for existing FIXPIPE path naming. Copy the PR
l2_model_sdcm parameters (223232 KiB effective capacity, 24-way) for
controlled comparison; these borrowed parameters are not DT calibration.

## Cube calibration

Cube MAD calibration on 2026-11-11 uses CANN 9.1.0
`msprof op simulator` with the exact SKU target and shared `dav_3510` runtime.
For each of 9579, 9599 and 9582, all 7,216 MMAD/MMAD_MX instruction
durations match `a5_mmad_v2` exactly. The 17 input-type cases include ordinary
FP32/FP16/BF16/INT8/HiF8/FP8 and MXFP8/MXFP4 pairs. The fit is
`25 + min(ceil(M/16), ceil(N/16)) * max(ceil(M/16), ceil(N/16), 3) * q`.
Full FP32 uses q=K; FP16/BF16 use ceil(K/16); ordinary 8-bit uses ceil(K/32).
MMAD_MX first rounds K up to 64, then divides by 32 (8-bit) or 64 (4-bit).
The hardware API uses `VInst.MAD_MX`, logical K and the actual compute
precision (`DType.FP4` or `DType.FP8`); FP4 storage is half a byte per element.
Instruction K alignment and dtype timing granules are declared in YAML.
Samples initialize L0C, disable GEMV and have no bias. HF32 preserves each
target's unvalidated approximation through timing parameters.
TileOp/frontend MX representation and cross-MAD issue overlap require
separate integration; accumulation, bias and GEMV require validation.
The shared Cube API also serves GEMM, convolution
and theoretical tile estimates, so those callers receive the updated single
MAD completion cost.
