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
Cube/Vector timing assumptions remain inherited, not CAModel-verified.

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

Select with `load_arch_config("950DT_9582")`. Cube timings and legacy Vector
fallback are inherited, not calibrated DT results. The source PR config is unchanged.

Current-branch integration (2026-09-20): add L0C->GM as an alias of
the supplied L2->GM curve for existing FIXPIPE path naming. Copy the PR
l2_model_sdcm parameters (223232 KiB effective capacity, 24-way) for
controlled comparison; these borrowed parameters are not DT calibration.
