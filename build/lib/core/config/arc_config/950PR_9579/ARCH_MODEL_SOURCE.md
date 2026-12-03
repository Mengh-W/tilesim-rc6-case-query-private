# Ascend950PR_9579

## Hardware source

The main YAML uses the installed CANN 9.1.0 SKU-specific file, inspected on
2026-09-16:

`/usr/local/Ascend/cann-9.1.0/x86_64-linux/data/platform_config/Ascend950PR_9579.ini`

SHA-256: `3e43b99677f0ece8a4128f0f9bc12214aba8f71a437e510f215141f41bebe385`.
`/usr/local/Ascend/ascend-toolkit/latest` resolves to that CANN installation.
The INI identifies `SoC_version=Ascend950PR_9579`, `NpuArch=3510`,
`AIC_version=AIC-C-310`, and split Cube/Vector cores. Generic 950PR/9599
simulator defaults are not used for these specifications.

| YAML field | INI section/key | Value after loading |
| --- | --- | --- |
| `core_config.cube_core_num` | SoCInfo/cube_core_cnt | 28 AIC |
| `core_config.vec_core_num` | SoCInfo/vector_core_cnt | 56 AIV |
| `clock_freq` | AICoreSpec/cube_freq | 1650 MHz |
| `aiv_clock_freq` | VectorCoreSpec/vec_freq | 1650 MHz |
| `local_mem.L1` | AICoreSpec/l1_size | 524288 B |
| `local_mem.UB` | AICoreSpec/ub_size; VectorCoreSpec/ub_size | 253952 B (248 KiB) |
| `local_mem.L0A` | AICoreSpec/l0_a_size | 65536 B |
| `local_mem.L0B` | AICoreSpec/l0_b_size | 65536 B |
| `local_mem.L0C` | AICoreSpec/l0_c_size | 262144 B |
| `share_mem.L2` | SoCInfo/l2_size | 134217728 B (128 MiB) |
| `share_mem.GM` | SoCInfo/memory_size | 137438953472 B (128 GiB) |
| `vec_config.vec_size_single_repeat` | VectorCoreSpec/vector_reg_width | 256 B |

YAML memory values are KiB (1024 B). Clock values are nominal platform
frequencies, not observations of the current running frequency. GM is total
configured capacity, not free or allocatable memory. Earlier benchmark runtime
queries reported 216 KiB usable UB; this main YAML intentionally records the
CANN INI's 248 KiB specification. It must not be used as proof that a kernel
can allocate all 248 KiB. `cv_bind: true` maps split 28:56 topology to TileSim's
existing binding abstraction; it is not a literal CANN boolean.

## Performance scope

- `performance_950PR_9579.yaml` contains real-hardware COPY-window bandwidth
  calibration; domains and limitations are below. Unconfigured transfer paths
  have no added simulator fallback.
- `cube_950PR_9579.yaml` uses CANN MKN geometry: Default for FP16/BF16,
  DT_FLOAT8_E4M3FN for FP8, DT_INT8 for INT8 and DT_FLOAT for FP32.
  The existing HF32-to-FP32 geometry mapping is retained. The compatibility
  `cube_throughput: [16, 32, 16]` encodes K in bytes, not compute throughput.
  FP8/FP16/BF16/INT8/FP32 timing uses the CAModel fit described below.
- Vector register width comes from CANN; the correspondence to every
  instruction's repeat is unvalidated. The existing A5 fallback
  `../910B1/vec_cycle_910B1.csv` supplies legacy A2/A3 timing, not calibrated
  A5 vector performance. Launch overhead is unspecified.

## Selection

```python
from core.arch import ArchName, BuiltinHardwareTarget, load_arch_config

target = BuiltinHardwareTarget(ArchName.N950PR_9579)  # 28 AIC / 56 AIV
config = load_arch_config("950PR_9579")
```

The PyTorch example CLI also accepts `--arch 950PR_9579`. Existing architecture
defaults remain unchanged. TileOp dispatch classifies this SKU as A5.

## Current bandwidth calibration

UB→GM was fully remeasured on 2026-10-27: 101 sizes (128–212992 B) × 29
core counts (1 and even 2–56), forced and verified 2 MiB pages, using the v9
COPY common completion window and five-formal median. Both plateau and
small-copy parameters were calibrated from the full grid. See
[full measurement contract](UB_GM_FULL_REMEASURE_20261027.md).
The preceding 32 KiB-only calibration is historical. All other paths retain
their earlier calibration; old UB→GM quality figures below are historical.

D is physical bytes/core (`burst * burst_len`), N is active cores. Per-core
bandwidth b is decimal GB/s; runtime returns aggregate N*b converted to B/us.
COPY windows include loop/parameter issue, completion waits and startup skew;
initialization/readback outside the region are excluded. These are repeated-copy
throughput curves, not isolated instruction latency or hardware specifications.
HIT means same-address reuse, not a measured 100% cache hit rate. STORE bypass
uses cache_ctl=4; write-event hit ratios do not measure cache residency.

Each of the four UB/GM paths declares its formula once in `model` and stores
its fitted coefficients in `per_core` or `core_groups`. Single-instruction
UB/GM paths use these parameters for explicit instruction requests as well.
Instruction maps remain where variants differ (GM/L2→L1 and normal/MX L1→L0).
GM→UB HIT uses the L2→UB path and shares two parameter sets across N=1–2 and N=3–56.
The other paths use per-count parameters. GM→UB MISS covers N=1 and
2,4,…,56; UB→GM streaming write covers N=1 and even 2..56; odd counts interpolate; unseen odd N interpolate bandwidth. HIT covers every N=1..56.
All four cover D=128..212992 B. Outside-domain extrapolation is unvalidated.

| Scenario / TileSim path | Formula | Size-CV MAPE | Size-CV P95 |
|---|---|---:|---:|
| GM→UB MISS / GM->UB | capped | 3.611% | 4.403% |
| GM→UB HIT / L2->UB | capped | 1.777% | 7.045% |
| UB→GM HIT / UB->L2 | gated | 4.394% | 16.828% |
| UB→GM MISS / UB->GM (historical fit before 2026-10-26) | linear plateau | 4.535% | 9.084% |

UB→GM MISS uses b=min(D/t0,B), rising linearly to a constant plateau at D=t0*B. Two parameters per measured N, no quantization or tail term. Simplified at user request; size-CV maximum error is 255.13%, all outliers retained. Its artifacts are `micro-benchmark/ascend_a5_microbench/output/hardware/fit_simple_store_20260920/`; latest plot is `result_html/bandwidth_950pr_9579_v6.html`.

Capped: b=min(D/[t0+A*(1-exp(-D/s))+D/B], C).
Gated: b=D/[q*ceil(D/q)/B+(t0+A*(1-exp(-D/s)))/(1+(D/k)^p)].
Here C is a **per-core** ceiling; q=128 B is the sampling grid, not a proven
hardware quantum. Parameters and exact formula identifiers are in YAML.

All points/flags are retained, using soft-L1 log residuals. Five whole-size
folds select one formula for each entire path; simpler forms are preferred
within 0.25 percentage points of best CV MAPE. This is selection CV, not an
independent blind test. Large residuals remain (especially isolated GM→UB MISS
slow points); P95 is not an all-point accuracy guarantee. For the grouped HIT
fit, each held-out size is excluded across both groups and all core counts.
GM→UB MISS COPY timestamps are from auxiliary host-visible msprof-op replay;
PMU cache observations need not be from the same execution. Do not subtract
its COPY time from profiler kernel time as a phase decomposition.

Latest source/outputs relative to workspace root:
- Input: `result_html/bandwidth_950pr_9579_v3.html` (same measured points as v2).
- Plot: `result_html/bandwidth_950pr_9579_v4.html`.
- Parameters, predictions, candidate comparisons, quality, scripts, previous
  config and validation: `micro-benchmark/ascend_a5_microbench/output/hardware/fit_uniform_three_routes_20260920/`.
- Initial per-count candidate fits: `micro-benchmark/ascend_a5_microbench/output/hardware/fit_v2_three_routes_20260920/`.

Other calibrated paths remain unchanged:

| Paths | Calibration and limits | Artifact under micro-benchmark/ascend_a5_microbench/output/hardware/ |
|---|---|---|
| GM->L1 (Align/ND2NZ/DN2NZ) | Streaming COPY windows; N=1/even..28; per-N latency tables; instruction selector required for conversions | 20260917_gml1_stream_l2bypass_reused_input/fits/percore_copy_window_20260917T172050Z/ |
| L2->L1 | Same-address HIT proxy; Align quantized, ND2NZ/DN2NZ gated; N=1/even..28 | 20260915_four_route_supplement/fits/20260915T205157Z/; 20260915_dual_routes/all_routes/gml1_hit_fit_20260917T184635Z/ |
| UB->UB, L1->L0A/B normal/transpose | Continuous COPY windows; shared saturation fits | 20260915_dual_routes/fits/ |
| UB->L1, L1->L0A/B MX | Small-size supplements; MX shared scales, D=32..1024 B in 32 B steps, explicit instruction selector | 20260915_ub_l1_small_supplement/; 20260915_four_route_supplement/fits/shared_mx_20260916T093209Z/ |
| L0C->L1 | Initialized L0C; continuous COPY window | 20260915_dual_routes/fast_host_continuous/ |
| L0C->UB | FP32 NZ→ND,m=16; short-linear/quantized completion, N-independent; arbitrary sub-KiB geometry unvalidated | 20260916_l0c_ub_sawtooth/fits/20260916T095518Z/ |
| L2->GM (historical L0C→GM reuse calibration) | FP32 NZ→ND,m=16; alignment/core dependent; not L0C→GM streaming MISS | 20260916_l0c_gm_core_sawtooth/ |

Use explicit `bandwidth_instruction` for MX and layout conversions. Read
HIT/MISS blending is empirical; it does not make STORE accesses automatically
use UB->L2. Full old calibration narratives and parameters are retained with
raw fitting artifacts, not duplicated in this config directory.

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
