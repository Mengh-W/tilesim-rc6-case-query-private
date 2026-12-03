# 910B1 Microarchitecture Model Source

This directory keeps the TileSim runtime configuration derived from **on-device
measurement of an Ascend 910B1** (liteserver, 8x910B1, dav-c220 v220 core,
24 AIC / 48 AIV @ 1.85 GHz, 192 MB L2).

The bandwidth/Cube profiles and the original vector fits came from:

`/Users/wangxingkai/CLionProjects/micro-benchmark/ascend_a2a3_microbench_910B1`
(collected inside the `wxk_docker` CANN 9.1 container, sharded across NPU 2-7;
generator: `fit/export/gen_tilesim_config.py`)

Coverage of the collection (2026-09-01):

- **Bandwidth**: 106,361 cases (22 tiles x 1..48 AIV / 1..24 AIC x HIT/MISS/ONCHIP
  per path), L2-hit-rate gate `FAIL = 0` (msprof L2Cache probe, 274 points).
  Peaks: L2->UB HIT ~5.46 TB/s @48 AIV, GM MISS ~1.55 TB/s (HBM).
- **MMAD**: 832 cases (fp16/int8/fp32). 910B1 pipeline period is **105 cycles**
  (910B3 measured 85); refitted tail table, overall MAPE 0.30%.
- **Vector**: 1,505 cases / 95 instructions, mean MAPE ~1% (excluding vcopy).

Runtime files:

- `910B1.yaml`: hardware facts + references (regenerated).
- `bandwidth_910B1.yaml` stores transfer time curves for 18 paths and 436
  path/core-count combinations. The original three-stage parameters came from
  `output/params/bandwidth_percore_params.json`. The current curves fit the
  original model's predicted times. On the requested-size grid, the mean
  absolute relative change is 3.29% and P95 is 10.07%.
  [Fit procedure and comparison](../../../../docs/design/910b3_bandwidth_model.md)
- `cube_910B1.yaml`: periodic-tail pipeline model, period 105, `boundary_rules: []`
  (the tail table covers all remainders incl. Q=256 -> 315 cyc measured).
- `vec_910B1.yaml`: shared linear issue/full-completion/head parameters and a
  signed `tail_cycles` correction, directly under each instruction/dtype entry.
  Four independently calibrated FP32 Cast
  `exp_fill_v1` curves retain their shape, with the common protocol reference removed from c0.
- `vec_cycle_910B1.csv` / `vec_cycle_no_bank_conflict_910B1.csv`: unchanged
  original calibration tables, also referenced by 910B3. Historical columns
  remain in these source files. The loader converts state completion to
  `computing_cycles + interval_cycles` and the separate bank phase to
  `bank_compute_offset = interval_cycles - 3`; ordinary partial-repeat timing
  comes from the YAML fit.
- `vec_state_910B1.csv` / `vec_dependency_910B1.csv`: predicate result-block
  transitions and cross-pipeline readiness.
- `cce_cycle_910B1.csv`: timing observations for LOAD2D startup, idle
  V-to-S events, GET_ACC_VAL and scalar UB load/store/ALU operations.
  LOAD2D startup is retained as calibration data; transfer timing now uses
  the same bandwidth model as plain COPY and does not add this startup.
  The unused
  PIPE_V_DRAIN_RESTART row has been removed; the original CSV is archived
  in the external benchmark (see its calibration README).

Offline fitting inputs and reproduction instructions are kept under
`../ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/calibration/910B1/` relative to the TileSim repository root. The original CSVs remain
at their original paths without duplication.

Vector timing and common PIPE_V calibration (2026-09-08):

```text
R = ceil(N / W)
t = N - (R - 1) * W                    # full repeat: t=W
C(N) = H + (R - 1) * C + tail_cycles(t)
tail_cycles(t) = C * (ceil(t/G) / ceil(W/G) - 1)
                 + A * ((t * element_bytes) % 32 != 0)
B = 16
C(N) = T(two serialized stages) - T(one stage) - B
```

- `linear_repeat_v1` remains `startup_cycles + repeat*cycles_per_beat`.
  Completion stores a=H-C, b=C; ordinary issue and HEAD derive from that pair.
  `aligned_repeat_tail_v1` reuses C, with a signed correction and zero at a
  full repeat. No periodic correction or API-specific fitted offset is added.
- `vector.pipe_barrier_cycles` is now 16 for every 910B1 instruction/dtype,
  including VECTOR_DUP/INT32. It is an occupied serialized-stage boundary,
  not an idle barrier latency or a residual relative to an old CSV head.
  The scheduler resolves it through VectorPrediction; the historical
  PIPE_V_DRAIN_RESTART CSV row is archived outside the runtime table.
- 38 completion profiles are fitted on NPU 4/5, 910B1/dav-c220, CANN 9.0.0,
  1850 MHz. The admitted dataset has 260,880 Event samples: 37 count-mask
  profiles plus a normal-repeat VCOPY/FP32 profile. K=1/2 stages and full
  repeats 1,2,4,8,16 fit H/C. K=4, repeats 3/32 and partial tails validate.
  H is rounded to a cycle after fitting; C retains fractional throughput with
  a one-cycle issue floor for these measured profiles. At export, numeric
  parameters strictly within 0.01 of an integer are rounded; the fitted
  observations remain unchanged. Exact 0.01/0.99 fractions are retained.
  The floor prevents
  short-sweep noise from extrapolating into sub-cycle issue throughput.
- `mask_protocol_cycles: 4` is charged once on entering a count-mask epoch.
  `completion_boundary_cycles: 2` is the final complete-call observation
  endpoint, charged once when barrier=True finishes vector work. Neither is
  repeated at internal PIPE_V boundaries. Their independent medians are
  4.001470 and 2.000575; the paired barrier median is 15.999327.
  Thus a single count API costs 4+C(N)+2; K occupied stages in one epoch cost
  4+K*(C(N)+16)+2. Empty/repeated barriers add no B.
- Mask-preset observers have a different terminal/control boundary: K stages
  measure K*C+(K-1)*16+2. Their intrinsic stage difference is the same.
  FA Cast's historical single-terminal-fence loop has a 3-cycle empty control
  versus 14 for the common complete-call observer. Offline validation adds
  that control difference (11), rather than adding a nonexistent internal
  PIPE_V to the source expansion.
- The original 109,824-sample tail sweep, sparse VMULS/VADDS/VEXP runs and
  69,888 preset-raw/control samples remain inputs. Relative tails remove
  their own observer's full-repeat slope before fitting G/A; a new absolute
  completion reference must not be absorbed into the tail penalty.
  There are 37 measured tail profiles and 111 uncalibrated tail priors.
  VCOPY's new calibration covers full repeats; its tail remains a prior.
- Other legacy completion profiles are reference-normalized priors, not new
  measured fits. Count-mask profiles remove 4+2 from their old API reference;
  ordinary non-count profiles remove the final 2. The four existing FP32
  Cast exp-fill curves keep cs/cf/tau and shift c0 by -6. Predicate comparison
  completion and V-to-S readiness remove their corresponding observer costs;
  SET_CMP_MASK keeps its distinct issue=1, ready=2, completion=17 contract.
  Raw CSV values, state/block geometry, and bank timing stay unchanged.
- Independent validation retains every hardware baseline case and the
  original accuracy gates. The 224 inline vector API cases have MAPE
  0.684136%, maximum APE 4.617341%; none of those API totals enters the fit.
  New VSEL mode2 and VCOPY timings come from primitive measurements, not
  Select or Softmax residuals. The old forced-noinline unary wrappers remain
  explicitly superseded by the earlier source-faithful inline measurements.
- Reproduce using `python scripts/calibration/ascend_c_api/sync_910b1_vector_timing.py` and `--check`.
  VRSQRT is regenerated from `vector_rsqrt_observations.json` in the same
  external calibration directory, copied unchanged from the 2026-09-09
  Rsqrt experiment. Its shared FP16/FP32 fit uses full repeats 1/2/4/8/16
  and matched unaligned-tail anchors at counts 1/8; API observations remain
  holdouts. The standalone Rsqrt fitter reuses the same fitting function.
  The script only writes YAML. Raw inputs, coverage, measurement contracts,
  and validation reports live in the external benchmark's
  `calibration/910B1/README.md` and `vector_barrier16_observations.json`.
  Old `pipe_barrier_observations.json` is historical and no longer drives
  runtime parameter generation. No A3/other-chip calibration is claimed.
- Tail, whole-API and FlashAttention checks remain separate. Independent
  bandwidth/LoadData gaps are not changed by this calibration.

Notes:

- `unsupported_intrinsics` gates this performance profile. The original
  910B1 collection reported vector-core exceptions for its VMS4V2 probes;
  this does not establish that the hardware lacks MrgSort support. The
  VMS4V2 timing guard remains until a valid 910B1 calibration replaces those
  failed probes. VSUBS/VDIVS are guarded for all dtypes, including the legacy
  FP8 rows. The YAML generator omits disabled instruction/dtype profiles;
  their original CSV rows are preserved as historical inputs. Reviewed
  source paths and current API support are documented under
  `../ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/calibration/910B1/README.md`.
- Vector repeat width comes from `910B1.yaml`'s
  `vec_config.vec_size_single_repeat` (256 bytes). The former `beat_bytes` and
  `source` fields in the vector performance YAML had no runtime readers and
  have been removed; measurement provenance remains in the offline workflow.
- `vcopy`'s original linear fit is invalid on 910B1 (same UB-bank-boundary
  phenomenon as on 910B3, R^2 0.92). Its runtime timing now comes from the CSV-derived
  YAML entry. The distinct `DataCopy(UB->UB)` path still uses the bandwidth model.
- The original collection includes instructions absent from TileSim's enum/API
  coverage. CSV migration does not add source lowering for those instructions.
- `core/arch/performance/cube.py` now honours an optional `boundary_rules` list;
  when absent the legacy 910B3 rules apply (backward compatible).
