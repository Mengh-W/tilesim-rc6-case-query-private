# RmsNorm A5/Arch35 modeling

## Modeled benchmark contract

- public inputs: `x` and trailing-axis `gamma`
- supplied-shape defaults: BF16 `x`, FP32 `gamma`, BF16 `y`, FP32 `rstd`
- `epsilon=1e-6`
- output `y` has the same shape as `x`; `rstd` replaces every normalized suffix
  dimension with one
- `ROW=prod(x[:-rank(gamma)])`, `COL=prod(gamma)`

The dtype defaults are assumptions because the supplied benchmark rows contain
shapes but no dtypes or attributes. They select the registered Ascend 950
`(BF16, FP32)` branch for the measured comparison. Explicit formal inputs remain
supported for every registered public dtype pair.

## Source-to-model matrix

| CANN Arch35 behavior | TileSim representation | Evidence |
| --- | --- | --- |
| infer shape validates a trailing `gamma` suffix and produces prefix-plus-ones `rstd` | `_parse_case`, `_input_check`, and ROW/COL flattening | structural |
| host selects key `5000` NORMAL or key `2001` SPLIT_D | `replay_rms_norm_a5_tiling` | structural |
| NORMAL kernel loads `gamma` once per AIV block | `rms_norm_gamma_copy_in` `DataCopyPad` | exact API mapping |
| each NORMAL UB loop loads `x`, computes square/reduce/rstd/y, then writes `rstd` and `y` | four source-ordered pipeline stages in `rms_norm_normal_bf16` | structural plus exact API mapping |
| tail UB loop uses `curUbFactor` | symbolic `DataCopyPad` block counts resolved with the loop environment | structural |
| source VF stages are `CalculateSquareReduceSum`, `ComputeRstdNewtonRaphson`, and `ComputeY` | three named `T.vf` regions with source instruction forms | structural / VfSimulator timing |
| SPLIT_D rereads `x`, copies each gamma D chunk, then writes chunked `y` and grouped `rstd` | four source-ordered symbolic `DataCopyPad` roles around the SPLIT_D VF stages | structural plus exact API mapping |
| host launch uses `useCoreNum` AIV blocks | persistent `core_id` mapping | structural |

Primary source checkout: CANN `ops-nn` commit
`896567f7501fac91387bcbfac6f87a66e1ad09da`, especially:

- `norm/rms_norm/op_host/rms_norm_infershape.cpp`
- `norm/rms_norm/op_host/rms_norm_tiling_arch35.cpp`
- `norm/rms_norm/op_kernel/rms_norm_apt.cpp`
- `norm/rms_norm/op_kernel/arch35/rms_norm_regbase_perf.h`
- `norm/rms_norm/op_kernel/arch35/rms_norm_regbase_common.h`

## Branch matrix and evidence boundary

| Mode / dtype | Tiling replay | VF structure | Costmodel suite |
| --- | --- | --- | --- |
| NORMAL FP16/FP16, FP16/FP32 | key 5000 | source-aligned | `ASCEND_C_API` |
| NORMAL BF16/BF16, BF16/FP32 | key 5000 | source-aligned | `ASCEND_C_API` |
| NORMAL FP32/FP32 | key 5000 | source-aligned | `ASCEND_C_API` |
| SPLIT_D all five registered dtype pairs | key 2001 | source-aligned | `ASCEND_C_API` |

Both the primary and fallback suite are set to `ASCEND_C_API`. A missing micro
API model therefore raises an error instead of silently selecting PLAIN. The DSL
contains no generic `T.copy`; NORMAL and SPLIT_D use source-shaped `DataCopyPad`
calls throughout. The model contains no measured coefficient, launch constant,
shape-specific compensation, or fit parameter. Measured latency is used only
after simulation.
The VF model retains one documented placeholder record for a source operation
that the loaded VfSimulator/TileSim VF representation cannot express exactly;
this is reported separately from costmodel fallback.

The validation script uses TileSim's built-in `fast_mode`: it evaluates the
critical CV group and reuses equivalent subtask profiles. This avoids expanding
all 64 identical AIV lanes for the large ROW case. It is a source-structural
simulation result, not a calibrated hardware-accuracy claim.

## UB slot rotation

In NORMAL, batch `i` uses slot `i % 2` for X, Y and rstd. A short final
batch keeps the full allocated slot stride. For example, X starts at
`(i % 2) * UB_FACTOR * NUM_COL_ALIGN` elements. Gamma is loaded once.
The reduction scratch and the sums consumed by the Newton VF each use one slot.

In SPLIT_D, X rotates on the transfer ordinal. The latter pass continues
counting from the last transfer of the former pass. Gamma and Y follow their own
allocation order across chunks and rows, and rstd uses `row_batch % 2`.
The VF bodies use `bound_memory_regions=True` so the dependency scheduler can
allow a prefetch into the other slot and order reuse of an occupied slot.
An output DMA waits for the VF that wrote its region.

The numerical regression processes five rows in batches of two, exercising the
0/1/0 slot sequence, and checks both Y and rstd against NumPy for NORMAL and
SPLIT_D. [Native VF regression](../../../../tests/ut/ops/engineering_model/test_add_rms_norm_vf_alignment.py)

## Supplied-shape validation

Run:

```powershell
.venv\Scripts\python.exe -X utf8 scripts\validate_rms_norm_a5.py
```

Results are written to `output/rms_norm_a5/comparison.json`,
`output/rms_norm_a5/comparison.csv`, and `output/rms_norm_a5/trace_case_02.json`.

<!-- VALIDATION_RESULTS -->

| x shape | gamma shape | ROW x COL | measured us | count | TileSim us | relative error |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `[2048,1024]` | `[1024]` | `2048 x 1024` | 7.553326 | 43 | 2.856362 | -62.18% |
| `[2048,4096]` | `[4096]` | `2048 x 4096` | 14.400080 | 87 | 11.089875 | -22.99% |
| `[2048,512]` | `[512]` | `2048 x 512` | 5.937349 | 43 | 1.595967 | -73.12% |
| `[2048,64,512]` | `[512]` | `131072 x 512` | 151.760930 | 43 | 86.369995 | -43.09% |

All four cases select key `5000`, launch 64 AIV blocks, have zero costmodel
fallbacks, and report one distinct documented placeholder record. Mean absolute
percentage error is 50.35%; the model underestimates every supplied measurement.
The current result should therefore be treated as structurally validated and
approximately timed, not calibrated.
