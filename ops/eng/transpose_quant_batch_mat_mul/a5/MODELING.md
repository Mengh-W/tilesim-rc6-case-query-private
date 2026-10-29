# TransposeQuantBatchMatMul A5 MXFP8 modeling

## Modeled public branch

- `x1=[M,B,K]`, `x2=[B,K,N]`
- `x1_scale=[M,B,K/64,2]`, `x2_scale=[B,K/64,N,2]`
- `FLOAT8_E4M3FN` inputs, `FLOAT8_E8M0` scales, BF16 output
- `group_size=32`, `perm_x1=[1,0,2]`, `perm_x2=[0,1,2]`, `perm_y=[1,0,2]`
- `batch_split_factor=1`, no bias, output `[M,B,N]`

The two E8M0 bytes on the public trailing axis describe two 32-element MX groups.
The DSL represents that byte pair as one FP16-sized storage unit; it does not
reinterpret the numerical scale value.

## Source-to-model matrix

| Source behavior | TileSim representation | Evidence |
| --- | --- | --- |
| Arch35 `BASE` host template and 32 AIC blocks | focused host-tiling replay and ASW task mapping | structural |
| `baseM/baseN/baseK=256/256/128` with MX-aware L1 depth | `replay_tqbmm_mxfp8_tiling` | structural |
| batch, M-tile, N-tile iteration | DSL grid `[B,ceil(M/baseM),ceil(N/baseN)]` | structural |
| GM-to-L1 copies of FP8 data and E8M0 scales | `data_copy(..., dn2nz)` | structural bandwidth |
| FP8 `load_cbuf_to_ca/cb` plus `load_cbuf_to_ca/cb_mx` | `load_data(..., 2d_mx, mx_data_mode="fp8")` | exact API mapping, structural timing |
| `SetTensorScaleA/B`, `Iterate`, direct `GetTensorC(GM)` | MX loads, `gemm`, BF16 `co12dst` | structural |
| MX branch returns immediately on AIV | AIC-only task | structural |

Sources were read from CANN `ops-nn` at `896567f7501fac91387bcbfac6f87a66e1ad09da`,
notably the operator README, infer-shape code, Arch35 ASW tiling, ASW block/kernel,
and the dav_c310 Ascend C `LoadData` implementation.

## Evidence boundary

The model uses `ASCEND_C_API` and contains no measurement-derived coefficient,
fixed launch penalty, shape-specific compensation, or fit parameter. The comparison
against 218.1622558 us is validation only. The host replay is intentionally limited
to the default-permutation MXFP8 branch above; other FP8/HIFP8, permutation,
batch-split, bias, and output-dtype branches are rejected.

## Supplied-shape validation

| B | M | N | K | measured us | TileSim us | relative error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 2048 | 1024 | 4096 | 218.162256 | 1448.020229 | +563.74% |

The run has no costmodel fallback and no placeholder. Its current dominant
resource is the structural A5 L1-to-L0 MTE1 bandwidth model (about 969.46 us
busy time per active CV group); the summed cube busy time is much smaller.
This is therefore an approximate, source-structural result rather than a
calibrated hardware-accuracy claim.
