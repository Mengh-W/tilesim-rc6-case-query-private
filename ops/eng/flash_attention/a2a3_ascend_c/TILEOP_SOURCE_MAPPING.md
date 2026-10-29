# FlashAttentionAscendC source / TileOp mapping

Source repository: `/home/zsh/code/cann/ops-transformer`, commit `f2e2e4cfc9a4e598b4651b2d136cf31854ca8725`.
API headers: `/home/zsh/Ascend/cann-9.0.0/cann-9.0.0/aarch64-linux/asc`.
All kernel/host paths below are relative to `attention/flash_attention_score`.

| Source | Model | Coverage / timing status |
|---|---|---|
| `op_host/arch22/flash_attention_score_tiling_general.cpp:3223–3264` | `_host_block_m`, KV tile guards | Default s1 block/nRatio; explicit special branches rejected |
| host `:2040–2049,3266–3322,3407–3418` | tiling_summary, core_mapping, L1_REUSE | Requested vs payload core counts; dense L1 reuse and doubled split |
| `op_kernel/arch22/flash_attention_score_template_tiling_key.h` | profiler branch audit | Tiling key 18322580528 (0x4441c6430), bit34=L1 reuse, ND, BSND, FP16 in small/full |
| `op_kernel/arch22/flash_attention_score_s1s2_bn2gs1.h:775–869` | CV span/head pairing; K/V cache tasks | Full q-block per AIV; odd fake-pair control has no explicit cost |
| kernel `:99–111,2090–2156` | bmm1_qk/bmm2_pv | Matmul source decomposed into explicit copies, LoadData, MMAD, Fixpipe; API scheduling remains approximate |
| kernel `:1920–2088` | softmax_flash_v2 v2 | First/update recurrence, [M,8] statistics, no normalization in Vec1 |
| kernel `:1472,2369` | Cast, CAST_ROUND | `VCONV_F322F16A` / `VCONV_F322BF16A`; distinct from NONE/RINT |
| kernel `:2229–2259,2288–2352` | Vec2 recurrence and final Div | UB/GM accumulation explicit; current broadcast is conservative |
| kernel `:2448–2478` | softmaxSum writeback | Complete eight-wide FP32 output, Max written at final Vec1 |

| CANN header under `asc/` | Costmodel file in TileSim | Status |
|---|---|---|
| `impl/adv_api/detail/activation/softmax/membase/common/softmax_flashv2_impl/softmax_flashv2_basic_block_impl.h:137–213,471–530` | `ascend_c_api/softmax_flash_v2.py` | Source order, barriers, separate tile sum and previous sum; measured basic K64/128/256/512/1024 |
| same directory `softmax_flashv2_block_reduce_impl.h:26–128` | `_basic_reduce` | Source expansion also covers aligned intermediate K; only the listed shapes were measured |
| `impl/adv_api/detail/activation/softmax/membase/v220/softmax_common_impl/softmax_common_nd_reduce.h` and `softmax_common_broadcast.h` | `_nd_reduce`, `_generic_chunk` | Row/K tails; measured M4/K128, M4/K1024, M1/K64, M8/K80 |
| `impl/adv_api/detail/activation/softmax/softmax_common/softmax_common_arithmetic.h` | `_generic_chunk` | K<256 column-block subtract / larger K row traversal |
| `impl/basic_api/dav_c220/kernel_operator_vec_vconv_impl.h:245–284,452–478` | `ascend_c_api/cast.py`, CCE maps | Count-mask lowering; rounding modes preserved through DSL |
| `impl/basic_api/dav_c220` LoadData implementations and `source_api/basic_core/LoadData.generic.hpp` in ascend_c_api_lib | `ascend_c_api/load_data.py`, `cce_costmodel.py` | Non-transposed LoadData2D 512B units, 910B1 startup profile; no extension to transpose/3D |
| `impl/adv_api/detail/matmul/stage/copy_cube_in/copy_tile_to_cube/data_copy_wrapper_nd.h:80–117` | FA Q/K/V/P → `data_copy.py` nd2nz | nValue/dValue/srcDValue, dstNzC0Stride/ND matrix strides preserved; bandwidth timing |
| `impl/adv_api/detail/matmul/stage/copy_cube_out/copy_cube_out_utils.h:48–68`; `impl/basic_api/dav_c220/kernel_operator_fixpipe_impl.h` | BMM1/BMM2 → `fixpipe.py` ROW_MAJOR | m/n tails, align16(m) source stride, k_count/D GM pitch; SET_ND_PARA + PIPE_FIX + matrix copy; setup timing uncalibrated |
| kernel `flash_attention_score_common.h:189–207`, `flash_attention_score_s1s2_bn2gs1.h:1775–1808,2208–2259,2374–2441` | workspace → `data_copy.py`; attentionOut → `data_copy_pad.py` | DataCopy count/32B params; output Pad byte stride, including per-row path when stride exceeds uint16 |
| same target MMAD leaves | `mmad.py` | Existing profile retained; no new general completion fit admitted |

The old `trace_after.json` used default COPY for GM/Fixpipe. The current FA DSL has no `T.copy`: explicit destination-writing APIs preserve regions/dependencies, and `fallback_suite=None` rejects missing API coverage. Full now dispatches 10368 DataCopy, 128 DataCopyPad, 1152 Fixpipe and 3200 LoadData events through ASCEND_C_API, without fallback. Transfer geometry is exposed in the trace. GM/Fixpipe leaf timing still uses existing bandwidth tables; source integration does not supply missing completion/setup calibration. Latest results: [API_WIRING.md](API_WIRING.md). Retained hardware evidence: [REVIEW.md](REVIEW.md).
