"""Ascend C basic-API structure for rank-2 MXFP4 QuantBatchMatmulV3."""
from core.frontend.dsl import T


(
    M,
    N,
    K,
    K_PACKED,
    K_GROUPS,
    BASE_M,
    BASE_N,
    BASE_K,
    K_L1,
    M_TILES,
    N_TILES,
    K_L1_TILES,
    K_L0_PER_L1,
) = T.define_symbol(13)


@T.prim_func
def quant_batch_matmul_v3_mxfp4(
    x1_packed: T.Tensor((M, K_PACKED), "float8"),
    x2_packed: T.Tensor((N, K_PACKED), "float8"),
    x2_scale_pair: T.Tensor((N, K_GROUPS), "float16"),
    x1_scale_pair: T.Tensor((M, K_GROUPS), "float16"),
    y: T.Tensor((M, N), "float32"),
):
    with T.task("qbmm_mx_basic", grid=(M_TILES, N_TILES), core_type="AIC") as (mi, ni):
        row_start = mi * BASE_M
        col_start = ni * BASE_N
        row_end = T.min(row_start + BASE_M, M)
        col_end = T.min(col_start + BASE_N, N)
        row_size = row_end - row_start
        col_size = col_end - col_start

        # CopyInScaleA/B reinterpret each trailing E8M0 pair as one half word.
        scale_a_l1 = T.compute.data_copy(
            x1_scale_pair[row_start:row_end, 0:K_GROUPS],
            overload="dn2nz",
            dn_num=1,
            d_value=BASE_M,
            n_value=K_GROUPS,
            src_d_value=K_GROUPS,
            dst_nz_n_stride=1,
            dst_nz_c0_stride=K_GROUPS,
            shape=(BASE_M, K_GROUPS),
            dtype="float16",
            mem_loc="L1",
            bandwidth_core_count=1,
            pipeline_role="mx_scale_a_gm_to_l1_dn2nz",
        )
        scale_b_l1 = T.compute.data_copy(
            x2_scale_pair[col_start:col_end, 0:K_GROUPS],
            overload="dn2nz",
            dn_num=1,
            d_value=BASE_N,
            n_value=K_GROUPS,
            src_d_value=K_GROUPS,
            dst_nz_n_stride=1,
            dst_nz_c0_stride=K_GROUPS,
            shape=(BASE_N, K_GROUPS),
            dtype="float16",
            mem_loc="L1",
            bandwidth_core_count=1,
            pipeline_role="mx_scale_b_gm_to_l1_dn2nz",
        )
        out_l0c = T.alloc.l0c((BASE_M, BASE_N), "float32")

        for k1 in T.serial(K_L1_TILES):
            packed_l1_start = k1 * K_L1 // 2
            packed_l1_end = T.min(packed_l1_start + K_L1 // 2, K_PACKED)
            a_l1 = T.compute.data_copy(
                x1_packed[row_start:row_end, packed_l1_start:packed_l1_end],
                overload="nd2nz",
                nd_num=1,
                n_value=BASE_M,
                d_value=K_L1 // 2,
                src_d_value=K_PACKED,
                dst_nz_n_stride=1,
                shape=(BASE_M, K_L1 // 2),
                dtype="float8",
                mem_loc="L1",
                bandwidth_core_count=1,
                pipeline_role="mx_a_gm_to_l1_nd2nz",
            )
            b_l1 = T.compute.data_copy(
                x2_packed[col_start:col_end, packed_l1_start:packed_l1_end],
                overload="nd2nz",
                nd_num=1,
                n_value=BASE_N,
                d_value=K_L1 // 2,
                src_d_value=K_PACKED,
                dst_nz_n_stride=1,
                shape=(BASE_N, K_L1 // 2),
                dtype="float8",
                mem_loc="L1",
                bandwidth_core_count=1,
                pipeline_role="mx_b_gm_to_l1_nd2nz",
            )
            for k0 in T.serial(K_L0_PER_L1):
                packed_k0_start = k0 * BASE_K // 2
                packed_k0_end = packed_k0_start + BASE_K // 2
                group_start = (k1 * K_L1 + k0 * BASE_K) // 64
                group_end = group_start + BASE_K // 64
                a_l0 = T.compute.load_data(
                    a_l1[0:row_size, packed_k0_start:packed_k0_end],
                    scale_a_l1[0:row_size, group_start:group_end],
                    overload="2d_mx",
                    if_transpose=False,
                    shape=(BASE_M, BASE_K // 2),
                    dtype="float8",
                    mem_loc="L0A",
                    pipeline_role="mx_load_data_a",
                )
                b_l0 = T.compute.load_data(
                    b_l1[0:col_size, packed_k0_start:packed_k0_end],
                    scale_b_l1[0:col_size, group_start:group_end],
                    overload="2d_mx",
                    if_transpose=False,
                    shape=(BASE_N, BASE_K // 2),
                    dtype="float8",
                    mem_loc="L0B",
                    pipeline_role="mx_load_data_b",
                )
                if k1 == 0 and k0 == 0:
                    T.compute.gemm(
                        a_l0,
                        b_l0,
                        out_l0c,
                        transpose_b=True,
                        init=True,
                        pipeline_role="mx_mmad_init",
                    )
                else:
                    T.compute.gemm(
                        a_l0,
                        b_l0,
                        out_l0c,
                        transpose_b=True,
                        init=False,
                        pipeline_role="mx_mmad_update",
                    )

        T.compute.data_copy(
            out_l0c,
            overload="co12dst",
            n_size=BASE_N,
            m_size=BASE_M,
            shape=(BASE_M, BASE_N),
            dtype="float32",
            mem_loc="GM",
            bandwidth_core_count=1,
            workspace="y",
            workspace_slot=mi * N_TILES + ni,
            pipeline_role="mx_c_l0c_to_gm_nz2nd",
        )
