"""Ascend C structure for the Arch35 MXFP8 TransposeQuantBatchMatMul branch."""
from core.frontend.dsl import T


(
    B, M, N, K, K_GROUPS, BASE_M, BASE_N, BASE_K, K_L1,
    B_TILES, M_TILES, N_TILES, K_L1_TILES, K_L0_PER_L1,
) = T.define_symbol(14)


@T.prim_func
def transpose_quant_batch_mat_mul_mxfp8(
    x1: T.Tensor((M, B, K), "float8"),
    x2: T.Tensor((B, K, N), "float8"),
    x1_scale_pair: T.Tensor((M, B, K_GROUPS), "float16"),
    x2_scale_pair: T.Tensor((B, K_GROUPS, N), "float16"),
    y: T.Tensor((M, B, N), "bfloat16"),
):
    with T.task("tqbmm_mxfp8", grid=(B_TILES, M_TILES, N_TILES), core_type="AIC") as (bi, mi, ni):
        row_start = mi * BASE_M
        col_start = ni * BASE_N
        row_end = T.min(row_start + BASE_M, M)
        col_end = T.min(col_start + BASE_N, N)
        row_size = row_end - row_start
        col_size = col_end - col_start

        # The public trailing E8M0 pair is reinterpreted as one FP16 storage unit.
        scale_a_l1 = T.compute.data_copy(
            x1_scale_pair[row_start:row_end, bi, 0:K_GROUPS],
            overload="dn2nz", dn_num=1, d_value=BASE_M, n_value=K_GROUPS,
            src_d_value=K_GROUPS, dst_nz_n_stride=1, dst_nz_c0_stride=K_GROUPS,
            shape=(BASE_M, K_GROUPS), dtype="float16", mem_loc="L1",
            bandwidth_core_count=1, pipeline_role="tqbmm_scale_a_gm_to_l1",
        )
        scale_b_l1 = T.compute.data_copy(
            x2_scale_pair[bi, 0:K_GROUPS, col_start:col_end],
            overload="dn2nz", dn_num=1, d_value=BASE_N, n_value=K_GROUPS,
            src_d_value=K_GROUPS, dst_nz_n_stride=1, dst_nz_c0_stride=K_GROUPS,
            shape=(BASE_N, K_GROUPS), dtype="float16", mem_loc="L1",
            bandwidth_core_count=1, pipeline_role="tqbmm_scale_b_gm_to_l1",
        )
        out_l0c = T.alloc.l0c((BASE_M, BASE_N), "float32")

        for k1 in T.serial(K_L1_TILES):
            k_l1_start = k1 * K_L1
            k_l1_end = T.min(k_l1_start + K_L1, K)
            a_l1 = T.compute.data_copy(
                x1[row_start:row_end, bi, k_l1_start:k_l1_end],
                overload="dn2nz", dn_num=1, d_value=BASE_M, n_value=K_L1,
                src_d_value=K, dst_nz_n_stride=1, dst_nz_c0_stride=K_L1,
                shape=(BASE_M, K_L1), dtype="float8", mem_loc="L1",
                bandwidth_core_count=1, pipeline_role="tqbmm_a_gm_to_l1",
            )
            b_l1 = T.compute.data_copy(
                x2[bi, k_l1_start:k_l1_end, col_start:col_end],
                overload="dn2nz", dn_num=1, d_value=BASE_N, n_value=K_L1,
                src_d_value=K, dst_nz_n_stride=1, dst_nz_c0_stride=K_L1,
                shape=(BASE_N, K_L1), dtype="float8", mem_loc="L1",
                bandwidth_core_count=1, pipeline_role="tqbmm_b_gm_to_l1",
            )
            for k0 in T.serial(K_L0_PER_L1):
                inner_start = k0 * BASE_K
                inner_end = inner_start + BASE_K
                group_start = (k1 * K_L1 + inner_start) // 64
                group_end = group_start + BASE_K // 64
                a_l0 = T.compute.load_data(
                    a_l1[0:row_size, inner_start:inner_end],
                    scale_a_l1[0:row_size, group_start:group_end],
                    overload="2d_mx", mx_data_mode="fp8", if_transpose=False,
                    shape=(BASE_M, BASE_K), dtype="float8", mem_loc="L0A",
                    pipeline_role="tqbmm_load_a_mx",
                )
                b_l0 = T.compute.load_data(
                    b_l1[0:col_size, inner_start:inner_end],
                    scale_b_l1[0:col_size, group_start:group_end],
                    overload="2d_mx", mx_data_mode="fp8", if_transpose=False,
                    shape=(BASE_N, BASE_K), dtype="float8", mem_loc="L0B",
                    pipeline_role="tqbmm_load_b_mx",
                )
                T.compute.gemm(
                    a_l0, b_l0, out_l0c, transpose_b=True,
                    init=(k1 == 0 and k0 == 0), pipeline_role="tqbmm_mmad",
                )

        T.compute.data_copy(
            out_l0c, overload="co12dst", n_size=BASE_N, m_size=BASE_M,
            shape=(BASE_M, BASE_N), dtype="bfloat16", mem_loc="GM",
            bandwidth_core_count=1, workspace="tqbmm_y",
            workspace_slot=(bi * M_TILES + mi) * N_TILES + ni,
            pipeline_role="tqbmm_c_l0c_to_gm",
        )


__all__ = ["transpose_quant_batch_mat_mul_mxfp8"]
