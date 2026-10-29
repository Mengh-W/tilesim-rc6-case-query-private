"""Ascend C primitive structure for A5 BF16 MatMulV3 TN."""
from core.frontend.dsl import T


(
    M, N, K, BASE_M, BASE_N, BASE_K, K_L1, M_TILES, N_TILES,
    K_L1_TILES, K_L0_PER_L1, SPLIT_K, K_PER_SPLIT,
) = T.define_symbol(13)


@T.prim_func
def mat_mul_v3_bf16_tn(
    x1: T.Tensor((M, K), "bfloat16"),
    x2: T.Tensor((N, K), "bfloat16"),
    y: T.Tensor((M, N), "bfloat16"),
):
    with T.task("mat_mul_v3_bf16_tn", grid=(M_TILES, N_TILES, SPLIT_K), core_type="AIC") as (mi, ni, sk):
        row_start = mi * BASE_M
        col_start = ni * BASE_N
        row_end = T.min(row_start + BASE_M, M)
        col_end = T.min(col_start + BASE_N, N)
        row_size = row_end - row_start
        col_size = col_end - col_start
        split_start = sk * K_PER_SPLIT
        split_end = T.min(split_start + K_PER_SPLIT, K)
        out_l0c = T.alloc.l0c((BASE_M, BASE_N), "float32")

        for k1 in T.serial(K_L1_TILES):
            k_l1_start = split_start + k1 * K_L1
            k_l1_end = T.min(k_l1_start + K_L1, split_end)
            a_l1 = T.compute.data_copy(
                x1[row_start:row_end, k_l1_start:k_l1_end],
                overload="nd2nz", nd_num=1, n_value=BASE_M, d_value=K_L1,
                src_d_value=K, dst_nz_n_stride=1,
                shape=(BASE_M, K_L1), dtype="bfloat16", mem_loc="L1",
                bandwidth_core_count=1, pipeline_role="matmul_a_gm_to_l1_nd2nz",
            )
            b_l1 = T.compute.data_copy(
                x2[col_start:col_end, k_l1_start:k_l1_end],
                overload="nd2nz", nd_num=1, n_value=BASE_N, d_value=K_L1,
                src_d_value=K, dst_nz_n_stride=1,
                shape=(BASE_N, K_L1), dtype="bfloat16", mem_loc="L1",
                bandwidth_core_count=1, pipeline_role="matmul_b_gm_to_l1_nd2nz",
            )
            for k0 in T.serial(K_L0_PER_L1):
                inner_start = k0 * BASE_K
                inner_end = inner_start + BASE_K
                a_l0 = T.compute.load_data(
                    a_l1[0:row_size, inner_start:inner_end], overload="2d",
                    if_transpose=False, shape=(BASE_M, BASE_K), dtype="bfloat16",
                    mem_loc="L0A", pipeline_role="matmul_load_a",
                )
                b_l0 = T.compute.load_data(
                    b_l1[0:col_size, inner_start:inner_end], overload="2d",
                    if_transpose=False, shape=(BASE_N, BASE_K), dtype="bfloat16",
                    mem_loc="L0B", pipeline_role="matmul_load_b",
                )
                T.compute.gemm(
                    a_l0, b_l0, out_l0c, transpose_b=True,
                    init=(k1 == 0 and k0 == 0), pipeline_role="matmul_mmad",
                )

        T.compute.data_copy(
            out_l0c, overload="co12dst", n_size=BASE_N, m_size=BASE_M,
            shape=(BASE_M, BASE_N), dtype="bfloat16", mem_loc="GM",
            bandwidth_core_count=1, workspace="matmul_v3_y",
            workspace_slot=(mi * N_TILES + ni) * SPLIT_K + sk,
            pipeline_role="matmul_c_l0c_to_gm",
        )


__all__ = ["mat_mul_v3_bf16_tn"]
