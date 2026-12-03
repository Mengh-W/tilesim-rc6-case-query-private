"""Ascend C primitive structure for A5 BF16 MatMulV3 TN."""
from core.frontend.dsl import T


(
    M,
    N,
    K,
    BASE_M,
    BASE_N,
    BASE_K,
    K_L1,
    M_TILES,
    N_TILES,
    K_L1_TILES,
    K_L0_PER_L1,
    SPLIT_K,
    K_PER_SPLIT,
    L1_BUFFERS,
    L0_BUFFERS,
) = T.define_symbol(15)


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
        # Distinct slots enable overlap; normal storage dependencies still
        # protect a slot from being overwritten before its last consumer.
        a_l1_slots = T.alloc.l1((L1_BUFFERS * BASE_M, K_L1), "bfloat16")
        b_l1_slots = T.alloc.l1((L1_BUFFERS * BASE_N, K_L1), "bfloat16")
        a_l0_slots = T.alloc.l0a((L0_BUFFERS * BASE_M, BASE_K), "bfloat16")
        b_l0_slots = T.alloc.l0b((L0_BUFFERS * BASE_N, BASE_K), "bfloat16")

        # Bound both levels by this partition's useful K extent. An empty
        # partition must emit neither transfers nor MMAD/output events.
        for k1 in T.serial(T.ceildiv(T.max(0, split_end - split_start), K_L1)):
            k_l1_start = split_start + k1 * K_L1
            k_l1_end = T.min(k_l1_start + K_L1, split_end)
            k_l1_size = k_l1_end - k_l1_start
            a1 = (k1 % L1_BUFFERS) * BASE_M
            b1 = (k1 % L1_BUFFERS) * BASE_N
            T.compute.data_copy(
                x1[row_start:row_end, k_l1_start:k_l1_end],
                dst=a_l1_slots[a1 : a1 + BASE_M, 0:k_l1_size],
                overload="nd2nz",
                nd_num=1,
                n_value=BASE_M,
                d_value=k_l1_size,
                src_d_value=K,
                dst_nz_n_stride=1,
                bandwidth_core_count=1,
                pipeline_role="matmul_a_gm_to_l1_nd2nz",
            )
            T.compute.data_copy(
                x2[col_start:col_end, k_l1_start:k_l1_end],
                dst=b_l1_slots[b1 : b1 + BASE_N, 0:k_l1_size],
                overload="nd2nz",
                nd_num=1,
                n_value=BASE_N,
                d_value=k_l1_size,
                src_d_value=K,
                dst_nz_n_stride=1,
                bandwidth_core_count=1,
                pipeline_role="matmul_b_gm_to_l1_nd2nz",
            )
            for k0 in T.serial(T.ceildiv(k_l1_size, BASE_K)):
                inner_start = k0 * BASE_K
                inner_end = T.min(inner_start + BASE_K, k_l1_size)
                inner_size = inner_end - inner_start
                # Preserve phase across L1 tiles, including odd step_k.
                l0_slot = (k1 * T.ceildiv(K_L1, BASE_K) + k0) % L0_BUFFERS
                a0 = l0_slot * BASE_M
                b0 = l0_slot * BASE_N
                T.compute.load_data(
                    a_l1_slots[a1 : a1 + row_size, inner_start:inner_end],
                    dst=a_l0_slots[a0 : a0 + BASE_M, 0:inner_size],
                    overload="2d",
                    if_transpose=False,
                    pipeline_role="matmul_load_a",
                )
                T.compute.load_data(
                    b_l1_slots[b1 : b1 + col_size, inner_start:inner_end],
                    dst=b_l0_slots[b0 : b0 + BASE_N, 0:inner_size],
                    overload="2d",
                    if_transpose=False,
                    pipeline_role="matmul_load_b",
                )
                T.compute.gemm(
                    a_l0_slots[a0 : a0 + BASE_M, 0:inner_size],
                    b_l0_slots[b0 : b0 + BASE_N, 0:inner_size],
                    out_l0c,
                    transpose_b=True,
                    init=(k1 == 0 and k0 == 0),
                    pipeline_role="matmul_mmad",
                )

        if split_start < split_end:
            T.compute.data_copy(
                out_l0c,
                overload="co12dst",
                n_size=BASE_N,
                m_size=BASE_M,
                shape=(BASE_M, BASE_N),
                dtype="bfloat16",
                mem_loc="GM",
                bandwidth_core_count=1,
                workspace="matmul_v3_y",
                workspace_slot=(mi * N_TILES + ni) * SPLIT_K + sk,
                pipeline_role="matmul_c_l0c_to_gm",
            )


__all__ = ["mat_mul_v3_bf16_tn"]
