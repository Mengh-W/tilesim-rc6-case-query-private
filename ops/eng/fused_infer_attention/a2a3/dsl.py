# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


S1, S2, D1, D2, C_TYPE, V_TYPE = T.define_symbol(6)
t_s1c, t_s1v, t_s2c, t_s2v, n_s2, t_s2_trans = T.define_symbol(6)



@T.prim_func
def fused_infer_attention_l0(
    q: T.Tensor((S1, D1), C_TYPE),
    k: T.Tensor((D1, S2), C_TYPE),
    v: T.Tensor((S2, D2), C_TYPE),
    o: T.Tensor((S1, D2), C_TYPE),
):
    s_pipe = T.QueuePipe(capacity=2, bind="same_cv_group", workspace="workspace_s")
    p_pipe = T.QueuePipe(capacity=2, bind="same_cv_group", workspace="workspace_p")
    o_pipe = T.QueuePipe(capacity=1, producers=n_s2, bind="same_cv_group", workspace="workspace_o")

    with T.task("qk", grid=(T.ceildiv(S1, t_s1c), T.ceildiv(S2, t_s2c)), core_type="AIC") as (i, j):
        s1_start = i * t_s1c
        s1_end = T.min(s1_start + t_s1c, S1)
        s2_start = j * t_s2c
        s2_end = T.min(s2_start + t_s2c, S2)
        s1_count = s1_end - s1_start
        s2_count = s2_end - s2_start
        q_l1 = T.alloc.l1((t_s1c, D1), C_TYPE)
        k_l1 = T.alloc.l1((D1, t_s2c), C_TYPE)
        s_l0c = T.alloc.l0c((t_s1c, t_s2c), V_TYPE)
        T.copy(q[s1_start:s1_end, 0:D1], q_l1[0:s1_count, 0:D1])
        T.copy(k[0:D1, s2_start:s2_end], k_l1[0:D1, 0:s2_count])
        T.compute.gemm(q_l1[0:s1_count, 0:D1], k_l1[0:D1, 0:s2_count], s_l0c[0:s1_count, 0:s2_count], init=True)
        s_token = i * T.ceildiv(S2, t_s2c) + j
        T.copy(s_l0c[0:s1_count, 0:s2_count], s_pipe[0:s1_count, 0:s2_count])
        s_pipe.push(
            token=s_token,
            workspace_slot=s_token,
            pipeline_stage=0,
            pipeline_role="qk_write_workspace_s",
        )

    with T.task("softmax", grid=(T.ceildiv(S1, t_s1v), T.ceildiv(S2, t_s2v)), core_type="AIV") as (i, j):
        s1_start = i * t_s1v
        s1_end = T.min(s1_start + t_s1v, S1)
        s2_start = j * t_s2v
        s2_end = T.min(s2_start + t_s2v, S2)
        s1_count = s1_end - s1_start
        s2_count = s2_end - s2_start
        s_token = i * T.ceildiv(S2, t_s2c) + j
        p_token = i * T.ceildiv(S2, t_s2v) + j
        s_workspace = s_pipe.pop(token=s_token, shape=(s1_count, s2_count), dtype=V_TYPE, mem_loc="GM")
        s_ub = T.alloc.ub((t_s1v, t_s2v), V_TYPE)
        T.copy(
            s_workspace,
            s_ub[0:s1_count, 0:s2_count],
            workspace="workspace_s",
            workspace_slot=s_token,
            pipeline_stage=1,
            pipeline_role="softmax_read_workspace_s",
        )
        row_max = T.compute.reduce_max(s_ub[0:s1_count, 0:s2_count], axis=-1, shape=(s1_count, 1))
        row_max_bc = T.compute.broadcast(row_max, axis=-1, shape=(s1_count, s2_count))
        shifted = T.compute.sub(s_ub[0:s1_count, 0:s2_count], row_max_bc)
        exp_v = T.compute.exp(shifted)
        row_sum = T.compute.reduce_sum(exp_v, axis=-1, shape=(s1_count, 1))
        row_sum_bc = T.compute.broadcast(row_sum, axis=-1, shape=(s1_count, s2_count))
        p = T.compute.div(exp_v, row_sum_bc)
        T.copy(p, p_pipe[0:s1_count, 0:s2_count])
        p_pipe.push(
            token=p_token,
            workspace_slot=p_token,
            pipeline_stage=1,
            pipeline_role="softmax_write_workspace_p",
        )

    with T.task("pv", grid=(T.ceildiv(S1, t_s1c), T.ceildiv(S2, t_s2c)), core_type="AIC") as (i, j):
        s1_start = i * t_s1c
        s1_end = T.min(s1_start + t_s1c, S1)
        s2_start = j * t_s2c
        s2_end = T.min(s2_start + t_s2c, S2)
        s1_count = s1_end - s1_start
        s2_count = s2_end - s2_start
        p_token = i * T.ceildiv(S2, t_s2v) + j
        o_token = i
        p_workspace = p_pipe.pop(token=p_token, shape=(s1_count, s2_count), dtype=V_TYPE, mem_loc="GM")
        p_l1 = T.alloc.l1((t_s1c, t_s2c), C_TYPE)
        v_l1 = T.alloc.l1((t_s2c, D2), C_TYPE)
        o_l0c = T.alloc.l0c((t_s1c, D2), V_TYPE)
        T.copy(
            p_workspace,
            p_l1[0:s1_count, 0:s2_count],
            workspace="workspace_p",
            workspace_slot=p_token,
            pipeline_stage=2,
            pipeline_role="pv_read_workspace_p",
        )
        T.copy(v[s2_start:s2_end, 0:D2], v_l1[0:s2_count, 0:D2])
        T.compute.gemm(p_l1[0:s1_count, 0:s2_count], v_l1[0:s2_count, 0:D2], o_l0c[0:s1_count, 0:D2], init=True)
        T.copy(o_l0c[0:s1_count, 0:D2], o_pipe[0:s1_count, 0:D2])
        o_pipe.push(
            token=o_token,
            workspace_slot=o_token,
            pipeline_stage=2,
            pipeline_role="pv_write_workspace_o",
        )

    with T.task("update", grid=(T.ceildiv(S1, t_s1v),), core_type="AIV") as i:
        s1_start = i * t_s1v
        s1_end = T.min(s1_start + t_s1v, S1)
        s1_count = s1_end - s1_start
        o_token = i
        o_workspace = o_pipe.pop(token=o_token, shape=(s1_count, D2), dtype=V_TYPE, mem_loc="GM")
        o_ub = T.alloc.ub((t_s1v, D2), V_TYPE)
        out_ub = T.alloc.ub((t_s1v, D2), C_TYPE)
        T.copy(
            o_workspace,
            o_ub[0:s1_count, 0:D2],
            workspace="workspace_o",
            workspace_slot=o_token,
            pipeline_stage=3,
            pipeline_role="update_read_workspace_o",
        )
        out_cast = T.compute.cast(o_ub[0:s1_count, 0:D2], dtype=C_TYPE)
        T.copy(out_cast, out_ub[0:s1_count, 0:D2])
        T.copy(out_ub[0:s1_count, 0:D2], o[s1_start:s1_end, 0:D2])
