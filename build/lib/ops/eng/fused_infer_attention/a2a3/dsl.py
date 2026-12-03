# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


S1, S2, D1, D2, C_TYPE, V_TYPE = T.define_symbol(6)
t_s1c, t_s1v, t_s2c, t_s2v, n_s2 = T.define_symbol(5)
CV_GROUPS, AIV_LANES = T.define_symbol(2)


@T.prim_func
def fused_infer_attention_l0(
    q: T.Tensor((S1, D1), C_TYPE),
    k: T.Tensor((D1, S2), C_TYPE),
    v: T.Tensor((S2, D2), C_TYPE),
    o: T.Tensor((S1, D2), C_TYPE),
):
    # Each lane owns a GM ping/pong pair. Keep the two phase workspaces
    # separate until an in-place S/P handoff can hold a slot through the PV read.
    # Softmax consumes scores in KV order through its previous tile's statistics.
    s_pipe = T.QueuePipe("workspace_s", shape=(t_s1c, t_s2c), dtype=V_TYPE,
                         capacity=2 * AIV_LANES, fixed_slots=True, ordered_tokens=True)
    p_pipe = T.QueuePipe("workspace_p", shape=(t_s1c, t_s2c), dtype=C_TYPE, capacity=2 * AIV_LANES, fixed_slots=True)
    o_pipe = T.QueuePipe("workspace_o", shape=(t_s1c, D2), dtype=V_TYPE, capacity=2 * AIV_LANES, fixed_slots=True)
    stats = T.QueuePipe(shape=(t_s1c, 2), dtype=V_TYPE, mem_loc="UB", capacity=2 * AIV_LANES)
    weights = T.QueuePipe(shape=(t_s1c, 2), dtype=V_TYPE, mem_loc="UB", capacity=2 * AIV_LANES)
    numerator = T.QueuePipe(shape=(t_s1c, D2), dtype=V_TYPE, mem_loc="UB", capacity=AIV_LANES)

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
        s_token = i * n_s2 + j
        T.copy(s_l0c[0:s1_count, 0:s2_count], s_pipe[0:s1_count, 0:s2_count],
               pipeline_stage=0, pipeline_role="qk_write_workspace_s")
        lane = (i // CV_GROUPS) % AIV_LANES
        local_tile = i // (CV_GROUPS * AIV_LANES) * n_s2 + j
        s_pipe.push(token=s_token, slot=2 * lane + local_tile % 2)

    with T.task("softmax", grid=(T.ceildiv(S1, t_s1c), n_s2), core_type="AIV") as (i, j):
        token = i * n_s2 + j
        rows = T.min(t_s1c, S1 - i * t_s1c)
        cols = T.min(t_s2c, S2 - j * t_s2c)
        s_pipe.pop(token=token)
        if j > 0:
            stats.pop(token=i * n_s2 + T.max(0, j - 1))
        for r in T.serial(T.ceildiv(rows, t_s1v)):
            lo = r * t_s1v
            hi = T.min(lo + t_s1v, rows)
            count = hi - lo
            scores = T.alloc.ub((t_s1v, t_s2c), V_TYPE)
            T.copy(s_pipe[lo:hi, 0:cols], scores[0:count, 0:cols],
                   pipeline_stage=1, pipeline_role="softmax_read_workspace_s")
            max_ub = T.alloc.ub((t_s1v, 1), V_TYPE)
            sum_ub = T.alloc.ub((t_s1v, 1), V_TYPE)
            for c in T.serial(T.ceildiv(cols, t_s2v)):
                start = c * t_s2v
                stop = T.min(start + t_s2v, cols)
                mx = T.compute.reduce_max(scores[0:count, start:stop], axis=-1, shape=(count, 1))
                if c > 0:
                    mx = T.compute.max(mx, max_ub[0:count, 0:1])
                T.copy(mx, max_ub[0:count, 0:1])
            if j > 0:
                prev_m = stats[lo:hi, 0:1]
                m = T.compute.max(max_ub[0:count, 0:1], prev_m)
                d = T.compute.sub(prev_m, m)
                scale = T.compute.exp(d)
                weighted_sum = T.compute.mul(stats[lo:hi, 1:2], scale)
                T.copy(weighted_sum, sum_ub[0:count, 0:1])
                T.copy(scale, weights[lo:hi, 0:1])
                T.copy(m, max_ub[0:count, 0:1])
            for c in T.serial(T.ceildiv(cols, t_s2v)):
                start = c * t_s2v
                stop = T.min(start + t_s2v, cols)
                max_bc = T.compute.broadcast(max_ub[0:count, 0:1], axis=-1, shape=(count, stop - start))
                shifted = T.compute.sub(scores[0:count, start:stop], max_bc, shape=(count, stop - start))
                exp_v = T.compute.exp(shifted)
                partial_sum = T.compute.reduce_sum(exp_v, axis=-1, shape=(count, 1))
                if c > 0 or j > 0:
                    partial_sum = T.compute.add(partial_sum, sum_ub[0:count, 0:1])
                T.copy(partial_sum, sum_ub[0:count, 0:1])
                if V_TYPE != C_TYPE:
                    prob = T.compute.cast(exp_v, dtype=C_TYPE, shape=(count, stop - start))
                    T.copy(prob, p_pipe[lo:hi, start:stop], pipeline_stage=1, pipeline_role="softmax_write_workspace_p")
                else:
                    T.copy(exp_v, p_pipe[lo:hi, start:stop], pipeline_stage=1, pipeline_role="softmax_write_workspace_p")
            if j + 1 < n_s2:
                T.copy(max_ub[0:count, 0:1], stats[lo:hi, 0:1])
                T.copy(sum_ub[0:count, 0:1], stats[lo:hi, 1:2])
            else:
                T.copy(sum_ub[0:count, 0:1], weights[lo:hi, 1:2])
        lane = (i // CV_GROUPS) % AIV_LANES
        local_tile = i // (CV_GROUPS * AIV_LANES) * n_s2 + j
        p_pipe.push(token=token, slot=2 * lane + local_tile % 2)
        if j + 1 < n_s2:
            stats.push(token=token)
        if j > 0 or j + 1 == n_s2:
            weights.push(token=token)

    with T.task("pv", grid=(T.ceildiv(S1, t_s1c), T.ceildiv(S2, t_s2c)), core_type="AIC") as (i, j):
        s1_start = i * t_s1c
        s1_end = T.min(s1_start + t_s1c, S1)
        s2_start = j * t_s2c
        s2_end = T.min(s2_start + t_s2c, S2)
        s1_count = s1_end - s1_start
        s2_count = s2_end - s2_start
        p_token = i * n_s2 + j
        p_pipe.pop(token=p_token)
        p_l1 = T.alloc.l1((t_s1c, t_s2c), C_TYPE)
        v_l1 = T.alloc.l1((t_s2c, D2), C_TYPE)
        o_l0c = T.alloc.l0c((t_s1c, D2), V_TYPE)
        T.copy(
            p_pipe[0:s1_count, 0:s2_count],
            p_l1[0:s1_count, 0:s2_count],
            pipeline_stage=2,
            pipeline_role="pv_read_workspace_p",
        )
        T.copy(v[s2_start:s2_end, 0:D2], v_l1[0:s2_count, 0:D2])
        T.compute.gemm(p_l1[0:s1_count, 0:s2_count], v_l1[0:s2_count, 0:D2], o_l0c[0:s1_count, 0:D2], init=True)
        T.copy(o_l0c[0:s1_count, 0:D2], o_pipe[0:s1_count, 0:D2],
               pipeline_stage=2, pipeline_role="pv_write_workspace_o")
        lane = (i // CV_GROUPS) % AIV_LANES
        local_tile = i // (CV_GROUPS * AIV_LANES) * n_s2 + j
        o_pipe.push(token=p_token, slot=2 * lane + local_tile % 2)

    # Each PV publishes one partial O. As in PFA UpdateVmul/Bmm2UpdateAdd,
    # rescale the previous numerator and divide only after the last KV tile.
    with T.task("update", grid=(T.ceildiv(S1, t_s1c), n_s2), core_type="AIV") as (i, j):
        token = i * n_s2 + j
        rows = T.min(t_s1c, S1 - i * t_s1c)
        o_pipe.pop(token=token)
        if j > 0:
            numerator.pop(token=i * n_s2 + T.max(0, j - 1))
        if j > 0 or j + 1 == n_s2:
            weights.pop(token=token)
        for r in T.serial(T.ceildiv(rows, t_s1v)):
            lo = r * t_s1v
            hi = T.min(lo + t_s1v, rows)
            count = hi - lo
            acc = T.alloc.ub((t_s1v, D2), V_TYPE)
            T.copy(o_pipe[lo:hi, 0:D2], acc[0:count, 0:D2], pipeline_stage=3, pipeline_role="update_read_workspace_o")
            if j > 0:
                scale = T.compute.broadcast(weights[lo:hi, 0:1], axis=-1, shape=(count, D2))
                prev = T.compute.mul(numerator[lo:hi, 0:D2], scale, shape=(count, D2))
                total = T.compute.add(prev, acc[0:count, 0:D2])
                T.copy(total, acc[0:count, 0:D2])
            if j + 1 < n_s2:
                T.copy(acc[0:count, 0:D2], numerator[lo:hi, 0:D2])
            else:
                denom = T.compute.broadcast(weights[lo:hi, 1:2], axis=-1, shape=(count, D2))
                result = T.compute.div(acc[0:count, 0:D2], denom)
                out = T.compute.cast(result, dtype=C_TYPE, shape=(count, D2))
                T.copy(out, o[i * t_s1c + lo:i * t_s1c + hi, 0:D2])
        if j + 1 < n_s2:
            numerator.push(token=token)
