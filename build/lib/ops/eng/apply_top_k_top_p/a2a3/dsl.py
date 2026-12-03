# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
B, V, SURVIVORS = T.define_symbol(3)



@T.prim_func
def apply_top_k_top_p_l0(
    sorted_value: T.Tensor((B, V), dtype_x),
    y: T.Tensor((B, V), dtype_y),
):
    # 每个数据块处理 lane_rows 行；V 巨大 -> TM 取小值 -> lane_rows=1 行/块，
    # grid=(B,) 跨 40 核并行（复现「全词表固定阶段正常并行」）。
    lane_rows = T.ceildiv(TM, 2)

    # ---- 固定阶段: 全词表 per-row, 跨核并行 (KEY=0 主路径) ----
    with T.task("apply_top_k_top_p", grid=(T.ceildiv(B, lane_rows),), core_type="AIV") as chunk:
        r0 = chunk * lane_rows
        r1 = T.min(r0 + lane_rows, B)
        rc = r1 - r0

        sv = T.alloc.ub((lane_rows, V), dtype_x)
        T.copy(sorted_value[r0:r1, 0:V], sv[0:rc, 0:V])

        # stage1: softmax(sorted_value) 沿 V（数值稳定：减 max）
        sv_f32 = T.compute.cast(sv[0:rc, 0:V], dtype="float32")
        mx = T.compute.reduce_max(sv_f32, axis=-1, shape=(rc, 1))
        mx_bc = T.compute.broadcast(mx, axis=-1, shape=(rc, V))
        sh = T.compute.sub(sv_f32, mx_bc)
        ex = T.compute.exp(sh)
        sm = T.compute.reduce_sum(ex, axis=-1, shape=(rc, 1))
        sm_bc = T.compute.broadcast(sm, axis=-1, shape=(rc, V))
        prob = T.compute.div(ex, sm_bc)

        # stage2: cumsum 前缀和 (nucleus 边界) -- 真实 Sklansky 代价 (plain_cumsum, ~log2(V) 趟)
        csum = T.compute.cumsum(prob)

        # stage3: nucleus + topk 掩码 (一次比较 + 一次按位乘, 覆盖 V)
        keep = T.compute.greater_equal(csum, sm_bc)
        masked = T.compute.mul(keep, sv_f32)

        # stage4: cast 回输出精度并写回 y (与散写 task 形成 WAW -> 串行)
        out = T.compute.cast(masked, dtype=dtype_y)
        T.copy(out, y[r0:r1, 0:V])

    # ---- stage5: 逐 survivor 散写 (grid=(1,) 串行) -- 复现「屏障致无有效跨核并行」缺陷 ----
    # n = B*SURVIVORS 由 plain_scatter 按 4B 小包(pkt_param) + 标量开销一次性计费。
    # (B, SURVIVORS) UB tile 仅为承载 survivor 计数的建模抽象，不占用真实 UB 容量。
    with T.task("apply_top_k_top_p_scatter", grid=(1,), core_type="AIV") as chunk:
        surv = T.alloc.ub((B, SURVIVORS), dtype_y)
        T.scatter(surv[0:B, 0:SURVIVORS], y[0:B, 0:SURVIVORS])

