# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-closed CANN 9.1 dav_3510 normalization helpers (FP32, R <= 64)."""

from core.common.entity import DType
from .reg_api.continuous import indexed_tensor_value
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from .reg_api import (
    build_structured_cce_inst,
    evaluate_structured_segment,
    reg_value,
    scalar_value,
    mask_value,
    lower_reg_create_mask,
    lower_reg_update_mask,
    lower_reg_load_align,
    lower_reg_store_align,
    lower_reg_duplicate,
    lower_reg_adds,
    lower_reg_sub,
    lower_reg_mul,
    lower_reg_muls,
    lower_reg_div,
    lower_reg_sqrt,
    lower_reg_reduce_sum,
    lower_reg_compare_scalar,
    lower_reg_select,
    lower_reg_mul_add_dst,
    lower_reg_fused_mul_dst_add,
    lower_reg_local_mem_bar,
    lower_source_instruction,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder

F32 = DType.FP32


def view(tensor, name, offset, count, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    value = indexed_tensor_value(tensor, offset, name=name, builder=builder)
    value = builder.update_operand(value, shape=tuple([count]))
    return value


def rsqrt_refinement(dst, src, mask, prefix, constants=None, *, builder=None):
    """normalize_3510_impl.h::RsqrtUtil, including zero/infinity selection."""
    if builder is None:
        builder = VfSegmentBuilder()
    names = ("one", "zero", "inf", "r", "y", "s", "t", "n15", "n1", "n05")
    one, zero, inf, r, y, s, t, n15, n1, n05 = [reg_value(F32, f"{prefix}_{n}", builder=builder) for n in names]
    cmp = mask_value(F32, f"{prefix}_compare", builder=builder)

    def constant(value):
        return scalar_value(f"{prefix}_constant_{value}", dtype=F32, value=value, builder=builder)

    nodes = []
    if constants is None:
        constants = [one, inf, zero, n15, n05]
        for target, value in zip(constants, (1.0, float("inf"), 0.0, 1.5, 0.5)):
            nodes.append(lower_reg_duplicate(target, constant(value), mask, F32, source_kind="Scalar"))
    one, inf, zero, constant15, n05 = constants
    # VMULA is destructive. The compiler shares constants but emits VMOV
    # into the two per-iteration accumulators before they are overwritten.
    nodes.extend(
        [
            lower_source_instruction(
                "Reg::Move",
                "VMOV",
                src=[constant15],
                dst=[n15],
                reason="register_move_not_supported_by_vfsimulator",
            ),
            lower_source_instruction(
                "Reg::Move", "VMOV", src=[one], dst=[s], reason="register_move_not_supported_by_vfsimulator"
            ),
        ]
    )
    nodes.extend(
        [
            lower_reg_div(r, one, src, mask, F32),
            lower_reg_sqrt(y, r, mask, F32),
            lower_reg_muls(t, src, constant(-0.5), mask, F32),
            lower_reg_mul(t, t, y, mask, F32),
            lower_reg_mul_add_dst(n15, t, y, mask, F32),
            lower_reg_mul(y, y, n15, mask, F32),
            lower_reg_muls(n1, src, constant(-1.0), mask, F32),
            lower_reg_mul_add_dst(s, n1, r, mask, F32),
            lower_reg_muls(n1, y, constant(-1.0), mask, F32),
            lower_reg_mul_add_dst(r, n1, y, mask, F32),
            lower_reg_mul_add_dst(s, src, r, mask, F32),
            lower_reg_mul(s, s, y, mask, F32),
            lower_reg_mul_add_dst(y, s, n05, mask, F32),
            lower_reg_compare_scalar(cmp, src, constant(float("inf")), mask, F32, mode="EQ"),
            lower_reg_select(dst, zero, y, cmp, F32),
            lower_reg_compare_scalar(cmp, src, constant(0.0), mask, F32, mode="EQ"),
            lower_reg_select(dst, inf, dst, cmp, F32),
        ]
    )
    return nodes


def mean_variance_64(tile_op, src, mean, variance, a, r, rwp, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    active, full, one = [mask_value(F32, n, builder=builder) for n in ("active", "full", "one")]
    x, scaled, total, mean_reg, variance_reg = [
        reg_value(F32, n, builder=builder) for n in ("x", "scaled", "total", "mean", "variance")
    ]
    count = scalar_value("count", value=r, builder=builder)
    k2rec = scalar_value("k2Rec", dtype=F32, value=tile_op.attrs.get("k2_rec", 1.0), builder=builder)
    k2rrec = scalar_value("k2RRec", dtype=F32, value=tile_op.attrs.get("k2_r_rec", 1.0 / r), builder=builder)
    mean_mem = view(mean, "mean_ub", "rows", 1, builder=builder)
    var_mem = view(variance, "variance_ub", "rows", 1, builder=builder)
    row = [
        lower_reg_load_align(x, view(src, "input_ub", f"rows * {rwp}", 64, builder=builder)),
        lower_reg_muls(scaled, x, k2rec, active, F32),
        lower_reg_reduce_sum(total, scaled, active, F32),
        lower_reg_muls(mean_reg, total, k2rrec, one, F32),
        lower_reg_store_align(mean_mem, mean_reg, one, store_dist="DIST_FIRST_ELEMENT_B32"),
        lower_reg_duplicate(mean_reg, mean_reg, full, F32, source_kind="RegTensor"),
        lower_reg_sub(x, x, mean_reg, full, F32),
        lower_reg_mul(x, x, x, full, F32),
        lower_reg_muls(x, x, k2rec, full, F32),
        lower_reg_reduce_sum(total, x, active, F32),
        lower_reg_muls(variance_reg, total, k2rrec, one, F32),
        lower_reg_store_align(var_mem, variance_reg, one, store_dist="DIST_FIRST_ELEMENT_B32"),
    ]
    return build_structured_cce_inst(
        api_name="LayerNorm",
        source_impl="ComputeMeanVariance64VF",
        terminal=VInst.VCADD,
        dtype=F32,
        count=a * r,
        repeat=a,
        repeat_stride=64,
        body=[
            lower_reg_update_mask(active, count, F32),
            lower_reg_create_mask(full, F32),
            lower_reg_create_mask(one, F32, pattern="VL1"),
            VfLoopEntity(a, body=row, name="rows"),
        ],
        config={"a_length": a, "r_length": r, "r_length_with_padding": rwp},
        builder=builder,
    )


def normalize_64(tile_op, mean, variance, src, gamma, beta, output, rstd, a, r, rwp, *, builder=None):
    """Even-A paired rows: preserve the two halves and the store/load membar."""
    if builder is None:
        builder = VfSegmentBuilder()
    half = a // 2
    full, one, active = [mask_value(F32, n, builder=builder) for n in ("full", "one", "active")]
    eps = scalar_value("epsilon", dtype=F32, value=tile_op.attrs.get("epsilon", 1e-5), builder=builder)
    variances = [reg_value(F32, f"variance_{i}", builder=builder) for i in range(2)]
    rstds = [reg_value(F32, f"rstd_{i}", builder=builder) for i in range(2)]
    means = [reg_value(F32, f"mean_{i}", builder=builder) for i in range(2)]
    xs = [reg_value(F32, f"x_{i}", builder=builder) for i in range(2)]
    ys = [reg_value(F32, f"y_{i}", builder=builder) for i in range(2)]
    stats = [view(rstd, f"rstd_store_{i}", f"paired_rstd + {i * half}", 1, builder=builder) for i in range(2)]
    constants = [reg_value(F32, f"rsqrt_const_{i}", builder=builder) for i in range(5)]
    constant_nodes = [
        lower_reg_duplicate(
            target, scalar_value(f"rsqrt_scalar_{i}", dtype=F32, value=value, builder=builder), full, F32, source_kind="Scalar"
        )
        for i, (target, value) in enumerate(zip(constants, (1.0, float("inf"), 0.0, 1.5, 0.5)))
    ]
    rstd_body = [
        lower_reg_load_align(
            variances[i],
            view(variance, f"variance_ub_{i}", f"paired_rstd + {i * half}", 1, builder=builder),
            load_dist="DIST_BRC_B32",
        )
        for i in range(2)
    ]
    rstd_body += [lower_reg_adds(v, v, eps, full, F32) for v in variances]
    for i in range(2):
        rstd_body += rsqrt_refinement(rstds[i], variances[i], full, f"refine_{i}", constants, builder=builder)
    rstd_body += [
        lower_reg_store_align(stats[i], rstds[i], one, store_dist="DIST_FIRST_ELEMENT_B32") for i in range(2)
    ]
    row = [
        lower_reg_load_align(
            rstds[i],
            view(rstd, f"rstd_load_{i}", f"paired_normalize + {i * half}", 1, builder=builder),
            load_dist="DIST_BRC_B32",
        )
        for i in range(2)
    ]
    row += [
        lower_reg_load_align(
            means[i],
            view(mean, f"mean_load_{i}", f"paired_normalize + {i * half}", 1, builder=builder),
            load_dist="DIST_BRC_B32",
        )
        for i in range(2)
    ]
    # One R repeat: count is reinitialized for each pair; updated scalar is dead.
    update = lower_reg_update_mask(active, scalar_value("row_count", value=r, builder=builder), F32)
    update.dst[1] = scalar_value("row_count_after_plt", builder=builder).value_id
    inner = [update]
    inner += [
        lower_reg_load_align(xs[i], view(src, f"x_ub_{i}", f"(paired_normalize + {i * half}) * {rwp}", 64, builder=builder))
        for i in range(2)
    ]
    g, b = reg_value(F32, "gamma", builder=builder), reg_value(F32, "beta", builder=builder)
    no_g, no_b = tile_op.attrs.get("is_no_gamma", False), tile_op.attrs.get("is_no_beta", False)
    if not no_g:
        inner.append(lower_reg_load_align(g, view(gamma, "gamma_ub", 0, 64, builder=builder)))
    if not no_b:
        inner.append(lower_reg_load_align(b, view(beta, "beta_ub", 0, 64, builder=builder)))
    for i in range(2):
        inner += [
            lower_reg_sub(ys[i], xs[i], means[i], active, F32),
            lower_reg_mul(ys[i], ys[i], rstds[i], active, F32),
        ]
    for i in range(2):
        if not no_g and not no_b:
            inner.append(lower_reg_fused_mul_dst_add(ys[i], g, b, full, F32))
        elif not no_g:
            inner.append(lower_reg_mul(ys[i], ys[i], g, active, F32))
        elif not no_b:
            from .reg_api.add import lower_reg_add

            inner.append(lower_reg_add(ys[i], ys[i], b, active, F32))
    inner += [
        lower_reg_store_align(
            view(output, f"output_ub_{i}", f"(paired_normalize + {i * half}) * {rwp}", 64, builder=builder), ys[i], active
        )
        for i in range(2)
    ]
    row.append(VfLoopEntity(1, body=inner, name="r_repeats"))
    if tile_op.context.evaluate_cce:
        raise NotImplementedError(
            "A5 Normalize expanded FP32 R<=64 VF requires VSQRT/VMULA/VMADD and predicate backend support"
        )
    return evaluate_structured_segment(
        tile_op,
        api_name="Normalize",
        source_impl="NormalizeVFImpl",
        terminal=VInst.VMUL,
        dtype=F32,
        count=a * r,
        repeat=a,
        repeat_stride=64,
        body=[
            lower_reg_create_mask(full, F32),
            lower_reg_create_mask(one, F32, pattern="VL1"),
            *(constant_nodes if half else []),
            VfLoopEntity(half, body=rstd_body, name="paired_rstd"),
            lower_reg_local_mem_bar("VEC_STORE", "VEC_LOAD"),
            VfLoopEntity(half, body=row, name="paired_normalize"),
            lower_reg_local_mem_bar("VEC_STORE", "VEC_LOAD"),
        ],
        config={
            "a_length": a,
            "r_length": r,
            "r_length_with_padding": rwp,
            "paired_rows": half,
            "tail_rows": 0,
            "source_closed": True,
        },
        builder=builder,
    )
