# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""CANN 9.1 PowerC310Impl::ProcessSpecialCaseForPowF and its callees."""

from core.common.entity import DType
from core.common.vinst import VInst
from .reg_api import (
    reg_value,
    scalar_value,
    mask_value,
    lower_reg_compare,
    lower_reg_compare_scalar,
    lower_reg_mask_or,
    lower_reg_mask_not,
    lower_reg_mask_xor,
    lower_reg_duplicate,
    lower_reg_and,
    lower_reg_xor,
    lower_reg_select,
    lower_reg_muls,
    lower_reg_truncate,
    lower_reg_fused_mul_dst_add,
    lower_reg_neg,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def power_special_cases(dst, base, exponent, r10, r12, two, mask, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    f, i = DType.FP32, DType.INT32
    p, q, cur = [mask_value(f, name, builder=builder) for name in ("special_p", "special_q", "special_active")]
    t, u, odd, abs_bits = [
        reg_value(f, name, builder=builder) for name in ("special_t", "special_u", "odd_exponent", "absolute_bits")
    ]

    def scalar(value, dtype=f):
        return scalar_value(f"power_constant_{dtype.name}_{value}", dtype=dtype, value=value, builder=builder)

    def cmp(target, source, value, predicate, mode="EQ", dtype=f):
        return lower_reg_compare_scalar(target, source, scalar(value, dtype), predicate, dtype, mode=mode)

    def merging_dup(target, value, predicate, dtype=f):
        node = lower_reg_duplicate(target, scalar(value, dtype), predicate, dtype, source_kind="Scalar")
        node.src.insert(0, target.value_id)
        node.name = VInst.VPLACEHOLDER.mnemonic
        node.attrs.update(
            source_op="VDUP",
            mask_merge_mode="MERGING",
            operand_dtype=dtype.name,
            reason="masked_merging_duplicate_adapter_not_implemented",
        )
        return node

    # Integer operations reinterpret FP32 bits; preserve the same register IDs.
    def bits(node):
        node.attrs.update(operand_dtype="INT32", bitcast_operands=True)
        return node

    return [
        cmp(p, exponent, 0.0, mask),
        cmp(q, base, 1.0, mask),
        lower_reg_mask_or(q, p, q, mask),
        merging_dup(dst, 1.0, q),
        lower_reg_mask_not(cur, q, mask),
        lower_reg_compare(p, base, base, mask, f, mode="NE"),
        lower_reg_compare(q, exponent, exponent, mask, f, mode="NE"),
        lower_reg_mask_or(q, p, q, cur),
        merging_dup(dst, 0x7FC00000, q, i),
        lower_reg_mask_xor(cur, q, cur, mask),
        bits(lower_reg_and(abs_bits, base, r12, cur, i)),
        bits(cmp(p, abs_bits, 0x7F800000, cur, dtype=i)),
        cmp(q, base, 0.0, cur),
        lower_reg_mask_or(p, p, q, mask),
        cmp(q, exponent, 0.0, p, "LT"),
        bits(lower_reg_xor(t, base, r10, cur, i)),
        lower_reg_select(t, t, base, q, f),
        bits(lower_reg_and(u, t, r12, cur, i)),
        lower_reg_muls(odd, exponent, scalar(0.5), mask, f),
        lower_reg_truncate(odd, odd, mask, f, round_mode="CAST_FLOOR"),
        lower_reg_fused_mul_dst_add(odd, two, exponent, mask, f),
        cmp(q, odd, 1.0, mask),
        lower_reg_select(t, t, u, q, f),
        lower_reg_select(dst, t, dst, p, f),
        lower_reg_mask_xor(cur, p, cur, mask),
        lower_reg_neg(t, dst, cur, f),
        lower_reg_select(t, t, dst, q, f),
        lower_reg_truncate(u, exponent, cur, f, round_mode="CAST_FLOOR"),
        lower_reg_compare(p, exponent, u, cur, f, mode="NE"),
        merging_dup(t, 0x7FC00000, p, i),
        cmp(q, base, 0.0, cur, "LT"),
        lower_reg_select(dst, t, dst, q, f),
        bits(cmp(p, exponent, 0x7F800000, cur, dtype=i)),
        bits(cmp(q, exponent, -8388608, cur, dtype=i)),
        lower_reg_mask_or(p, p, q, mask),
        cmp(q, base, -1.0, p),
        merging_dup(dst, 1.0, q),
    ]
