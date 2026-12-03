# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""FP32 RADIX_SELECT VF bodies from topk_3510_impl.h.

The scalar histogram search remains a data-dependent dispatcher. These are
potential VF bodies, with explicit execution guards, not a fixed four-pass cost.
"""

from core.backend.vf_costmodel.entity import VfLoopEntity
from .reg_api.radix import RadixRegisters
from ._radix_vf import segment, twiddle
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def accumulate(src, hist, count, byte_num, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    p = RadixRegisters( builder=builder)
    r, f = p.reg, p.leaf
    full16, full32, mask = p.mask("full16", 16), p.mask("full32"), p.mask("mask", 8)
    histograms = [r(f"hist_{j}", 16) for j in range(2)]
    words = [r(f"word_{j}") for j in range(4)]
    shifted = [r(f"shifted_{j}") for j in range(4)]
    higher = [r(f"higher_{j}") for j in range(4)]
    predicates = [p.mask(f"predicate_{j}") for j in range(4)]
    halves = [r(f"half_{j}", 16) for j in range(3)]
    key, trash = r("key", 8), r("trash", 8)
    low, high, unused = [p.mask(n, 16) for n in ("low", "high", "unused")]
    merged, filter_mask = p.mask("merged", 8), p.mask("filtered", 8)
    threshold = p.scalar("working_threshold")
    zero = r("histogram_zero", 16)
    body = [
        p.full("full16", 16),
        p.duplicate(zero, 0, full16),
        *[f("VMOV", [h], [zero]) for h in histograms],
        p.full("full32", 32),
    ]
    loop = [p.update("mask", p.scalar("count", count), 8)]
    loop += [p.load(words[j], src, f"i * 256 + {64 * j}") for j in range(4)]
    loop += [
        f("VSHRS", [shifted[j]], [words[j], p.scalar("byte_shift", (byte_num - 1) * 8), full32])
        for j in range(4)
    ]
    loop += [
        f("VDINTLV", halves[:2], shifted[:2], operand_dtype="uint16"),
        f("VDINTLV", [halves[2], halves[1]], shifted[2:], operand_dtype="uint16"),
        f("VDINTLV", [key, trash], [halves[0], halves[2]], operand_dtype="uint8"),
    ]
    loop += [
        f("VSHRS", [higher[j]], [words[j], p.scalar("mask_shift", byte_num * 8), full32]) for j in range(4)
    ]
    loop += [f("VCMPS", [predicates[j]], [higher[j], threshold, full32], compare_mode="EQ") for j in range(4)]
    loop += [
        f("PDINTLV", [low, unused], predicates[:2], bits=16),
        f("PDINTLV", [high, unused], predicates[2:], bits=16),
        f("PDINTLV", [merged, unused], [low, high], bits=8),
        f("PAND", [filter_mask], [mask, merged, mask]),
    ]
    loop += [p.hist(histograms[j], key, filter_mask, j, True) for j in range(2)]
    body += [VfLoopEntity((count + 255) // 256, body=loop, name="i")]
    body += [p.store(hist, histograms[j], full16, j * 128) for j in range(2)]
    return segment(
        "GenerateAccumulateData",
        count,
        body,
        byte_index=byte_num,
        execution_condition=f"remainK_before_byte_{byte_num} > 0",
        scalar_result_consumer="histogram binary search updates kthValue/remainK",
        builder=builder,
    )


def gather_selected(src, dst, count, index_src=None, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    p = RadixRegisters( builder=builder)
    r, f = p.reg, p.leaf
    ar, ust = p.scalar("AR"), r("UST", 8)
    x, index, gathered = r("x"), r("index"), r("gathered")
    mask, selected = p.mask("mask"), p.mask("selected")
    threshold = p.scalar("threshold")
    body = [] if index_src is not None else [f("SPRCLR", [ar], spr="AR")]
    for comparison in ("GT", "EQ"):
        loop = [
            p.update("mask", p.scalar(f"count_{comparison}", count), 32),
            p.load(x, src, "i * 64"),
            f("VCMPS", [selected], [x, threshold, mask], compare_mode=comparison),
        ]
        if index_src is not None:
            loop += [p.load(index, index_src, "i * 64")]
        loop += [
            f(
                "VSQZ",
                [gathered, ar],
                [index if index_src is not None else x, selected, ar],
                gather_mode="STORE_REG",
            ),
            f("VSTUR", [dst, ust, ar], [dst, gathered, ust, ar], address_mode="AR"),
        ]
        body += [VfLoopEntity((count + 63) // 64, body=loop, name="i")]
    body += [f("VSTAR", [dst, ar], [dst, ust, ar], address_mode="AR"), f("SPRCLR", [ar], spr="AR")]
    return segment(
        "GatherGreaterAndEqualKIndex" if index_src is not None else "GatherGreaterAndEqualKData", count, body
    ,    builder=builder,
    )


def save_data(src, src_index, dst, dst_index, count, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    p = RadixRegisters( builder=builder)
    r = p.reg
    # CANN inlines the compile-time single-vector K copy into the following
    # twiddle VF and shares one PLT between values and indexes.
    if count <= 64:
        mask = p.mask("save_mask")
        value, index = r("data"), r("index")
        body = [
            p.update("save_mask", p.scalar("save_count", count), 32),
            p.load(value, src, 0),
            p.store(dst, value, mask, 0),
            p.load(index, src_index, 0),
            p.store(dst_index, index, mask, 0),
        ]
    else:
        body = []
        for name, source, target in (("data", src, dst), ("index", src_index, dst_index)):
            mask = p.mask(f"{name}_mask")
            value = r(name)
            loop = [
                p.update(f"{name}_mask", p.scalar(f"{name}_count", count), 32),
                p.load(value, source, "i * 64"),
                p.store(target, value, mask, "i * 64"),
            ]
            body += [VfLoopEntity((count + 63) // 64, body=loop, name="i")]
    return segment("SaveData", count, body, builder=builder)


def fuse_save_twiddle(save, twiddle):
    """CANN 9.1 O2 TopK single-vector SaveData + adjacent TwiddleOutData."""
    from dataclasses import replace
    from core.backend.vf_costmodel.entity import VfInstEntity, VfLoopEntity, VfSegmentEntity

    left, right = save.vf_entity, twiddle.vf_entity
    names = {name: f"twiddle_{name}" for name in right.values}

    def rename(node):
        if isinstance(node, VfInstEntity):
            return replace(node, src=[names[n] for n in node.src], dst=[names[n] for n in node.dst])
        if isinstance(node, VfLoopEntity):
            return replace(node, body=[rename(n) for n in node.body])
        return node

    attrs = dict(left.attrs, source_impl="SaveData+TwiddleOutData")
    for key, value in right.attrs.items():
        for prefix in ("scalar_value_", "value_initializer_"):
            if key.startswith(prefix):
                attrs[prefix + names[key[len(prefix) :]]] = value
    values = {**left.values, **{names[n]: replace(v, value_id=names[n]) for n, v in right.values.items()}}
    merged = VfSegmentEntity([*left.body, *[rename(n) for n in right.body]], attrs, left.dtype, values)
    return replace(save, vf_entity=merged)


def lower_helper(name, inputs, outputs, count, config, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    if name == "CreateVecIndex":
        p = RadixRegisters( builder=builder)
        mask = p.mask("mask")
        index = p.reg("index")
        body = [
            p.leaf("VCI", [index], [p.scalar("first", 0)], operand_dtype="int32"),
            VfLoopEntity(
                (count + 63) // 64,
                body=[
                    p.update("mask", p.scalar("count", count), 32),
                    p.store(outputs[0], index, mask, "i * 64"),
                    p.leaf("VADDS", [index], [index, p.scalar("stride", 64), mask]),
                ],
                name="i",
            ),
        ]
        return segment("CreateVecIndexCalcVci2", count, body, builder=builder)
    if name in {"TwiddleInData", "TwiddleOutData"}:
        return twiddle(
            inputs[0],
            outputs[0],
            count,
            inverse=name == "TwiddleOutData",
            descending=config.get("reverse", False),
            builder=builder,
        )
    if name == "GenerateAccumulateData":
        return accumulate(inputs[0], outputs[0], count, config["byte_index"], builder=builder)
    if name == "GatherGreaterAndEqualKData":
        return gather_selected(inputs[0], outputs[0], count, builder=builder)
    if name == "GatherGreaterAndEqualKIndex":
        return gather_selected(inputs[0], outputs[0], count, inputs[1], builder=builder)
    if name == "SaveData":
        return save_data(inputs[0], inputs[1], outputs[0], outputs[1], count, builder=builder)
    return None
