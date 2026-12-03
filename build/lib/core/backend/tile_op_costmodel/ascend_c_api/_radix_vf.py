# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""FP32 radix helpers from sort_impl.h and sort_common_utils.h (CANN 9.1)."""

from core.common.entity import DType
import math
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from .reg_api.radix import RadixRegisters
from .reg_api.continuous import build_structured_cce_inst, tensor_value
from .reg_api.local_mem_bar import lower_reg_local_mem_bar
from .cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def barrier():
    return lower_reg_local_mem_bar("VEC_STORE", "VEC_LOAD")


def segment(name, count, body, *, builder=None, **attrs):
    if builder is None:
        builder = VfSegmentBuilder()
    return build_structured_cce_inst(
        api_name="Sort",
        source_impl=name,
        terminal=VInst.VPLACEHOLDER,
        dtype=DType.FP32,
        count=count,
        repeat=(count + 63) // 64,
        repeat_stride=64,
        body=body,
        config={"source_vf_body_expanded": True, **attrs},
        builder=builder,
    )


def twiddle(src, dst, count, *, inverse=False, descending=False, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    p = RadixRegisters( builder=builder)
    r, f = p.reg, p.leaf
    m, full = p.mask("mask"), p.mask("full")
    x, tmp, sign, all_bits = [r(n) for n in ("x", "tmp", "sign", "all_bits")]
    cnt = p.scalar("count", count)
    loop = [p.update("mask", cnt, 32), p.load(x, src, "i * 64")]
    if inverse and descending:
        loop += [f("VNOT", [x], [x, m])]
    loop += [
        f("VAND", [tmp], [x, sign, m]),
        f("VCMPS", [full], [tmp, p.scalar("zero", 0), m], compare_mode="EQ" if inverse else "NE"),
        f("VSEL", [tmp], [all_bits, sign, full]),
        f("VXOR", [x], [x, tmp, m]),
    ]
    if not inverse and descending:
        loop += [f("VNOT", [x], [x, m])]
    loop += [p.store(dst, x, m, "i * 64")]
    return segment(
        "TwiddleOutData" if inverse else "TwiddleInData",
        count,
        [
            p.full("full", 32),
            p.duplicate(sign, 0x80000000, full),
            p.duplicate(all_bits, 0xFFFFFFFF, full),
            VfLoopEntity((count + 63) // 64, body=loop, name="i"),
        ],
        builder=builder,
    )


def extract_byte(p, src, output, round_index, loop_name="i"):
    """ConvertRegToWithShift(uint32): 4 loads, 4 shifts, 3 deinterleaves."""
    r, f = p.reg, p.leaf
    full = p.mask("extract_full")
    words = [r(f"word_{j}") for j in range(4)]
    halves = [r(f"half_{j}", 16) for j in range(3)]
    discarded = r("discarded_byte", 8)
    shift = p.scalar("byte_shift", round_index * 8)
    return [
        p.full("extract_full", 32),
        *[p.load(words[j], src, f"{loop_name} * 256 + {j * 64}") for j in range(4)],
        *[f("VSHRS", [word], [word, shift, full], operand_dtype="uint32") for word in words],
        f("VDINTLV", [halves[0], halves[1]], words[:2], operand_dtype="uint16"),
        f("VDINTLV", [halves[2], halves[1]], words[2:], operand_dtype="uint16"),
        f("VDINTLV", [output, discarded], [halves[0], halves[2]], operand_dtype="uint8"),
    ]


def exclusive_sum(src, keys, keys_copy, hist, count, round_index, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    p = RadixRegisters( builder=builder)
    r, f = p.reg, p.leaf
    full, mask = p.mask("full", 16), p.mask("mask", 8)
    key = r("key", 8)
    distribution = [r(f"distribution_{j}", 16) for j in range(2)]
    cumulative = [r(f"cumulative_{j}", 16) for j in range(2)]
    sums = [r(f"sum_{j}", 16) for j in range(2)]
    body = [
        p.full("full", 16),
        p.duplicate(distribution[0], 0, full),
        *[f("VMOV", [x], [distribution[0]]) for x in distribution[1:] + cumulative],
    ]
    loop = [
        p.update("mask", p.scalar("count", count), 8),
        *extract_byte(p, src, key, round_index),
        p.store(keys, key, mask, "i * 256"),
        p.store(keys_copy, key, mask, "i * 256"),
    ]
    loop += [p.hist(distribution[j], key, mask, j) for j in range(2)]
    loop += [p.hist(cumulative[j], key, mask, j, True) for j in range(2)]
    body += [VfLoopEntity((count + 255) // 256, body=loop, name="i")]
    body += [f("VSUB", [sums[j]], [cumulative[j], distribution[j], full]) for j in range(2)]
    body += [p.store(hist, sums[j], full, j * 128) for j in range(2)]
    return segment("GetExclusiveSum", count, body, radix_round=round_index, builder=builder)


def eight_bits_sort(keys, keys_copy, index8, index16, count, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    p = RadixRegisters( builder=builder)
    r, f = p.reg, p.leaf
    full, mask = p.mask("full", 8), p.mask("mask", 8)
    index, key, bucket, shift, last, shifted = [
        r(n, 8) for n in ("index", "key", "bucket", "shift", "last", "shifted")
    ]
    ar, ust = p.scalar("AR"), r("UST", 8)
    repeat = (count + 255) // 256
    init = [p.update("mask", p.scalar("init_count", count), 8), p.store(index8, bucket, mask, "j * 256")]
    body = [
        p.full("full", 8),
        f("VCI", [bucket], [p.scalar("zero", 0)], operand_dtype="int8"),
        VfLoopEntity(repeat, body=init, name="j"),
        barrier(),
        f("SPRCLR", [ar], spr="AR"),
        p.duplicate(shift, 0, full),
        p.duplicate(last, 3, full),
        f("SPRCLR", [ar], spr="AR"),
    ]
    # Preserve the source outer loop and explicitly reset its inner mask counts.
    passes = []
    loop = [
        p.update("mask", p.scalar("pass_count", count), 8),
        p.load(key, keys, "j * 256"),
        p.load(index, index8, "j * 256"),
        f("VSHR", [shifted], [key, shift, mask]),
        f("VAND", [shifted], [shifted, last, mask]),
    ]
    predicates = [p.mask(f"bucket_mask_{j}", 8) for j in range(4)]
    loop += [
        f("VCMPS", [predicates[j]], [shifted, p.scalar(f"bucket_{j}", j), mask], compare_mode="EQ")
        for j in range(4)
    ]
    for j in range(4):
        gathered = r(f"gathered_{j}", 8)
        loop += [
            f("VSQZ", [gathered, ar], [index, predicates[j], ar], gather_mode="STORE_REG"),
            f("VSTUR", [index8, ust, ar], [index8, gathered, ust, ar], address_mode="AR"),
        ]
    passes += [
        p.move_count("pass_count", count),
        VfLoopEntity(repeat, body=loop, name="j"),
        f("VSTAR", [index8, ar], [index8, ust, ar], address_mode="AR"),
        barrier(),
    ]
    selected = r("selected", 8)
    refill = [
        p.update("mask", p.scalar("refill_count", count), 8),
        p.load(key, keys_copy, "j * 256"),
        p.load(index, index8, "j * 256"),
        f("VSELR", [selected], [key, index]),
        p.store(keys, selected, mask, "j * 256"),
    ]
    passes += [
        p.move_count("refill_count", count),
        VfLoopEntity(repeat, body=refill, name="j"),
        barrier(),
        f("SPRCLR", [ar], spr="AR"),
        f("VADDS", [shift], [shift, p.scalar("two", 2), full]),
    ]
    body += [VfLoopEntity(4, body=passes, name="two_bit_pass")]
    full16 = p.mask("full16", 16)
    zero = r("zero8", 8)
    offset = r("offset", 16)
    parts = [r(f"extended_{j}", 8) for j in range(2)]
    values = [r(f"global_index_{j}", 16) for j in range(2)]
    count16 = p.scalar("index_update_count", count)
    body += [p.full("full16", 16), p.duplicate(zero, 0, full), p.duplicate(offset, 0, full16)]
    widen = [
        p.update("mask0", count16, 16),
        p.update("mask1", count16, 16),
        p.load(index, index8, "j * 256"),
        f("VINTLV", parts, [index, zero], operand_dtype="uint8"),
    ]
    widen += [f("VADD", [values[j]], [parts[j], offset, full16], operand_dtype="uint16") for j in range(2)]
    widen += [p.store(index16, values[j], p.mask(f"mask{j}", 16), f"j * 256 + {j * 128}") for j in range(2)]
    widen += [f("VADDS", [offset], [offset, p.scalar("vector_bytes", 256), full16])]
    body += [VfLoopEntity(repeat, body=widen, name="j")]
    return segment("EightBitsSort", count, body, bit_passes=4, builder=builder)


def local_sort(keys, index16, hist, local_index, count, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    p = RadixRegisters( builder=builder)
    r, f = p.reg, p.leaf
    full16, full8, mask8 = p.mask("full16", 16), p.mask("full8", 8), p.mask("mask8", 8)
    key, zero = r("key", 8), r("zero", 8)
    bucket = [r(f"bucket_{j}", 16) for j in range(2)]
    offsets = [r(f"offset_{j}", 16) for j in range(2)]
    indices = [r(f"index_{j}", 16) for j in range(2)]
    low, high = r("offset_low", 8), r("offset_high", 8)
    body = [p.full("full16", 16), p.full("full8", 8)]
    body += [
        f("VCI", [bucket[j]], [p.scalar(f"bucket_start_{j}", j * 128)], operand_dtype="int16")
        for j in range(2)
    ]
    body += [p.load(offsets[j], hist, j * 128) for j in range(2)]
    body += [p.duplicate(zero, 0, full8)]
    loop = [p.update("mask8", p.scalar("count8", count), 8), p.load(key, keys, "i * 256")]
    loop += [p.load(indices[j], index16, f"i * 256 + {j * 128}") for j in range(2)]
    loop += [f("VDINTLV", [low, high], offsets, operand_dtype="uint8")]
    dist = [r(f"distribution_{j}", 16) for j in range(2)]
    cumulative = [r(f"cumulative_{j}", 16) for j in range(2)]
    local = [r(f"local_{j}", 16) for j in range(2)]
    loop += [p.duplicate(x, 0, full16) for x in dist + cumulative]
    loop += [p.hist(dist[j], key, mask8, j) for j in range(2)]
    loop += [p.hist(cumulative[j], key, mask8, j, True) for j in range(2)]
    loop += [f("VSUB", [local[j]], [cumulative[j], dist[j], full16]) for j in range(2)]
    local_lo, local_hi = r("local_lo", 8), r("local_hi", 8)
    key_lo, key_hi = r("key_lo", 8), r("key_hi", 8)
    key_offset = [r(f"key_offset_{j}", 8) for j in range(2)]
    local_write = r("local_write", 8)
    writes = [r(f"writes_{j}", 8) for j in range(2)]
    loop += [
        f("VDINTLV", [local_lo, local_hi], local, operand_dtype="uint8"),
        f("VSELR", [key_lo], [low, key]),
        f("VSELR", [key_hi], [high, key]),
        f("VINTLV", key_offset, [key_lo, key_hi], operand_dtype="uint8"),
        f("VSELR", [local_write], [local_lo, key]),
        f("VINTLV", writes, [local_write, zero], operand_dtype="uint8"),
    ]
    ranks = [r(f"rank_{j}", 16) for j in range(2)]
    loop += [
        f("VADD", [ranks[j]], [key_offset[j], bucket[j], full16], operand_dtype="uint16") for j in range(2)
    ]
    loop += [f("VSUB", [ranks[j]], [ranks[j], writes[j], full16], operand_dtype="uint16") for j in range(2)]
    rank32, index32 = [r(f"rank32_{j}") for j in range(4)], [r(f"index32_{j}") for j in range(4)]
    loop += [
        f("VINTLV", rank32[j * 2 : j * 2 + 2], [ranks[j], zero], operand_dtype="uint16") for j in range(2)
    ]
    loop += [
        f("VINTLV", index32[j * 2 : j * 2 + 2], [indices[j], zero], operand_dtype="uint16") for j in range(2)
    ]
    for j in range(4):
        loop += [
            p.update(f"mask32_{j}", p.scalar("count32", count), 32),
            f(
                "VSCATTER",
                [local_index],
                [local_index, index32[j], rank32[j], p.mask(f"mask32_{j}")],
                index_unit="elements",
            ),
        ]
    loop += [f("VADD", [offsets[j]], [offsets[j], dist[j], full16]) for j in range(2)]
    return segment("LocalSort", count, body + [VfLoopEntity((count + 255) // 256, body=loop, name="i")], builder=builder)


def update_values(src, src_index, local_index, dst, dst_index, count, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    p = RadixRegisters( builder=builder)
    r, f = p.reg, p.leaf
    mask, offset, value, index = p.mask("mask"), r("offset"), r("value"), r("index")
    loop = [
        p.update("mask", p.scalar("count", count), 32),
        p.load(offset, local_index, "i * 64"),
        f("VGATHER2", [value], [src, offset, mask], index_unit="elements"),
        p.store(dst, value, mask, "i * 64"),
        f("VGATHER2", [index], [src_index, offset, mask], index_unit="elements"),
        p.store(dst_index, index, mask, "i * 64"),
    ]
    return segment(
        "UpdateValueAndIndexByLocalIndex", count, [VfLoopEntity((count + 63) // 64, body=loop, name="i")]
    ,    builder=builder,
    )


def lower_sort_fp32(tile_op, src, src_index, workspace, dst, dst_index, count, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    if tile_op.attrs.get("is_reuse_source", False):
        raise NotImplementedError("A5 radix Sort source reuse requires its own buffer schedule")
    if count <= 0 or count > 65535:
        raise NotImplementedError("A5 radix Sort expanded FP32 branch requires count in [1,65535]")
    aligned = ((count + 31) // 32) * 32
    required_bytes = 512 + 15 * aligned
    if math.prod(workspace.shape) * workspace.data_type_str.size < required_bytes:
        raise ValueError(f"A5 FP32 radix Sort requires at least {required_bytes} workspace bytes")

    def memory(tensor, name, bits, offset=0, size=None):
        value = tensor_value(tensor, {8: DType.UINT8, 16: DType.INT16, 32: DType.INT32}[bits], name, builder=builder)
        value = builder.update_operand(value, dtype=f'uint{bits}', offsets=tuple([offset // (bits // 8)]))
        if size is not None:
            value = builder.update_operand(value, shape=tuple([size]))
        return value

    source, target = memory(src, "src", 32), memory(dst, "dst", 32)
    source_index, target_index = memory(src_index, "src_index", 32), memory(dst_index, "dst_index", 32)
    hist = memory(workspace, "hist", 16, 0, 256)
    keys = memory(workspace, "keys", 8, 512, aligned)
    index16 = memory(workspace, "index16", 16, 512 + aligned, aligned)
    local_offset = 512 + 3 * aligned
    local_index = memory(workspace, "local_index", 32, local_offset, aligned)
    keys_copy = memory(workspace, "keys_copy", 8, local_offset, aligned)
    index8 = memory(workspace, "index8", 8, local_offset + aligned, aligned)
    temp_index = memory(workspace, "temp_index", 32, local_offset + 4 * aligned, aligned)
    temp_values = memory(workspace, "temp_values", 32, local_offset + 8 * aligned, aligned)
    descending = tile_op.attrs.get("is_descend", False)
    cce = [twiddle(source, target, count, descending=descending, builder=builder)]
    current, current_index = target, source_index
    for round_index in range(4):
        output, output_index = (temp_values, temp_index) if round_index % 2 == 0 else (target, target_index)
        cce += [
            exclusive_sum(current, keys, keys_copy, hist, count, round_index, builder=builder),
            eight_bits_sort(keys, keys_copy, index8, index16, count, builder=builder),
            local_sort(keys, index16, hist, local_index, count, builder=builder),
            update_values(current, current_index, local_index, output, output_index, count, builder=builder),
        ]
        current, current_index = output, output_index
    cce += [twiddle(target, target, count, inverse=True, descending=descending, builder=builder)]
    if tile_op.context.evaluate_cce:
        raise NotImplementedError(
            "A5 Sort radix VFs expanded; unsigned histogram/gather/scatter/AR adapter is not executable"
        )
    result = evaluate_cce_latency(tile_op, cce)
    result.metadata.update(
        source_impl="SortImpl/RADIX_SORT",
        radix_rounds=4,
        source_vf_body_expanded=True,
        workspace_bytes_required=local_offset + 12 * aligned,
    )
    return result
