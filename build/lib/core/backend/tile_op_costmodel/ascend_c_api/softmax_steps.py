# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Ascend C VEC instruction sequences used by Ascend C SoftmaxFlashV2."""

from core.common.entity import DType, VecOpType
from core.common.tile_op_enum import TileOpCode

from core.backend.tile_op_costmodel.vector_steps import ceildiv, intrinsic_step, pipe_barrier, repeat_for_elements, shape_elements

FLOAT_NUM_PER_BLK = 8
FLOAT_REPEAT_SIZE = 64
HALF_REPEAT_SIZE = 128
SOFTMAX_FLOAT_SPECIAL_BLOCKREDUCE_LEN = 512
SOFTMAX_SPECIAL_BASICBLOCK_LEN = 1024
BRCB_BROADCAST_NUMBER = 8


def softmax_brcb_sub_steps(src_m: int, src_k: int, dtype: DType, is_basic_block: bool = False):
    """SoftmaxFlashV2M1BrcbSubImpl: ``(m,k) - (m,1)``.

    Source:
    ``softmax_flashv2_impl.h:56-89``.
    """

    src_m = int(src_m)
    src_k = int(src_k)
    split_ceil_m = ceildiv(src_m, FLOAT_NUM_PER_BLK)
    steps = [
        intrinsic_step(
            "Brcb(row -> block)",
            VecOpType.VBRCB,
            dtype,
            max(1, split_ceil_m),
            "SoftmaxFlashV2M1BrcbSubImpl",
        ),
        pipe_barrier(dtype, "SoftmaxFlashV2M1BrcbSubImpl"),
    ]

    if is_basic_block:
        split_block = max(1, src_k // FLOAT_REPEAT_SIZE)
        steps.append(intrinsic_step(
            f"Sub basic-block x{split_block}",
            VecOpType.VSUB,
            dtype,
            max(1, src_m * split_block),
            "SoftmaxFlashV2M1BrcbSubImpl<isBasicBlock=true>",
        ))
    elif src_k < 256:
        block_stride = max(1, ceildiv(src_k, FLOAT_NUM_PER_BLK))
        steps.append(intrinsic_step(
            f"Sub row-column x{block_stride}",
            VecOpType.VSUB,
            dtype,
            max(1, src_m * block_stride),
            "SoftmaxFlashV2M1BrcbSubImpl<srcK < SOFTMAX_SUB_DIV_ROW_COLUMN_SIZE>",
        ))
    else:
        steps.append(intrinsic_step(
            f"Sub per-row x{src_m}",
            VecOpType.VSUB,
            dtype,
            repeat_for_elements_for_shape_like(dtype, src_m * src_k),
            "SoftmaxFlashV2M1BrcbSubImpl<large srcK>",
        ))
    steps.append(pipe_barrier(dtype, "SoftmaxFlashV2M1BrcbSubImpl"))
    return steps


def last_axis_brcb_binary_steps(
    op_name: str,
    intrinsic: VecOpType,
    src_m: int,
    src_k: int,
    dtype: DType,
    source: str | None = None,
):
    """Generic ``(m,k) op (m,1)`` VEC source shape.

    Several Ascend C helpers materialize the row operand with Brcb before the
    binary operation. This stays VEC-only; no GM/UB copy is modeled here.
    """

    src_m = int(src_m)
    src_k = int(src_k)
    split_ceil_m = ceildiv(src_m, FLOAT_NUM_PER_BLK)
    return [
        intrinsic_step("Brcb(row -> block)", VecOpType.VBRCB, dtype, max(1, split_ceil_m), source),
        pipe_barrier(dtype, source),
        intrinsic_step(
            op_name,
            intrinsic,
            dtype,
            repeat_for_elements_for_shape_like(dtype, src_m * src_k),
            source,
        ),
        pipe_barrier(dtype, source),
    ]


def reduce_last_nd_steps(
    opcode: TileOpCode,
    src_m: int,
    src_k: int,
    dst_k: int,
    dtype: DType,
    emit_broadcast: bool,
):
    """NewReduce{Sum,Max}LastNDImpl source-shaped sequence.

    Source:
    ``softmax_common_nd_reduce.h`` and
    ``softmax_flashv2_block_reduce_impl.h``.
    """

    if opcode not in {TileOpCode.REDUCE_SUM, TileOpCode.REDUCE_MAX, TileOpCode.REDUCE_MIN}:
        raise NotImplementedError(f"not a reduce opcode: {opcode}")
    src_m = int(src_m)
    src_k = int(src_k)
    dst_k = int(dst_k)
    is_sum = opcode is TileOpCode.REDUCE_SUM
    is_max = opcode is TileOpCode.REDUCE_MAX
    whole = VecOpType.VCADD if is_sum else VecOpType.VCMAX if is_max else VecOpType.VCGMIN
    block = VecOpType.VCGADD if is_sum else VecOpType.VCGMAX if is_max else VecOpType.VCGMIN
    merge = VecOpType.VADD if is_sum else VecOpType.VMAX if is_max else VecOpType.VMIN
    name = "Sum" if is_sum else "Max" if is_max else "Min"
    steps = []

    if src_k < FLOAT_REPEAT_SIZE:
        steps.extend(_reduce_last_nd_split_steps(name, whole, src_m, dtype, "originalSrcK < FLOAT_REPEAT_SIZE"))
    else:
        if src_k >= SOFTMAX_FLOAT_SPECIAL_BLOCKREDUCE_LEN:
            steps.extend(_big_block_reduce_steps(name, block, merge, src_m, src_k, dtype))
        elif src_k >= HALF_REPEAT_SIZE:
            steps.append(intrinsic_step(
                f"{name} first two 64-wide blocks",
                merge,
                dtype,
                max(1, src_m),
                "NewReduceLastNDImpl: [128,512)",
            ))
            split_count = src_k // FLOAT_REPEAT_SIZE
            if split_count > 2:
                steps.append(intrinsic_step(
                    f"NextBlock{name}Impl x{split_count - 2}",
                    merge,
                    dtype,
                    max(1, src_m * (split_count - 2)),
                    "NextBlockAddImpl/NextBlockMaxImpl",
                ))
        else:
            steps.append(intrinsic_step(
                "FirstBlockCopyImpl",
                VecOpType.VCOPY,
                dtype,
                max(1, src_m),
                "FirstBlockCopyImpl",
            ))

        tail = src_k % FLOAT_REPEAT_SIZE
        if tail != 0:
            steps.append(pipe_barrier(dtype, "NewReduceLastNDImpl tail"))
            steps.extend(_tail_reduce_steps(name, whole, merge, src_m, dtype))
        steps.append(pipe_barrier(dtype, "NewReduceLastNDImpl before BasicBlockReduce"))
        steps.extend(_basic_block_reduce_steps(name, block, whole, merge, src_m, src_k, dst_k, dtype))

    if emit_broadcast and (src_m != 1 or src_k <= FLOAT_REPEAT_SIZE):
        steps.append(pipe_barrier(dtype, "NewReduceLastNDImpl before AlignedBroadCastImpl"))
        steps.extend(aligned_broadcast_steps(src_m, dst_k, dtype))
    return steps


def aligned_broadcast_steps(src_m: int, dst_k: int, dtype: DType):
    """AlignedBroadCastImpl from ``softmax_common_broadcast.h:109-132``."""

    src_m = int(src_m)
    dst_k = int(dst_k)
    repeat = ceildiv(src_m, BRCB_BROADCAST_NUMBER)
    steps = []
    if dst_k == BRCB_BROADCAST_NUMBER * 2:
        if src_m != 1:
            steps.append(intrinsic_step("Brcb aligned half#0", VecOpType.VBRCB, dtype, repeat, "AlignedBroadCastImpl"))
            steps.append(intrinsic_step("Brcb aligned half#1", VecOpType.VBRCB, dtype, repeat, "AlignedBroadCastImpl"))
        else:
            steps.append(intrinsic_step("Brcb one-row", VecOpType.VBRCB, dtype, repeat, "AlignedBroadCastImpl"))
            steps.append(pipe_barrier(dtype, "AlignedBroadCastImpl one-row"))
            steps.append(intrinsic_step("DataCopy UB->UB duplicate block", VecOpType.VCOPY, dtype, 1, "AlignedBroadCastImpl"))
    else:
        steps.append(intrinsic_step("Brcb aligned", VecOpType.VBRCB, dtype, repeat, "AlignedBroadCastImpl"))
    steps.append(pipe_barrier(dtype, "AlignedBroadCastImpl before Copy"))
    steps.append(intrinsic_step(
        "Copy broadcast tmp -> dst",
        VecOpType.VCOPY,
        dtype,
        max(1, ceildiv(src_m * max(dst_k, 1), FLOAT_REPEAT_SIZE)),
        "AlignedBroadCastImpl",
    ))
    return steps


def broad_cast_last_steps(src_m: int, dst_k: int, dtype: DType):
    """BroadCastLastImpl from ``softmax_common_broadcast.h:26-55``."""

    element_num_per_blk = 32 // int(dtype.size)
    repeat = max(1, int(dst_k) // max(1, element_num_per_blk))
    return [
        intrinsic_step(
            "Copy/BroadCastLastImpl",
            VecOpType.VCOPY,
            dtype,
            max(1, repeat),
            "BroadCastLastImpl",
        )
    ]


def _reduce_last_nd_split_steps(name: str, whole: VecOpType, src_m: int, dtype: DType, source: str):
    range_count = src_m // 255
    tail = src_m % 255
    steps = []
    if range_count:
        steps.append(intrinsic_step(f"WholeReduce{name} range", whole, dtype, range_count * 255, source))
    if tail:
        steps.append(intrinsic_step(f"WholeReduce{name} tail", whole, dtype, tail, source))
    return steps or [intrinsic_step(f"WholeReduce{name}", whole, dtype, max(1, src_m), source)]


def _big_block_reduce_steps(name: str, block: VecOpType, merge: VecOpType, src_m: int, src_k: int, dtype: DType):
    split_count = max(1, src_k // FLOAT_REPEAT_SIZE)
    if src_k in {SOFTMAX_FLOAT_SPECIAL_BLOCKREDUCE_LEN, SOFTMAX_SPECIAL_BASICBLOCK_LEN}:
        return _special_basic_block_steps(name, block, merge, src_m, src_k, dtype)
    return [
        intrinsic_step(f"BigBlockReduce{name}: block reduce", block, dtype, max(1, src_m * split_count), "BigBlockReduce"),
        pipe_barrier(dtype, "BigBlockReduce"),
        intrinsic_step(f"BigBlockReduce{name}: merge", merge, dtype, max(1, src_m * max(1, split_count - 1)), "BigBlockReduce"),
    ]


def _special_basic_block_steps(name: str, block: VecOpType, merge: VecOpType, src_m: int, src_k: int, dtype: DType):
    split_ceil_m = ceildiv(src_m, FLOAT_NUM_PER_BLK)
    if src_k == SOFTMAX_FLOAT_SPECIAL_BLOCKREDUCE_LEN:
        return [
            intrinsic_step(f"SpecialBasicBlock{name}: [m,512]->[m,64]", block, dtype, max(1, src_m * FLOAT_NUM_PER_BLK), "SpecialBasicBlock"),
            pipe_barrier(dtype, "SpecialBasicBlock"),
            intrinsic_step(f"SpecialBasicBlock{name}: [m,64]->[m,8]", block, dtype, max(1, src_m), "SpecialBasicBlock"),
            pipe_barrier(dtype, "SpecialBasicBlock"),
            intrinsic_step(f"SpecialBasicBlock{name}: [m,8]->[m,1]", block, dtype, max(1, split_ceil_m), "SpecialBasicBlock"),
        ]
    return [
        intrinsic_step(f"SpecialBasicBlock{name}: [m,1024]->[m,128]", block, dtype, max(1, 2 * FLOAT_REPEAT_SIZE), "SpecialBasicBlock"),
        pipe_barrier(dtype, "SpecialBasicBlock"),
        intrinsic_step(f"SpecialBasicBlock{name}: [m,128]->[m,16]", block, dtype, max(1, 2 * FLOAT_NUM_PER_BLK), "SpecialBasicBlock"),
        pipe_barrier(dtype, "SpecialBasicBlock"),
        intrinsic_step(f"SpecialBasicBlock{name}: pair merge", merge, dtype, max(1, src_m), "SpecialBasicBlock"),
        pipe_barrier(dtype, "SpecialBasicBlock"),
        intrinsic_step(f"SpecialBasicBlock{name}: final block reduce", block, dtype, 1, "SpecialBasicBlock"),
    ]


def _tail_reduce_steps(name: str, whole: VecOpType, merge: VecOpType, src_m: int, dtype: DType):
    return [
        intrinsic_step(f"Tail{name}Impl WholeReduce", whole, dtype, max(1, src_m), "TailAddImpl/TailMaxImpl"),
        pipe_barrier(dtype, "TailAddImpl/TailMaxImpl"),
        intrinsic_step(f"Tail{name}Impl merge", merge, dtype, max(1, src_m), "TailAddImpl/TailMaxImpl"),
    ]


def _basic_block_reduce_steps(
    name: str,
    block: VecOpType,
    whole: VecOpType,
    merge: VecOpType,
    src_m: int,
    src_k: int,
    dst_k: int,
    dtype: DType,
):
    if src_m == 1:
        steps = [intrinsic_step(f"BasicBlockReduce{name}: WholeReduce", whole, dtype, 8, "BasicBlockReduce")]
        if dst_k == 16:
            steps.append(pipe_barrier(dtype, "BasicBlockReduce dstK==16"))
            steps.append(intrinsic_step("DataCopy duplicate reduce block", VecOpType.VCOPY, dtype, 1, "BasicBlockReduce"))
        return steps
    return [
        intrinsic_step(f"BasicBlockReduce{name}: first block reduce", block, dtype, max(1, src_m), "BasicBlockReduce"),
        pipe_barrier(dtype, "BasicBlockReduce"),
        intrinsic_step(
            f"BasicBlockReduce{name}: second block reduce",
            block,
            dtype,
            max(1, ceildiv(src_m, FLOAT_NUM_PER_BLK)),
            "BasicBlockReduce",
        ),
    ]


def repeat_for_elements_for_shape_like(dtype: DType, elements: int) -> int:
    # Softmax source paths are float VEC paths; this helper keeps local sequence
    # generation independent from ArcConfig. The runtime costmodel will still use
    # the architecture-specific repeat size for ordinary elementwise ops.
    return max(1, ceildiv(elements * int(dtype.size), 256))


def softmax_no_update_float_steps(src_m: int, src_k: int, dtype: DType = DType.FP32):
    split_size = int(src_m) * int(src_k)
    return (
        reduce_last_nd_steps(TileOpCode.REDUCE_MAX, src_m, src_k, 1, dtype, emit_broadcast=True)
        + [pipe_barrier(dtype, "SoftmaxFlashV2NoUpdateImpl")]
        + softmax_brcb_sub_steps(src_m, src_k, dtype)
        + [
            pipe_barrier(dtype, "SoftmaxFlashV2NoUpdateImpl"),
            intrinsic_step("Exp", VecOpType.VEXP, dtype, repeat_for_elements_for_shape_like(dtype, split_size), "SoftmaxFlashV2NoUpdateImpl"),
            pipe_barrier(dtype, "SoftmaxFlashV2NoUpdateImpl"),
        ]
        + reduce_last_nd_steps(TileOpCode.REDUCE_SUM, src_m, src_k, 1, dtype, emit_broadcast=True)
    )


def softmax_update_float_steps(src_m: int, src_k: int, dtype: DType = DType.FP32):
    split_size = int(src_m) * int(src_k)
    reduce_size = int(src_m)
    return (
        reduce_last_nd_steps(TileOpCode.REDUCE_MAX, src_m, src_k, 1, dtype, emit_broadcast=True)
        + [
            pipe_barrier(dtype, "SoftmaxFlashV2UpdateImpl"),
            intrinsic_step("Max(inMax,currentMax)", VecOpType.VMAX, dtype, max(1, reduce_size), "SoftmaxFlashV2UpdateImpl"),
            pipe_barrier(dtype, "SoftmaxFlashV2UpdateImpl"),
            intrinsic_step("Sub(inMax,max)", VecOpType.VSUB, dtype, max(1, reduce_size), "SoftmaxFlashV2UpdateImpl"),
            pipe_barrier(dtype, "SoftmaxFlashV2UpdateImpl"),
            intrinsic_step("Exp(expMax)", VecOpType.VEXP, dtype, max(1, reduce_size), "SoftmaxFlashV2UpdateImpl"),
        ]
        + softmax_brcb_sub_steps(src_m, src_k, dtype)
        + [
            pipe_barrier(dtype, "SoftmaxFlashV2UpdateImpl"),
            intrinsic_step("Exp(x-max)", VecOpType.VEXP, dtype, repeat_for_elements_for_shape_like(dtype, split_size), "SoftmaxFlashV2UpdateImpl"),
            pipe_barrier(dtype, "SoftmaxFlashV2UpdateImpl"),
        ]
        + reduce_last_nd_steps(TileOpCode.REDUCE_SUM, src_m, src_k, 1, dtype, emit_broadcast=True)
        + [
            intrinsic_step("Mul(expMax,inExpSum)", VecOpType.VMUL, dtype, max(1, reduce_size), "SoftmaxFlashV2UpdateImpl"),
            pipe_barrier(dtype, "SoftmaxFlashV2UpdateImpl"),
            intrinsic_step("Add(sum)", VecOpType.VADD, dtype, max(1, reduce_size), "SoftmaxFlashV2UpdateImpl"),
        ]
    )
