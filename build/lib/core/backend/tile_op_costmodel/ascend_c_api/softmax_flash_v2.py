# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""dav-c220 FlashV2 ND/FP32 lowering (CANN 9.0 SoftmaxFlashV2).

FlashV2 returns unnormalised exp(scores - running_max), running_sum and
running_max. Normalisation belongs to FA's Vec2, after the PV accumulation.
The basic-block path mirrors softmax_flashv2_basic_block_impl.h:137-213,
471-530 and softmax_flashv2_block_reduce_impl.h:26-128.
"""
import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


def _inst(inst, repeat=1, *, reads=(), writes=(), **args):
    return CceInst(inst, dtype=DType.FP32, repeat=repeat,
                   args={"reads": list(reads), "writes": list(writes), **args})


def _barrier():
    return _inst(VInst.PIPE_BARRIER, cce_args=["PIPE_V"])


def _normal():
    return [_inst(VInst.SET_MASK_NORM), _inst(VInst.VMASK, cce_args=[-1, -1])]


def _count(count):
    return [_inst(VInst.SET_MASK_COUNT), _inst(VInst.VMASK, cce_args=[0, count])]


def _basic_reduce(m, k, *, is_sum, dst, src):
    block = VInst.VCGADD if is_sum else VInst.VCGMAX
    binary = VInst.VADD if is_sum else VInst.VMAX
    if k == 1024:
        # The source specialisation fixes splitM=8; outer tiling handles M>8.
        if m != 8:
            raise ValueError("FlashV2 K=1024 basic reduction requires splitM=8")
        return [_inst(block, 128, reads=[src], writes=["reduce_tmp"]), _barrier(),
                _inst(block, 16, reads=["reduce_tmp"], writes=["reduce_tmp"]), _barrier(),
                _inst(binary, 1, reads=["reduce_tmp"], writes=["reduce_tmp"], mask=1), _barrier(),
                _inst(block, 1, reads=["reduce_tmp"], writes=[dst])]
    if k == 512:
        return [_inst(block, m * 8, reads=[src], writes=["reduce_tmp"]), _barrier(),
                _inst(block, m, reads=["reduce_tmp"], writes=["reduce_tmp"]), _barrier(),
                _inst(block, math.ceil(m / 8), reads=["reduce_tmp"], writes=[dst])]
    if 512 < k < 1024 and k % 64 == 0:
        # BigBlockReduce handles the first 512 columns with VCG, then folds
        # each remaining 64-column group into the same temporary row.
        return [*[_inst(block, 8, reads=[src], writes=["reduce_tmp"]) for _ in range(m)],
                _barrier(),
                *[_inst(binary, k // 64 - 8, reads=[src, "reduce_tmp"], writes=["reduce_tmp"])
                  for _ in range(m)], _barrier(), _inst(block, m), _barrier(),
                _inst(block, math.ceil(m / 8), writes=[dst])]
    if k not in (64, 128, 192, 256, 320, 384, 448):
        raise NotImplementedError(f"FlashV2 basic-block K={k} needs source expansion")
    seq = []
    for _ in range(k // 64 - 1):
        seq += [_inst(binary, m, reads=[src, "reduce_tmp"], writes=["reduce_tmp"]), _barrier()]
    seq += [_inst(block, m, reads=[src if k == 64 else "reduce_tmp"], writes=["reduce_tmp"]),
            _barrier(), _inst(block, math.ceil(m / 8), reads=["reduce_tmp"], writes=[dst])]
    return seq


def _basic_chunk(m, k, update, stats_width):
    br = math.ceil(m / 8)
    sr = math.ceil(m * stats_width / 64)
    seq = [_barrier()]
    seq += _basic_reduce(m, k, is_sum=False, dst="row_max", src="scores")
    seq += [_barrier()]
    if stats_width == 8:
        seq += [_inst(VInst.VBRCB, br, reads=["row_max"], writes=["max_broadcast"]), _barrier()]
    if update:
        seq += [_inst(VInst.VCOPY, sr, reads=["in_max"], writes=["saved_max"]), _barrier(),
                _inst(VInst.VMAX, sr, reads=["in_max", "max_broadcast" if stats_width == 8 else "row_max"], writes=["max"]),
                _barrier()]
    if stats_width == 1:
        seq += [_inst(VInst.VBRCB, br, reads=["max" if update else "row_max"], writes=["max_broadcast"]), _barrier()]
    for _ in range(k // 64):
        seq.append(_inst(VInst.VSUB, m, reads=["scores", "max" if update and stats_width == 8 else "max_broadcast"],
                         writes=["shifted"], src1BlockStride=0, src1RepeatStride=1,
                         src0RepeatStride=k // 8, dstRepeatStride=k // 8))
    if update:
        seq += [_inst(VInst.VSUB, sr, reads=["saved_max", "max"], writes=["max_delta"]), _barrier(),
                _inst(VInst.VEXP, sr, reads=["max_delta"], writes=["exp_max"]), _barrier()]
    else:
        seq += [_barrier()]
    seq += [_inst(VInst.VEXP, m * k // 64, reads=["shifted"], writes=["dst"]), _barrier()]
    seq += _basic_reduce(m, k, is_sum=True, dst="tile_sum", src="dst")
    seq += [_barrier()]
    if stats_width == 8:
        seq += [_inst(VInst.VBRCB, br, reads=["tile_sum"], writes=["tile_sum_broadcast"])]
    if update:
        seq += [_barrier(), _inst(VInst.VMUL, sr, reads=["exp_max", "in_sum"], writes=["scaled_sum"]), _barrier(),
                _inst(VInst.VADD, sr, reads=["scaled_sum", "tile_sum_broadcast" if stats_width == 8 else "tile_sum"],
                      writes=["sum"])]
    return seq


def _nd_reduce(m, k, *, is_sum):
    """NewReduceLastNDImpl, including count masks and non-basic row tails."""
    block = VInst.VCGADD if is_sum else VInst.VCGMAX
    binary = VInst.VADD if is_sum else VInst.VMAX
    whole = VInst.VCADD if is_sum else VInst.VCMAX
    splits, tail = divmod(k, 64)
    seq = []
    if k < 64:
        seq += [_inst(VInst.VMASK, cce_args=[0, (1 << k) - 1]), _inst(whole, m), *_normal()]
    else:
        if k >= 512:
            seq += [_inst(block, 8) for _ in range(m)]
            if splits > 8:
                seq += [_barrier(), *[_inst(binary, splits - 8) for _ in range(m)]]
        elif k >= 128:
            seq += [_inst(binary, m)]
            if m > splits:
                for _ in range(2, splits):
                    seq += [_barrier(), _inst(binary, m)]
            elif splits > 2:
                seq += [_barrier(), *[_inst(binary, splits - 2) for _ in range(m)]]
        else:
            seq += [_inst(VInst.VCOPY, m)]
        if tail:
            # TailMax/AddImpl merge the valid final columns into the 64-wide tmp.
            seq += [_barrier(), _inst(VInst.VMASK, cce_args=[0, (1 << tail) - 1]),
                    _inst(binary, m), *_normal()]
        seq += [_barrier()]
        if m == 1:
            seq += [_inst(whole, 8)]
        else:
            seq += [*_count(m * 64), _inst(block), _barrier(), *_count(m * 8), _inst(block), *_normal()]
    if m != 1 or k <= 64:
        seq += [_barrier(), _inst(VInst.VBRCB, math.ceil(m / 8)), _barrier(),
                *_count(m * 8), _inst(VInst.VCOPY), *_normal()]
    return seq


def _generic_chunk(m, k, update, stats_width):
    seq = [_barrier(), *_nd_reduce(m, k, is_sum=False), _barrier()]
    if update:
        seq += _count(m * stats_width)
        seq += [_inst(VInst.VMAX, reads=["in_max", "row_max"], writes=["max"]), _barrier(),
                _inst(VInst.VSUB, reads=["in_max", "max"], writes=["max_delta"]), _barrier(),
                _inst(VInst.VEXP, reads=["max_delta"], writes=["exp_max"]), *_normal()]
    # GenericSubNDImpl switches to column-block traversal for K<256.
    seq += _count(m * 8 if k < 256 else k)
    for _ in range(k // 8 if k < 256 else m):
        seq += [_inst(VInst.VSUB, reads=["scores", "max" if update else "row_max"], writes=["shifted"],
                      src0BlockStride=k // 8 if k < 256 else 1,
                      src1BlockStride=1 if k < 256 else 0,
                      src0RepeatStride=k if k < 256 else 8,
                      src1RepeatStride=8 if k < 256 else 0)]
    seq += [*_normal(), _barrier(), *_count(m * k), _inst(VInst.VEXP, reads=["shifted"], writes=["dst"]), *_normal()]
    if update:
        seq += [_inst(VInst.COPY_UBUF_TO_UBUF,
                      blockCount=1, blockLen=m, bytes=m*32, src_mem=MemLoc.UB, dst_mem=MemLoc.UB)]
    seq += [_barrier(), *_nd_reduce(m, k, is_sum=True)]
    if update:
        seq += [*_count(m * stats_width),
                _inst(VInst.VMUL, reads=["in_sum", "exp_max"], writes=["scaled_sum"]), _barrier(),
                _inst(VInst.VADD, reads=["scaled_sum", "tile_sum"], writes=["sum"]), *_normal()]
    return seq


@tile_op_handler(TileOpCode.SOFTMAX_FLASH_V2, TileOpType.ASCEND_C_API, version=2, arch=ArchFamily.A2_A3)
def ascend_c_api_softmax_flash_v2(tile_op: TileOpEntity) -> TileOpLatency:
    if not tile_op.i_operand:
        raise ValueError("FlashV2 requires a source tensor")
    src = tile_op.i_operand[0]
    update = tile_op.attrs.get("is_update", False)
    if not isinstance(update, bool):
        raise TypeError("FlashV2 is_update must resolve to bool")
    if len(tile_op.o_operand) != (4 if update else 3) or len(tile_op.i_operand) < (3 if update else 1):
        raise ValueError("FlashV2 requires dst/sum/max outputs, and previous sum/max plus exp_max for update")
    if any(t.data_type_str is not DType.FP32 or t.buffer_type is not MemLoc.UB
           for t in [*tile_op.i_operand[:3 if update else 1], *tile_op.o_operand]):
        raise NotImplementedError("dav-c220 FlashV2 lowering currently supports FP32 computation and FP32 statistics in UB")
    if tile_op.attrs.get("is_data_format_nz") or tile_op.attrs.get("is_output_reduce_max"):
        raise NotImplementedError("FlashV2 NZ and outReduceMax variants require separate source lowerings")
    m, k = math.prod(src.shape[:-1]), int(src.shape[-1])
    if min(m, k) <= 0 or tile_op.o_operand[0].shape != src.shape:
        raise ValueError("FlashV2 needs positive source dimensions and matching destination shape")
    stats_width = int(tile_op.o_operand[1].shape[-1])
    if stats_width != 8:
        raise NotImplementedError("FlashV2 currently models the default 8-wide statistics config; M1 requires a separate lowering")
    stats = list(tile_op.o_operand[1:]) + (list(tile_op.i_operand[1:3]) if update else [])
    if any(list(t.shape) != [m, 8] for t in stats):
        raise ValueError("FlashV2 statistics must all have shape [M,8]")
    shape_info = tile_op.attrs.get("shape_info") or {}
    if not isinstance(shape_info, dict):
        raise TypeError("FlashV2 shape_info must resolve to a dict")
    if shape_info.get("originalSrcM", m) != m or shape_info.get("originalSrcK", k) != k:
        raise NotImplementedError("FlashV2 padded physical shapes need separate valid-column/row lowering")
    basic = tile_op.attrs.get("is_basic_block", False)
    if not isinstance(basic, bool):
        raise TypeError(f"FlashV2 is_basic_block must resolve to bool, got {basic!r}")
    if k % 8 or k > 1024:
        raise NotImplementedError("FlashV2 requires aligned physical K <= 1024; padded K needs explicit valid-column lowering")
    if basic and (m % 8 or k % 64):
        raise ValueError("FlashV2 basic block requires M%8=0 and K%64=0")
    tiling = tile_op.attrs.get("tiling") or {}
    if not isinstance(tiling, dict):
        raise TypeError("FlashV2 tiling must resolve to a dict")
    split_m = int(tiling.get("splitM", 8 if k == 1024 else m))
    if not 0 < split_m <= 255 or (basic and split_m % 8):
        raise ValueError("FlashV2 splitM must be in [1,255] and a multiple of 8 for basic blocks")
    seq = _normal()
    for row in range(0, m, split_m):
        rows = min(split_m, m-row)
        seq += (_basic_chunk if basic else _generic_chunk)(rows, k, update, stats_width)
    result = evaluate_cce_latency(tile_op, seq)
    result.metadata.update({"source": "CANN 9.0 dav-c220 SoftmaxFlashV2",
                            "lowering_version": 2,
                            "normalizes_output": False, "is_update": update,
                            "is_basic_block": basic, "split_m": split_m,
                            "stats_width": stats_width})
    return result

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._softmax_common import (
    lower_a2_softmax_like,
    lower_a5_softmax,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType


@tile_op_handler(
    TileOpCode.SOFTMAX_FLASH_V2,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=ArchFamily.A5,
)
def ascend_c_api_softmax_flash_v2_a5(tile_op: TileOpEntity) -> TileOpLatency:
    update = bool(tile_op.attrs.get("is_update", False))
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return lower_a5_softmax(tile_op, flash=True, update=update)
    return lower_a2_softmax_like(tile_op, update=update)


__all__ = ["ascend_c_api_softmax_flash_v2"]
