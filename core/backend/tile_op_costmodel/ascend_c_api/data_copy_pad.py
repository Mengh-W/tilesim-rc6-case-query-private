# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child, operand_dtype
from core.backend.tile_op_costmodel.ascend_c_api._common import evaluate_transfer_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CceHardEvent
from core.common.entity import CoreType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.DATA_COPY_PAD, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_data_copy_pad(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_data_copy_pad` 的职责。"""
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("DataCopyPad requires exactly one source and one destination")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    transport = tile_op.attrs.get("transport", "local")
    if transport not in {"local", "remote_window"}:
        raise ValueError(f"DataCopyPad transport {transport!r} is not modeled")
    dynamic_copy_attrs = {
        key: tile_op.attrs.get(key)
        for key in ("block_count", "block_len", "src_stride", "dst_stride")
        if tile_op.attrs.get(key) is not None and not isinstance(tile_op.attrs.get(key), int)
    }
    if transport == "remote_window":
        raise NotImplementedError("Remote Window transfer service is unpriced; structural DSL only")
    if dynamic_copy_attrs:
        raise NotImplementedError(f"Unresolved dynamic copy attributes: {sorted(dynamic_copy_attrs)}")
    if tile_op.attrs.get("atomic", False):
        raise NotImplementedError("Atomic copy conflict service is unpriced; structural DSL only")
    if src.data_type_str is not dst.data_type_str:
        raise ValueError("DataCopyPad source and destination dtype must match")
    if tile_op.attrs.get("padding_mode", "Normal") not in {"Normal", "Compact"}:
        raise ValueError("DataCopyPad padding_mode must be Normal or Compact")
    overload = tile_op.attrs.get("overload", "params")
    if overload not in {"params", "ext_params", "nd2nz"}:
        raise NotImplementedError(f"DataCopyPad overload {overload!r} is not modeled")

    dtype = operand_dtype(tile_op)
    prefix = "B8" if dtype.size == 1 else "B16" if dtype.size == 2 else "B32"
    inst_by_path = {
        (MemLoc.GM, MemLoc.UB): getattr(VInst, f"COPY_GM_TO_UBUF_ALIGN_{prefix}"),
        (MemLoc.UB, MemLoc.GM): getattr(VInst, f"COPY_UBUF_TO_GM_ALIGN_{prefix}"),
    }
    inst = inst_by_path.get((src.buffer_type, dst.buffer_type))
    if src.buffer_type is MemLoc.GM and dst.buffer_type is MemLoc.L1:
        if arch is ArchFamily.A5:
            return _lower_a5_gm_to_l1_pad(tile_op, dtype)
        raise NotImplementedError("DataCopyPad GM->L1 is only captured for dav_c310/A5")
    if src.buffer_type is MemLoc.UB and dst.buffer_type is MemLoc.L1 and overload == "nd2nz":
        return _lower_ub_to_l1_pad(tile_op, dtype)
    if MemLoc.L1 in {src.buffer_type, dst.buffer_type}:
        raise NotImplementedError(
            f"DataCopyPad {src.buffer_type.value}->{dst.buffer_type.value} is unsupported"
        )
    if inst is None:
        raise NotImplementedError(
            f"DataCopyPad A2/A3 path {src.buffer_type.value}->{dst.buffer_type.value} is not modeled"
        )

    shape = dst.shape if dst.buffer_type is MemLoc.GM else src.shape
    default_count = math.prod(shape[:-1]) if len(shape) > 1 else 1
    default_len = (shape[-1] if shape else 1) * dtype.size
    args = {
        "blockCount": _attr_or_default(tile_op, "block_count", default_count),
        "blockLen": _attr_or_default(tile_op, "block_len", default_len),
        "srcStride": _attr_or_default(tile_op, "src_stride", 0),
        "dstStride": _attr_or_default(tile_op, "dst_stride", 0),
        "leftPadding": tile_op.attrs.get("left_padding", 0),
        "rightPadding": tile_op.attrs.get("right_padding", 0),
        "isPad": tile_op.attrs.get("is_pad", False),
        "paddingValue": tile_op.attrs.get("padding_value", 0),
        "paddingMode": tile_op.attrs.get("padding_mode", "Normal"),
        "src_mem": src.buffer_type,
        "dst_mem": dst.buffer_type,
        "core_count": tile_op.context.core_num,
    }
    if dtype.size == 8 and src.buffer_type is MemLoc.GM:
        # dav_c220 uses the b32 intrinsic for 64-bit data and expresses pad
        # counts in 32-bit lanes.
        args["leftPadding"] *= 2
        args["rightPadding"] *= 2
    for name in ("blockCount", "blockLen", "srcStride", "dstStride", "leftPadding", "rightPadding"):
        if not isinstance(args[name], int) or args[name] < 0:
            raise ValueError(f"DataCopyPad {name} must be a non-negative int")
    if not isinstance(args["isPad"], bool):
        raise TypeError("DataCopyPad is_pad must be bool")
    args["bytes"] = args["blockCount"] * args["blockLen"]
    if arch is ArchFamily.A5:
        _add_a5_align_v2_args(args, dtype, src.buffer_type, dst.buffer_type)
    cce_list = []
    if src.buffer_type is MemLoc.GM and args["isPad"]:
        cce_list.append(CceInst(VInst.SET_MOV_PAD_VAL, dtype=dtype,
                                args={"cce_args": [args["paddingValue"]]}))
    cce_list.append(CceInst(inst, dtype=dtype, repeat=args["blockCount"], args=args))
    result = evaluate_transfer_latency(tile_op, cce_list)
    if tile_op.attrs.get("atomic", False):
        result.metadata.update({
            "atomic": True,
            "atomic_conflict_cost_status": "UNPRICED",
            "atomic_conflict_key": "source-defined output address",
        })
    return result


def _lower_a5_gm_to_l1_pad(tile_op: TileOpEntity, dtype) -> TileOpLatency:
    """下沉a5 gm to l1 pad相关内容。"""
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    shape = dst.shape
    default_count = math.prod(shape[:-1]) if len(shape) > 1 else 1
    default_len = (shape[-1] if shape else 1) * dtype.size
    padding_mode = tile_op.attrs.get("padding_mode", "Normal")
    left_padding = _attr_or_default(tile_op, "left_padding", 0)
    right_padding = _attr_or_default(tile_op, "right_padding", 0)
    block_len = _attr_or_default(tile_op, "block_len", default_len)
    if padding_mode == "Compact":
        left_padding = 0
        right_padding = 0
    if dtype.size == 8:
        left_padding *= 2
        right_padding *= 2
    args = {
        "blockCount": _attr_or_default(tile_op, "block_count", default_count),
        "blockLen": block_len,
        "srcStride": _attr_or_default(tile_op, "src_stride", 0),
        "dstStride": _attr_or_default(tile_op, "dst_stride", 0),
        "leftPadding": left_padding,
        "rightPadding": right_padding,
        "isPad": tile_op.attrs.get("is_pad", False),
        "paddingValue": tile_op.attrs.get("padding_value", 0),
        "paddingMode": padding_mode,
        "src_mem": src.buffer_type,
        "dst_mem": dst.buffer_type,
        "bytes": _attr_or_default(tile_op, "block_count", default_count) * block_len,
        "core_type": CoreType.AIC,
        "core_count": tile_op.context.core_num,
    }
    for name in ("blockCount", "blockLen", "srcStride", "dstStride", "leftPadding", "rightPadding"):
        if not isinstance(args[name], int) or args[name] < 0:
            raise ValueError(f"DataCopyPad {name} must be a non-negative int")
    if not isinstance(args["isPad"], bool):
        raise TypeError("DataCopyPad is_pad must be bool")
    _add_a5_align_v2_args(args, dtype, src.buffer_type, dst.buffer_type)
    cce_list = []
    if args["isPad"]:
        cce_list.append(CceInst(VInst.SET_MOV_PAD_VAL, dtype=dtype, args={"cce_args": [args["paddingValue"]]}))
    cce_list.append(CceInst(VInst.COPY_GM_TO_CBUF, dtype=dtype, repeat=args["blockCount"], args=args))
    return evaluate_transfer_latency(tile_op, cce_list)


def _add_a5_align_v2_args(args: dict, dtype, src_mem: MemLoc, dst_mem: MemLoc) -> None:
    burst_length = args["blockLen"]
    args["align_v2"] = True
    args["burstLength"] = burst_length
    if src_mem is MemLoc.GM:
        args["srcStrideBytes"] = args["srcStride"] + burst_length
        if args.get("paddingMode", "Normal") == "Compact":
            args["dstStrideBytes"] = burst_length
        else:
            intrinsic_lane_scale = 2 if dtype.size == 8 else 1
            pad_bytes = (
                (args["leftPadding"] + args["rightPadding"])
                // intrinsic_lane_scale
                * dtype.size
            )
            args["dstStrideBytes"] = math.ceil(
                (args["dstStride"] * 32 + burst_length + pad_bytes) / 32
            ) * 32
    elif dst_mem is MemLoc.GM:
        args["srcStrideBytes"] = (
            burst_length
            if args.get("paddingMode", "Normal") == "Compact"
            else math.ceil((args["srcStride"] * 32 + burst_length) / 32) * 32
        )
        args["dstStrideBytes"] = args["dstStride"] + burst_length


def _lower_ub_to_l1_pad(tile_op: TileOpEntity, dtype) -> TileOpLatency:
    """下沉ub to l1 pad相关内容。"""
    n_value = _required_int(tile_op, "n_value")
    d_value = _required_int(tile_op, "d_value")
    default_bytes = n_value * d_value * dtype.size
    block_count = _attr_or_default(tile_op, "block_count", 1)
    block_len = _attr_or_default(tile_op, "block_len", default_bytes)
    byte_count = block_count * block_len
    stage = {
        "blockCount": block_count, "blockLen": block_len,
        "srcStride": _attr_or_default(tile_op, "src_stride", 0),
        "dstStride": _attr_or_default(tile_op, "dst_stride", 0), "bytes": byte_count,
        "src_mem": MemLoc.UB, "dst_mem": MemLoc.GM,
        "core_type": CoreType.AIV, "core_count": tile_op.context.core_num,
    }
    cce_list = []
    for event in (CceHardEvent.V_MTE3,):
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_FLAG,
                                    attrs={"event": event, "event_id": 0}).cce_list)
        cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG,
                                    attrs={"event": event, "event_id": 0}).cce_list)
    suffix = "B8" if dtype.size == 1 else "B16" if dtype.size == 2 else "B32"
    cce_list.append(CceInst(getattr(VInst, f"COPY_UBUF_TO_GM_ALIGN_{suffix}"),
                            dtype=dtype, repeat=block_count, args=stage))
    nd_num = _attr_or_default(tile_op, "nd_num", 1)
    src_d_value = _attr_or_default(tile_op, "src_d_value", d_value)
    src_nd_matrix_stride = _attr_or_default(
        tile_op, "src_nd_matrix_stride", n_value * src_d_value
    )
    dst_nz_n_stride = _attr_or_default(tile_op, "dst_nz_n_stride", 1)
    dst_nz_c0_stride = _attr_or_default(tile_op, "dst_nz_c0_stride", n_value)
    dst_nz_matrix_stride = _attr_or_default(
        tile_op, "dst_nz_matrix_stride", n_value * d_value
    )
    mte2_nz_para = (
        (dst_nz_matrix_stride * dtype.size // 32) << 48
        | dst_nz_c0_stride << 32
        | dst_nz_n_stride << 16
        | nd_num
    )
    cce_list.append(CceInst(
        VInst.SET_MTE2_NZ_PARA, args={"cce_args": [mte2_nz_para]}
    ))
    l1_args = dict(
        stage,
        src_mem=MemLoc.GM,
        dst_mem=MemLoc.L1,
        core_type=CoreType.AIC,
        ndNum=nd_num,
        nValue=n_value,
        dValue=d_value,
        srcDValue=src_d_value,
        srcNdMatrixStride=src_nd_matrix_stride,
        dstNzNStride=dst_nz_n_stride,
        dstNzC0Stride=dst_nz_c0_stride,
        dstNzMatrixStride=dst_nz_matrix_stride,
        loop1SrcStride=src_d_value * dtype.size,
        loop4SrcStride=src_nd_matrix_stride * dtype.size,
    )
    if (
        tile_op.context.arc_config.arch_family is ArchFamily.A5
        and bool(tile_op.attrs.get("kfc_c310_ssbuf", False))
    ):
        cce_list.append(CceInst(
            VInst.WAIT_INTRA_BLOCK,
            args={"pipe": "PIPE_MTE2", "flag": "GM_L1_UB_GM+subBlockID"},
        ))
    cce_list.append(CceInst(getattr(VInst, f"COPY_GM_TO_CBUF_ND2NZ_{suffix}"),
                            dtype=dtype, repeat=1, args=l1_args))
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_FLAG,
                                    attrs={"src_pipe": "PIPE_MTE2", "dst_pipe": "PIPE_MTE1",
                                           "event_id": 0, "core_type": CoreType.AIC}).cce_list)
        cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG,
                                    attrs={"src_pipe": "PIPE_MTE2", "dst_pipe": "PIPE_MTE1",
                                           "event_id": 0, "core_type": CoreType.AIC}).cce_list)
    else:
        event = CceHardEvent.MTE2_MTE1
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_FLAG,
                                    attrs={"event": event, "event_id": 0}).cce_list)
        cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG,
                                    attrs={"event": event, "event_id": 0}).cce_list)
    return evaluate_transfer_latency(tile_op, cce_list)


def _required_int(tile_op: TileOpEntity, name: str) -> int:
    """处理 `_required_int` 的职责。"""
    value = tile_op.attrs.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"DataCopyPad {name} must be a non-negative int")
    return value


def _attr_or_default(tile_op: TileOpEntity, name: str, default: int) -> int:
    """处理 `_attr_or_default` 的职责。"""
    value = tile_op.attrs.get(name)
    return default if value is None else value


__all__ = ["ascend_c_api_data_copy_pad"]
