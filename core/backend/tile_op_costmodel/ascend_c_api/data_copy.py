# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child, operand_dtype
from core.backend.tile_op_costmodel.ascend_c_api._common import evaluate_transfer_latency
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CceHardEvent
from core.common.entity import CoreType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.DATA_COPY, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_data_copy(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_data_copy` 的职责。"""
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("DataCopy requires exactly one source and one destination")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    overload = tile_op.attrs.get("overload", "params")
    transport = tile_op.attrs.get("transport", "local")
    if transport not in {"local", "remote_window"}:
        raise ValueError(f"DataCopy transport {transport!r} is not modeled")
    dynamic_copy_attrs = {
        key: tile_op.attrs.get(key)
        for key in ("count", "block_count", "block_len", "src_stride", "dst_stride")
        if tile_op.attrs.get(key) is not None and not isinstance(tile_op.attrs.get(key), int)
    }
    if transport == "remote_window":
        raise NotImplementedError("Remote Window transfer service is unpriced; structural DSL only")
    if dynamic_copy_attrs:
        raise NotImplementedError(f"Unresolved dynamic copy attributes: {sorted(dynamic_copy_attrs)}")
    if tile_op.attrs.get("atomic", False):
        raise NotImplementedError("Atomic copy conflict service is unpriced; structural DSL only")
    if src.data_type_str is not dst.data_type_str and overload != "co12dst":
        raise ValueError("DataCopy source and destination dtype must match for this overload")
    dtype = operand_dtype(tile_op)
    supported_overloads = {
        "params", "count", "nd2nz", "dn2nz", "nz2nd", "co12dst",
        "enhanced", "slice", "multi_copy",
    }
    if overload not in supported_overloads:
        raise NotImplementedError(f"DataCopy overload {overload!r} is not modeled")
    if overload in {"slice", "multi_copy"} and arch is not ArchFamily.A5:
        raise NotImplementedError(
            f"DataCopy {overload} has no closed dav_c220 execution body in the supplied source"
        )
    if overload == "multi_copy":
        return _lower_a5_multi_copy(tile_op, dtype)

    if overload == "dn2nz":
        if arch is ArchFamily.A5:
            return _lower_a5_dn2nz(tile_op, dtype)
        raise NotImplementedError(
            "DataCopy Dn2Nz requires the missing dav_c220 DataCopyGM2L1DN2NZImpl body"
        )
    if overload in {"nd2nz", "nz2nd", "co12dst"}:
        return _lower_format_copy(tile_op, overload, dtype)

    if src.buffer_type is MemLoc.UB and dst.buffer_type is MemLoc.UB:
        attrs = _copy_attrs(tile_op, len_unit=32)
        child = lower_child(
            tile_op,
            TileOpCode.DATA_COPY_UB2UB,
            attrs={
                "block_count": attrs["blockCount"],
                "block_len": attrs["blockLen"],
                "src_stride": attrs["srcStride"],
                "dst_stride": attrs["dstStride"],
            },
            version=1,
        )
        result = evaluate_cce_latency(tile_op, child.cce_list)
        result.metadata.update(child.metadata)
        result.metadata.update({
            "model_status": "ub_copy_profile",
            "api_overload": overload,
        })
        result.data_transfer[(MemLoc.UB, MemLoc.UB)] = attrs["blockCount"] * attrs["blockLen"] * 32
        return result

    args = _copy_attrs(tile_op, len_unit=32)
    if src.buffer_type is MemLoc.UB and dst.buffer_type is MemLoc.L1:
        return _lower_ub_to_l1(tile_op, args, dtype, nd2nz=False)
    if src.buffer_type is MemLoc.L1 and dst.buffer_type is MemLoc.UB:
        if arch is ArchFamily.A5:
            args.update(
                src_mem=MemLoc.L1,
                dst_mem=MemLoc.UB,
                bytes=args["blockCount"] * args["blockLen"] * 32,
                core_type=CoreType.AIC,
                core_count=tile_op.context.core_num,
            )
            result = evaluate_transfer_latency(tile_op, [
                CceInst(VInst.COPY_CBUF_TO_UBUF, dtype=dtype,
                        repeat=args["blockCount"], args=args),
            ])
            result.metadata.update(
                source_impl="DataCopyL12UBImpl",
                arch="dav_c310",
                model_status="structural_unpriced",
                remaining_gap="950PR_9599 has no L1->UB bandwidth curve",
            )
            return result
        raise NotImplementedError("DataCopy L1->UB is explicitly unsupported by dav_c220")

    if arch is ArchFamily.A5 and (src.buffer_type, dst.buffer_type) in {
        (MemLoc.L1, MemLoc.GM), (MemLoc.L1, MemLoc.L0C),
    }:
        raise NotImplementedError(
            f"dav_c310 DataCopy explicitly rejects {src.buffer_type.value}->{dst.buffer_type.value}"
        )

    path_to_inst = {
        (MemLoc.GM, MemLoc.UB): VInst.COPY_GM_TO_UBUF,
        (MemLoc.UB, MemLoc.GM): VInst.COPY_UBUF_TO_GM,
        (MemLoc.GM, MemLoc.L1): VInst.COPY_GM_TO_CBUF,
        (MemLoc.L1, MemLoc.GM): VInst.COPY_CBUF_TO_GM,
        (MemLoc.L1, MemLoc.L0C): VInst.COPY_CBUF_TO_CC,
    }
    inst = path_to_inst.get((src.buffer_type, dst.buffer_type))
    if inst is None:
        raise NotImplementedError(
            f"DataCopy A2/A3 path {src.buffer_type.value}->{dst.buffer_type.value} is not modeled"
        )
    args.update(src_mem=src.buffer_type, dst_mem=dst.buffer_type,
                bytes=args["blockCount"] * args["blockLen"] * 32,
                core_type=CoreType.AIC if MemLoc.L1 in {src.buffer_type, dst.buffer_type} else CoreType.AIV,
                core_count=tile_op.context.core_num)
    if arch is ArchFamily.A5 and (src.buffer_type, dst.buffer_type) in {
        (MemLoc.GM, MemLoc.UB), (MemLoc.UB, MemLoc.GM),
    }:
        suffix = "B8" if dtype.size == 1 else "B16" if dtype.size == 2 else "B32"
        direction = "GM_TO_UBUF" if src.buffer_type is MemLoc.GM else "UBUF_TO_GM"
        inst = getattr(VInst, f"COPY_{direction}_ALIGN_{suffix}")
        burst_length = args["blockLen"] * 32
        args.update(
            align_v2=True,
            burstLength=burst_length,
            srcStrideBytes=(args["srcStride"] * 32 + burst_length),
            dstStrideBytes=(args["dstStride"] * 32 + burst_length),
        )
    elif arch is ArchFamily.A5 and (src.buffer_type, dst.buffer_type) == (MemLoc.GM, MemLoc.L1):
        burst_length = args["blockLen"] * 32
        args.update(
            align_v2=True,
            burstLength=burst_length,
            srcStrideBytes=args["srcStride"] * 32 + burst_length,
            dstStrideBytes=math.ceil(
                (args["dstStride"] * 32 + burst_length) / 32
            ) * 32,
        )
    if arch is ArchFamily.A5:
        from ._state import memory_operand
        args["operands"] = {"src": memory_operand(src), "dst": memory_operand(dst)}
        for role, tensor in (("src", src), ("dst", dst)):
            if tensor.buffer_type is MemLoc.GM:
                descriptor = f"GlobalTensor:{tensor.magic}:address"
                args["operands"][role].update(descriptor=descriptor,
                    physical_address={"op": "AND", "src": [descriptor, (1 << 60) - 1]},
                    cache_control={"op": "AND", "src": [descriptor, 15 << 60]})
    result = evaluate_transfer_latency(tile_op, [
        CceInst(inst, dtype=dtype, repeat=args["blockCount"], args=args)
    ])
    result.metadata.update({
        "model_status": "bandwidth_only",
        "unmodeled_boundary": (
            "GM cache/NoC residency and DMA completion head are not represented by a fitted constant"
        ),
    })
    return result


def _lower_format_copy(tile_op: TileOpEntity, overload: str, dtype) -> TileOpLatency:
    """下沉format copy相关内容。"""
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if overload == "nd2nz":
        if (src.buffer_type, dst.buffer_type) == (MemLoc.GM, MemLoc.L1):
            suffix = "B8" if dtype.size == 1 else "B16" if dtype.size == 2 else "B32"
            args = _nd2nz_attrs(tile_op)
            args.update(src_mem=MemLoc.GM, dst_mem=MemLoc.L1, core_type=CoreType.AIC,
                        core_count=_bandwidth_core_count(tile_op),
                        bytes=args["ndNum"] * args["nValue"] * args["dValue"] * dtype.size)
            if tile_op.context.arc_config.arch_family is ArchFamily.A5:
                packed = ((args["dstNzMatrixStride"] * dtype.size // 32) << 48
                          | args["dstNzC0Stride"] << 32 | args["dstNzNStride"] << 16 | args["ndNum"])
                args.update(loop1SrcStride=args["srcDValue"] * dtype.size,
                            loop4SrcStride=args["srcNdMatrixStride"] * dtype.size,
                            cacheMode=tile_op.attrs.get("cache_mode", 0))
                return evaluate_transfer_latency(tile_op, [
                    CceInst(VInst.SET_MTE2_NZ_PARA, args={"cce_args": [packed]}),
                    CceInst(getattr(VInst, f"COPY_GM_TO_CBUF_MULTI_ND2NZ_{suffix}"), dtype=dtype,
                            repeat=args["ndNum"], args=args),
                ])
            return evaluate_transfer_latency(tile_op, [CceInst(
                getattr(VInst, f"COPY_GM_TO_CBUF_ND2NZ_{suffix}"), dtype=dtype,
                repeat=args["ndNum"], args=args,
            )])
        if (src.buffer_type, dst.buffer_type) == (MemLoc.UB, MemLoc.L1):
            return _lower_ub_to_l1(tile_op, _nd2nz_attrs(tile_op), dtype, nd2nz=True)
        if (src.buffer_type, dst.buffer_type) == (MemLoc.GM, MemLoc.UB):
            return _lower_gm_to_ub_nd2nz(tile_op, dtype)
    if overload == "nz2nd" and (src.buffer_type, dst.buffer_type) == (MemLoc.UB, MemLoc.GM):
        return _lower_ub_to_gm_nz2nd(tile_op, dtype)
    if overload == "co12dst" and src.buffer_type is MemLoc.L0C and dst.buffer_type in {MemLoc.L1, MemLoc.GM}:
        # The CO1/CO2 route lowers to the same matrix-copy leaf used by Fixpipe.
        n_size = _required_non_negative(tile_op, "n_size")
        m_size = _required_non_negative(tile_op, "m_size")
        args = {
            "m": m_size, "n": n_size, "bytes": m_size * n_size * dtype.size,
            "src_mem": MemLoc.L0C, "dst_mem": dst.buffer_type,
            "core_type": CoreType.AIC, "core_count": _bandwidth_core_count(tile_op),
        }
        inst = VInst.COPY_MTX_CC_TO_CBUF if dst.buffer_type is MemLoc.L1 else VInst.COPY_MTX_CC_TO_GM
        return evaluate_transfer_latency(tile_op, [CceInst(inst, dtype=dtype, args=args)])
    raise NotImplementedError(
        f"DataCopy {overload} path {src.buffer_type.value}->{dst.buffer_type.value} is unsupported on dav_c220"
    )


def _lower_a5_dn2nz(tile_op: TileOpEntity, dtype) -> TileOpLatency:
    """Lower dav_c310 ``DataCopyGM2L1DN2NZImplBase``."""

    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if (src.buffer_type, dst.buffer_type) != (MemLoc.GM, MemLoc.L1):
        raise NotImplementedError("A5 DataCopy Dn2Nz supports GM->L1")
    dn_num = _required_non_negative(tile_op, "dn_num")
    n_value = _required_non_negative(tile_op, "n_value")
    d_value = _required_non_negative(tile_op, "d_value")
    src_d_value = _attr_int(tile_op, "src_d_value", d_value)
    src_dn_matrix_stride = _attr_int(
        tile_op, "src_dn_matrix_stride", n_value * src_d_value
    )
    dst_nz_n_stride = _attr_int(tile_op, "dst_nz_n_stride", 1)
    dst_nz_c0_stride = _attr_int(tile_op, "dst_nz_c0_stride", n_value)
    dst_nz_matrix_stride = _attr_int(
        tile_op, "dst_nz_matrix_stride", n_value * d_value
    )
    loop4_dst_stride = dst_nz_matrix_stride * dtype.size // 32
    mte2_nz_para = (
        (loop4_dst_stride << 48)
        | (dst_nz_c0_stride << 32)
        | (dst_nz_n_stride << 16)
        | dn_num
    )
    suffix = "B8" if dtype.size == 1 else "B16" if dtype.size == 2 else "B32"
    args = {
        "dnNum": dn_num,
        "nValue": n_value,
        "dValue": d_value,
        "srcDValue": src_d_value,
        "srcDnMatrixStride": src_dn_matrix_stride,
        "dstNzNStride": dst_nz_n_stride,
        "dstNzC0Stride": dst_nz_c0_stride,
        "dstNzMatrixStride": dst_nz_matrix_stride,
        "loop1SrcStride": src_d_value * dtype.size,
        "loop4SrcStride": src_dn_matrix_stride * dtype.size,
        "enableSmallC0": bool(tile_op.attrs.get("enable_small_c0", False)),
        "cacheMode": _attr_int(tile_op, "cache_mode", 0),
        "src_mem": MemLoc.GM,
        "dst_mem": MemLoc.L1,
        "bytes": dn_num * n_value * d_value * dtype.size,
        "blockCount": dn_num,
        "core_type": CoreType.AIC,
        "core_count": _bandwidth_core_count(tile_op),
    }
    return evaluate_transfer_latency(
        tile_op,
        [
            CceInst(VInst.SET_MTE2_NZ_PARA, args={"cce_args": [mte2_nz_para]}),
            CceInst(
                getattr(VInst, f"COPY_GM_TO_CBUF_MULTI_DN2NZ_{suffix}"),
                dtype=dtype,
                repeat=dn_num,
                args=args,
            ),
        ],
    )


def _lower_a5_multi_copy(tile_op: TileOpEntity, dtype) -> TileOpLatency:
    """Lower dav_c310 ``DataCopyWithNDDMAImpl`` configuration and move leaf."""

    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if (src.buffer_type, dst.buffer_type) != (MemLoc.GM, MemLoc.UB):
        raise NotImplementedError("A5 DataCopy multi_copy supports GM->UB")
    loop_size = _nddma_vector(tile_op, "loop_size", required=True)
    dim = len(loop_size)
    if not 1 <= dim <= 5:
        raise ValueError("A5 DataCopy multi_copy dimension must be in [1, 5]")
    src_stride = _nddma_vector(tile_op, "loop_src_stride", dim=dim)
    dst_stride = _nddma_vector(tile_op, "loop_dst_stride", dim=dim)
    left_pad = _nddma_vector(tile_op, "loop_left_padding", dim=dim)
    right_pad = _nddma_vector(tile_op, "loop_right_padding", dim=dim)
    if any(value > 255 for value in [*left_pad, *right_pad]):
        raise ValueError("A5 DataCopy multi_copy padding values must fit uint8")
    config_left = tile_op.attrs.get("config_left_padding")
    config_right = tile_op.attrs.get("config_right_padding")
    if config_left is not None:
        left_pad = [_nddma_padding(config_left, "config_left_padding")] * dim
    if config_right is not None:
        right_pad = [_nddma_padding(config_right, "config_right_padding")] * dim

    pad_count = 0
    packed_stride = []
    for index in range(5):
        if index < dim:
            packed_stride.append((src_stride[index] << 20) | (dst_stride[index] & 0xFFFFF))
            if index > 0:
                pad_count |= (left_pad[index] & 0xFF) << (16 * index - 16)
                pad_count |= (right_pad[index] & 0xFF) << (16 * index - 8)
        else:
            packed_stride.append(0)

    const_value = tile_op.attrs.get("const_value", 0)
    nearest_mode = tile_op.attrs.get("nearest_mode", False)
    if not isinstance(nearest_mode, bool):
        raise TypeError("A5 DataCopy multi_copy nearest_mode must be bool")
    if dtype.size == 8 and (nearest_mode or const_value != 0):
        raise NotImplementedError(
            "A5 DataCopy multi_copy B64 supports constant-zero padding mode only"
        )
    terminal_size = 4 if dtype.size == 8 else dtype.size
    suffix = "B8" if terminal_size == 1 else "B16" if terminal_size == 2 else "B32"
    control = [
        CceInst(VInst.SET_PAD_CNT_NDDMA, args={"cce_args": [pad_count]}),
        *[
            CceInst(
                getattr(VInst, f"SET_LOOP{index}_STRIDE_NDDMA"),
                args={"cce_args": [value]},
            )
            for index, value in enumerate(packed_stride)
        ],
        CceInst(VInst.SET_PCIE_RD_CTRL, args={"cce_args": [0]}),
        CceInst(VInst.SET_PAD_VAL_NDDMA, dtype=dtype, args={"cce_args": [const_value]}),
    ]
    args = {
        "loopSize": loop_size,
        "loopSrcStride": src_stride,
        "loopDstStride": dst_stride,
        "loopLeftPadding": left_pad,
        "loopRightPadding": right_pad,
        "nearestMode": nearest_mode,
        "b64FusedAxis": dtype.size == 8,
        "src_mem": MemLoc.GM,
        "dst_mem": MemLoc.UB,
        "bytes": math.prod(dst.shape) * dtype.size if dst.shape else dtype.size,
        "blockCount": math.prod(loop_size[1:]) if dim > 1 else 1,
        "core_type": CoreType.AIV,
        "core_count": tile_op.context.core_num,
    }
    return evaluate_transfer_latency(
        tile_op,
        [
            *control,
            CceInst(
                getattr(VInst, f"NDDMA_OUT_TO_UB_{suffix}"),
                dtype=dtype,
                repeat=max(1, args["blockCount"]),
                args=args,
            ),
        ],
    )


def _nddma_vector(
    tile_op: TileOpEntity,
    name: str,
    *,
    dim: int | None = None,
    required: bool = False,
) -> list[int]:
    value = tile_op.attrs.get(name)
    if value is None:
        if required:
            raise ValueError(f"A5 DataCopy multi_copy requires attrs['{name}']")
        return [0] * int(dim or 0)
    if not isinstance(value, (list, tuple)) or (dim is not None and len(value) != dim):
        expected = f"{dim} items" if dim is not None else "a list"
        raise ValueError(f"A5 DataCopy multi_copy {name} must contain {expected}")
    result = list(value)
    if any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in result):
        raise ValueError(f"A5 DataCopy multi_copy {name} must contain non-negative ints")
    return result


def _nddma_padding(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 255:
        raise ValueError(f"A5 DataCopy multi_copy {name} must be an int in [0, 255]")
    return value


def _lower_ub_to_l1(tile_op: TileOpEntity, raw_args: dict, dtype, *, nd2nz: bool) -> TileOpLatency:
    """下沉ub to l1相关内容。"""
    args = dict(raw_args)
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    direct_a5 = arch is ArchFamily.A5 and (
        bool(tile_op.attrs.get("kfc_c310_ssbuf", False))
        or not bool(tile_op.attrs.get("mix_core_aic_ratio_one", True))
    )
    if direct_a5:
        return _lower_a5_ub_to_l1_direct(tile_op, args, dtype, nd2nz=nd2nz)

    if nd2nz:
        byte_count = args["ndNum"] * args["nValue"] * args["dValue"] * dtype.size
        stage_args = {
            "blockCount": 1, "blockLen": math.ceil(byte_count / 32),
            "srcStride": 0, "dstStride": 0,
        }
    else:
        byte_count = args["blockCount"] * args["blockLen"] * 32
        stage_args = dict(args, dstStride=args["srcStride"])
    stage_args = dict(stage_args, src_mem=MemLoc.UB, dst_mem=MemLoc.GM,
                      bytes=byte_count, core_type=CoreType.AIV,
                      core_count=tile_op.context.core_num)
    cce_list = []
    for event in (CceHardEvent.V_MTE3,):
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_FLAG,
                                    attrs={"event": event, "event_id": 0}).cce_list)
        cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG,
                                    attrs={"event": event, "event_id": 0}).cce_list)
    ub_to_gm = VInst.COPY_UBUF_TO_GM
    if arch is ArchFamily.A5:
        suffix = "B8" if dtype.size == 1 else "B16" if dtype.size == 2 else "B32"
        ub_to_gm = getattr(VInst, f"COPY_UBUF_TO_GM_ALIGN_{suffix}")
        stage_args.update(
            align_v2=True,
            burstLength=stage_args["blockLen"] * 32,
            srcStrideBytes=(stage_args["srcStride"] + stage_args["blockLen"]) * 32,
            dstStrideBytes=(stage_args["dstStride"] + stage_args["blockLen"]) * 32,
        )
    cce_list.append(CceInst(ub_to_gm, dtype=dtype,
                            repeat=stage_args["blockCount"], args=stage_args))
    l1_args = dict(stage_args, src_mem=MemLoc.GM, dst_mem=MemLoc.L1,
                   core_type=CoreType.AIC)
    cce_list.append(CceInst(VInst.COPY_GM_TO_CBUF, dtype=dtype,
                            repeat=stage_args["blockCount"], args=l1_args))
    if arch is ArchFamily.A5:
        flag_attrs = {
            "src_pipe": "PIPE_MTE2", "dst_pipe": "PIPE_MTE1",
            "event_id": 0, "core_type": CoreType.AIC,
        }
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_FLAG, attrs=flag_attrs).cce_list)
        cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG, attrs=flag_attrs).cce_list)
    else:
        event = CceHardEvent.MTE2_MTE1
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_FLAG,
                                    attrs={"event": event, "event_id": 0}).cce_list)
        cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG,
                                    attrs={"event": event, "event_id": 0}).cce_list)
    return evaluate_transfer_latency(tile_op, cce_list)


def _lower_a5_ub_to_l1_direct(
    tile_op: TileOpEntity, args: dict, dtype, *, nd2nz: bool
) -> TileOpLatency:
    """Lower direct dav_c310 MTE3 ``copy_ubuf_to_cbuf`` branches."""

    if not nd2nz:
        copy_args = dict(
            args,
            src_mem=MemLoc.UB,
            dst_mem=MemLoc.L1,
            bytes=args["blockCount"] * args["blockLen"] * 32,
            core_type=CoreType.AIV,
            core_count=tile_op.context.core_num,
        )
        result = evaluate_transfer_latency(tile_op, [
            CceInst(VInst.COPY_UBUF_TO_CBUF, dtype=dtype,
                    repeat=args["blockCount"], args=copy_args),
        ])
        result.metadata.update(source_impl="DataCopyUB2L1Impl", a5_path="direct_mte3")
        return result

    nd_num = args["ndNum"]
    rows = args["nValue"]
    d_value = args["dValue"]
    src_d_value = args["srcDValue"]
    if nd_num != 1:
        raise ValueError("A5 direct DataCopy UB->L1 ND2NZ requires nd_num == 1")
    if rows <= 0 or d_value <= 0 or src_d_value <= 0:
        raise ValueError("A5 direct DataCopy UB->L1 ND2NZ dimensions must be positive")
    if d_value * dtype.size % 32 or src_d_value * dtype.size % 32:
        raise ValueError("A5 direct DataCopy UB->L1 ND2NZ d_value/src_d_value must be 32B aligned")

    dst_n_stride = args["dstNzNStride"]
    dst_c0_stride = _attr_int(tile_op, "dst_nz_c0_stride", rows)
    dst_matrix_stride = _attr_int(tile_op, "dst_nz_matrix_stride", rows * d_value)
    src_matrix_stride = _attr_int(tile_op, "src_nd_matrix_stride", rows * src_d_value)
    width = math.ceil(d_value * dtype.size / 32) * (32 // dtype.size)
    width_blocks = width * dtype.size // 32
    cce_list = []
    for block_index in range(width_blocks):
        remaining_rows = rows
        while remaining_rows:
            repeat = min(remaining_rows, 255)
            cce_list.append(CceInst(
                VInst.VADDS,
                dtype=dtype,
                repeat=repeat,
                args={
                    "scalar": 0,
                    "mask": 32 // dtype.size,
                    "srcBlockStride": 1,
                    "dstBlockStride": 1,
                    "srcRepeatStride": width_blocks,
                    "dstRepeatStride": 1,
                    "blockIndex": block_index,
                    "source_op": "TransND2NZ::AddsImpl",
                },
            ))
            remaining_rows -= repeat

    event_attrs = {"event": CceHardEvent.V_MTE3, "event_id": 0}
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_FLAG, attrs=event_attrs).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG, attrs=event_attrs).cce_list)
    actual_blocks = (
        (width_blocks - 1) * dst_c0_stride + (rows - 1) * dst_n_stride + 1
    )
    copy_args = {
        "blockCount": 1,
        "blockLen": actual_blocks,
        "srcStride": 0,
        "dstStride": 0,
        "src_mem": MemLoc.UB,
        "dst_mem": MemLoc.L1,
        "bytes": actual_blocks * 32,
        "core_type": CoreType.AIV,
        "core_count": tile_op.context.core_num,
        "srcNdMatrixStride": src_matrix_stride,
        "dstNzMatrixStride": dst_matrix_stride,
    }
    cce_list.append(CceInst(VInst.COPY_UBUF_TO_CBUF, dtype=dtype, args=copy_args))
    cce_list.extend(lower_child(
        tile_op, TileOpCode.PIPE_BARRIER,
        attrs={"pipe": "PIPE_MTE3", "core_type": CoreType.AIV},
    ).cce_list)
    result = evaluate_transfer_latency(tile_op, cce_list)
    result.metadata.update(
        source_impl="DataCopyUB2L1ND2NZImpl",
        a5_path="direct_trans_nd2nz_mte3",
    )
    return result


def _lower_gm_to_ub_nd2nz(tile_op: TileOpEntity, dtype) -> TileOpLatency:
    """下沉gm to ub nd2nz相关内容。"""
    values = _nd2nz_attrs(tile_op)
    c0 = 16 if dtype.size == 4 else 32 // dtype.size
    copy_num = math.ceil(values["dValue"] / c0)
    cce_list = []
    for matrix in range(values["ndNum"]):
        for c0_index in range(copy_num):
            compute_num = min(c0, values["dValue"] - c0_index * c0)
            remaining_n = values["nValue"]
            while remaining_n:
                current_n = min(remaining_n, 255)
                args = {
                    "blockCount": current_n, "blockLen": compute_num * dtype.size,
                    "srcStride": max(0, (values["srcDValue"] - compute_num) * dtype.size),
                    "dstStride": max(0, (values["dstNzNStride"] - 1) * 32),
                    "src_mem": MemLoc.GM, "dst_mem": MemLoc.UB,
                    "bytes": current_n * compute_num * dtype.size,
                    "core_type": CoreType.AIV, "core_count": tile_op.context.core_num,
                }
                suffix = "B8" if dtype.size == 1 else "B16" if dtype.size == 2 else "B32"
                if tile_op.context.collect_l2_transfers:
                    args["gm_offset_bytes"] = (
                        matrix * values["srcNdMatrixStride"] + c0_index * c0
                        + (values["nValue"] - remaining_n) * values["srcDValue"]
                    ) * dtype.size
                cce_list.append(CceInst(getattr(VInst, f"COPY_GM_TO_UBUF_ALIGN_{suffix}"),
                                        dtype=dtype, repeat=current_n, args=args))
                remaining_n -= current_n
    return evaluate_transfer_latency(tile_op, cce_list)


def _lower_ub_to_gm_nz2nd(tile_op: TileOpEntity, dtype) -> TileOpLatency:
    """下沉ub to gm nz2nd相关内容。"""
    if dtype.size not in {2, 4}:
        raise NotImplementedError("DataCopy NZ2ND UB->GM supports only 16/32-bit data on dav_c220")
    nd_num = _attr_int(tile_op, "nd_num", 1)
    n_value = _required_non_negative(tile_op, "n_value")
    d_value = _required_non_negative(tile_op, "d_value")
    dst_d_stride = _attr_int(tile_op, "dst_d_stride", d_value)
    cce_list = []
    suffix = "B16" if dtype.size == 2 else "B32"
    for matrix in range(nd_num):
        for d_index in range(math.ceil(d_value / 16)):
            num = min(16, d_value - d_index * 16)
            remaining_n = n_value
            while remaining_n:
                current_n = min(remaining_n, 4095)
                args = {
                    "blockCount": current_n, "blockLen": num * dtype.size,
                    "srcStride": 0, "dstStride": max(0, (dst_d_stride - num) * dtype.size),
                    "src_mem": MemLoc.UB, "dst_mem": MemLoc.GM,
                    "bytes": current_n * num * dtype.size, "core_type": CoreType.AIV,
                    "core_count": tile_op.context.core_num,
                }
                if tile_op.context.collect_l2_transfers:
                    args["gm_offset_bytes"] = (
                        matrix * _attr_int(tile_op, "dst_nd_matrix_stride", 0) + d_index * 16
                        + (n_value - remaining_n) * dst_d_stride
                    ) * dtype.size
                cce_list.append(CceInst(getattr(VInst, f"COPY_UBUF_TO_GM_ALIGN_{suffix}"),
                                        dtype=dtype, repeat=current_n, args=args))
                remaining_n -= current_n
    return evaluate_transfer_latency(tile_op, cce_list)


def _nd2nz_attrs(tile_op: TileOpEntity) -> dict:
    """处理 `_nd2nz_attrs` 的职责。"""
    d_value = _required_non_negative(tile_op, "d_value")
    return {
        "ndNum": _attr_int(tile_op, "nd_num", 1),
        "nValue": _required_non_negative(tile_op, "n_value"),
        "dValue": d_value,
        "srcDValue": _attr_int(tile_op, "src_d_value", d_value),
        "dstNzNStride": _attr_int(tile_op, "dst_nz_n_stride", 1),
        "dstNzC0Stride": _attr_int(tile_op, "dst_nz_c0_stride",
                                  math.ceil(_required_non_negative(tile_op, "n_value") / 16) * 16),
        "srcNdMatrixStride": _attr_int(tile_op, "src_nd_matrix_stride", 0),
        "dstNzMatrixStride": _attr_int(tile_op, "dst_nz_matrix_stride", 0),
    }


def _required_non_negative(tile_op: TileOpEntity, name: str) -> int:
    """处理 `_required_non_negative` 的职责。"""
    value = tile_op.attrs.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"DataCopy {name} must be a non-negative int")
    return value


def _attr_int(tile_op: TileOpEntity, name: str, default: int) -> int:
    """处理 `_attr_int` 的职责。"""
    value = tile_op.attrs.get(name, default)
    if value is None:
        value = default
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"DataCopy {name} must be a non-negative int")
    return value


def _copy_attrs(tile_op: TileOpEntity, *, len_unit: int) -> dict:
    """处理 `_copy_attrs` 的职责。"""
    dtype = operand_dtype(tile_op)
    shape = tile_op.o_operand[0].shape
    count = tile_op.attrs.get("count")
    if count is not None:
        if not isinstance(count, int) or count < 0:
            raise ValueError("DataCopy count must be a non-negative int")
        default_count, default_len = 1, math.ceil(count * dtype.size / len_unit)
    else:
        default_count = math.prod(shape[:-1]) if len(shape) > 1 else 1
        row_elems = shape[-1] if shape else 1
        default_len = math.ceil(row_elems * dtype.size / len_unit)
    values = {
        "blockCount": _attr_or_default(tile_op, "block_count", default_count),
        "blockLen": _attr_or_default(tile_op, "block_len", default_len),
        "srcStride": _attr_or_default(tile_op, "src_stride", 0),
        "dstStride": _attr_or_default(tile_op, "dst_stride", 0),
    }
    for name, value in values.items():
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"DataCopy {name} must be a non-negative int")
    return values


def _attr_or_default(tile_op: TileOpEntity, name: str, default: int) -> int:
    """处理 `_attr_or_default` 的职责。"""
    value = tile_op.attrs.get(name)
    return default if value is None else value


def _bandwidth_core_count(tile_op: TileOpEntity) -> int:
    value = tile_op.attrs.get("bandwidth_core_count")
    if value is None:
        return tile_op.context.core_num
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("DataCopy bandwidth_core_count must be a positive int")
    return value


__all__ = ["ascend_c_api_data_copy"]
