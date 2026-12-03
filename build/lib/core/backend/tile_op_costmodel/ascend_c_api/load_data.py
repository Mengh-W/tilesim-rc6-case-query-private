# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""dav-c220 lowering for Ascend C ``LoadData``.

The dav-c220 implementation supports L1->L0A/L0B for ``LoadData2DParams``
and ``LoadData3DParamsV2``. ``LoadData2DParamsV2``, all 3D-v1 paths, and the
3D-v2 L1->UB path report ``NOT_SUPPORT`` in CANN 9.0.

Each 2D repeat transfers a fixed 512-byte logical fractal. All paths use
plain COPY bandwidth timing, without an additional LOAD2D startup term.
"""

import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child, operand_dtype
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.LOAD_DATA, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_load_data(tile_op: TileOpEntity) -> TileOpLatency:
    if len(tile_op.o_operand) != 1:
        raise ValueError("LoadData requires one destination")
    overload = tile_op.attrs.get("overload", "2d")
    if overload == "2d_mx":
        return _lower_a5_mx_load_data(tile_op)
    if len(tile_op.i_operand) != 1:
        raise ValueError("LoadData requires one source and one destination")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if src.buffer_type is not MemLoc.L1:
        raise ValueError("A2/A3 LoadData source must be L1")
    arch = getattr(tile_op.context.arc_config, "arch_family", None)
    if overload == "2d" and arch is ArchFamily.A5:
        if dst.buffer_type not in {MemLoc.L0A, MemLoc.L0B}:
            raise ValueError("A5 LoadData 2d destination must be L0A or L0B")
        dtype = operand_dtype(tile_op)
        byte_count = math.prod(int(dim) for dim in dst.shape) * dtype.size
        inst = VInst.LOAD_CBUF_TO_CA if dst.buffer_type is MemLoc.L0A else VInst.LOAD_CBUF_TO_CB
        cce_list = [CceInst(inst, dtype=dtype, args={
            "overload": overload,
            "ifTranspose": tile_op.attrs.get("if_transpose", False),
            "blockCount": 1,
            "bytes": byte_count,
            "src_mem": MemLoc.L1,
            "dst_mem": dst.buffer_type,
            "core_type": CoreType.AIC,
            "core_count": tile_op.attrs.get("bandwidth_core_count") or tile_op.context.core_num,
            "source_impl": "dav_c310 LoadData2DL12L0A/BCal",
        })]
        result = evaluate_cce_latency(tile_op, cce_list)
        result.metadata.update(model_status="structural_bandwidth", source_impl="dav_c310 LoadData2DL12L0A/BCal")
        return result
    if dst.buffer_type not in {MemLoc.L0A, MemLoc.L0B}:
        raise NotImplementedError("dav-c220 LoadData supports L1 -> L0A/L0B only")
    overload = tile_op.attrs.get("overload", "2d")
    if overload == "3d_v1":
        raise NotImplementedError("LoadData3DParamsV1 is explicitly unsupported on dav-c220")
    if overload not in {"2d", "3d_v2"}:
        raise NotImplementedError(
            f"LoadData {overload!r} does not have a closed A2/A3 CCE leaf in the supplied source"
        )
    repeat = tile_op.attrs.get("repeat_time", 1)
    if not isinstance(repeat, int) or not 1 <= repeat <= 255:
        raise ValueError("LoadData repeat_time must be in [1, 255]")
    dtype = operand_dtype(tile_op)
    params = tile_op.attrs.get("params")
    if overload == "2d":
        # LOAD2D always transfers a 512-byte hardware fractal per repeat;
        # FP32 changes the fractal element shape, not its byte size.
        byte_count = repeat * 512
        inst = VInst.LOAD2D
    else:
        byte_count, repeat = _load3d_v2_work(params, dst.shape, dtype.size, repeat)
        inst = VInst.LOAD3D
    cce_list = []
    if tile_op.attrs.get("is_set_fmatrix", False):
        cce_list.extend(
            lower_child(
                tile_op,
                TileOpCode.SET_FMATRIX,
                attrs={
                    "mode": tile_op.attrs.get("fmatrix_mode", "RIGHT"),
                    "config": tile_op.attrs.get("fmatrix_config"),
                    "l1_h": tile_op.attrs.get("l1_h"),
                    "l1_w": tile_op.attrs.get("l1_w"),
                    "pad_list": tile_op.attrs.get("pad_list"),
                },
                version=1,
            ).cce_list
        )
    cce_list.append(CceInst(inst, dtype=dtype, repeat=repeat, args={
        "overload": overload,
        "ifTranspose": tile_op.attrs.get("if_transpose", False),
        "srcStride": tile_op.attrs.get("src_stride", 0),
        "dstGap": tile_op.attrs.get("dst_gap", 0),
        "isSetPadding": tile_op.attrs.get("is_set_padding", False),
        "paddingValue": tile_op.attrs.get("padding_value", 0),
        "params": params,
        "blockCount": repeat,
        "bytes": byte_count,
        "src_mem": MemLoc.L1,
        "dst_mem": dst.buffer_type,
        "core_type": CoreType.AIC,
        "core_count": tile_op.context.core_num,
    }))
    result = evaluate_cce_latency(tile_op, cce_list)
    result.data_transfer[(MemLoc.L1, dst.buffer_type)] = byte_count
    result.metadata.update({
        "model_status": "steady_state_bandwidth",
        "unmodeled_boundary": "plain COPY timing excludes LOAD2D/3D/transpose startup and overlapping issue throughput",
    })
    return result


def _load3d_v2_work(params, dst_shape, dtype_size: int, fallback_repeat: int) -> tuple[int, int]:
    """Return logical bytes and fractal count from V2 extension fields."""

    if params is None:
        return math.prod(int(dim) for dim in dst_shape) * dtype_size, fallback_repeat
    if not isinstance(params, dict):
        raise TypeError("LoadData 3d_v2 params must be a dict when provided")

    def field(*names: str):
        for name in names:
            if name in params:
                return params[name]
        return None

    m_extension = field("mExtension", "m_extension")
    k_extension = field("kExtension", "k_extension")
    if not isinstance(m_extension, int) or isinstance(m_extension, bool) or m_extension <= 0:
        raise ValueError("LoadData 3d_v2 mExtension must be a positive int")
    if not isinstance(k_extension, int) or isinstance(k_extension, bool) or k_extension <= 0:
        raise ValueError("LoadData 3d_v2 kExtension must be a positive int")
    return m_extension * k_extension * dtype_size, math.ceil(m_extension / 16)


def _lower_a5_mx_load_data(tile_op: TileOpEntity) -> TileOpLatency:
    """Lower dav_c310 LoadData(data, scale, LoadData2DParamsV2, MxParams).

    The public wrapper dispatches to one packed-FP4 or native-FP8 data load and
    then one E8M0 scale-matrix load. Tensor dtypes describe physical bytes; the
    operator model carries the logical FP4 K separately when packed FP4 is used.
    """

    arch = getattr(tile_op.context.arc_config, "arch_family", None)
    if arch is not ArchFamily.A5:
        raise NotImplementedError("LoadData 2d_mx is only available on dav_c310/A5")
    if len(tile_op.i_operand) != 2:
        raise ValueError("MX LoadData requires packed data and scale sources")
    data, scale = tile_op.i_operand
    dst = tile_op.o_operand[0]
    if data.buffer_type is not MemLoc.L1 or scale.buffer_type is not MemLoc.L1:
        raise ValueError("MX LoadData data and scale sources must be L1")
    if dst.buffer_type not in {MemLoc.L0A, MemLoc.L0B}:
        raise ValueError("MX LoadData destination must be L0A or L0B")

    data_dtype = data.data_type_str
    scale_dtype = scale.data_type_str
    data_bytes = math.prod(int(dim) for dim in dst.shape) * data_dtype.size
    scale_bytes = math.prod(int(dim) for dim in scale.shape) * scale_dtype.size
    suffix = "CA" if dst.buffer_type is MemLoc.L0A else "CB"
    common = {
        "blockCount": 1,
        "src_mem": MemLoc.L1,
        "dst_mem": dst.buffer_type,
        "core_type": CoreType.AIC,
        "core_count": tile_op.attrs.get("bandwidth_core_count") or tile_op.context.core_num,
        "ifTranspose": tile_op.attrs.get("if_transpose", False),
        "params": tile_op.attrs.get("params"),
    }
    mx_data_mode = tile_op.attrs.get("mx_data_mode", "packed_fp4")
    if mx_data_mode not in {"packed_fp4", "fp8"}:
        raise ValueError("MX LoadData mx_data_mode must be 'packed_fp4' or 'fp8'")
    data_inst = (
        getattr(VInst, f"LOAD_CBUF_TO_{suffix}_S4")
        if mx_data_mode == "packed_fp4"
        else getattr(VInst, f"LOAD_CBUF_TO_{suffix}")
    )
    data_leaf = (
        f"load_cbuf_to_{suffix.lower()}_s4"
        if mx_data_mode == "packed_fp4"
        else f"load_cbuf_to_{suffix.lower()}"
    )
    cce_list = [
        CceInst(
            data_inst,
            dtype=data_dtype,
            args={**common, "bytes": data_bytes, "source_leaf": data_leaf},
        ),
        CceInst(
            getattr(VInst, f"LOAD_CBUF_TO_{suffix}_MX"),
            dtype=scale_dtype,
            args={**common, "bytes": scale_bytes, "source_leaf": f"load_cbuf_to_{suffix.lower()}_mx"},
        ),
    ]
    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata.update(
        model_status="structural_bandwidth",
        source_impl="dav_c310 LoadData2DL12L0A/BCal MX overload",
        packed_storage=mx_data_mode == "packed_fp4",
        mx_data_mode=mx_data_mode,
    )
    return result


__all__ = ["ascend_c_api_load_data"]
