# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.TRANS_DATA_TO_5HD, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_trans_data_to_5hd(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_trans_data_to_5hd` 的职责。"""
    size = tile_op.attrs.get("address_list_size", 16)
    overload = tile_op.attrs.get("overload", "tensor_list")
    if size != 16:
        raise ValueError("TransDataTo5HD address_list_size must be 16")
    if overload in {"tensor_list", "address_array"}:
        if len(tile_op.i_operand) != 16 or len(tile_op.o_operand) != 16:
            raise ValueError("TransDataTo5HD tensor/address-array overload requires 16 src and 16 dst entries")
        operands = tile_op.i_operand + tile_op.o_operand
        dtype = operands[0].data_type_str
    elif overload == "address_tensor":
        if len(tile_op.i_operand) != 2 or tile_op.o_operand:
            raise ValueError("TransDataTo5HD address_tensor overload requires dst/src address tensors as inputs")
        if any(op.buffer_type is not MemLoc.UB or op.data_type_str is not DType.UINT64
               for op in tile_op.i_operand):
            raise ValueError("TransDataTo5HD address tensors must be UINT64 UB tensors")
        dtype = tile_op.attrs.get("data_dtype")
        if not isinstance(dtype, DType):
            raise TypeError("TransDataTo5HD address_tensor overload requires DType data_dtype")
        operands = tile_op.i_operand
    else:
        raise NotImplementedError(f"TransDataTo5HD overload {overload!r} is not modeled")
    # UINT16/UINT32 are also supported by the C++ API but TileSim has no
    # corresponding DType members yet; the representable dav_c220 set follows.
    supported = {DType.INT8, DType.UINT8, DType.INT16,
                 DType.FP16, DType.FP32, DType.INT32}
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        supported.add(DType.BF16)
    if dtype not in supported:
        raise NotImplementedError(f"TransDataTo5HD does not support {dtype.name}")
    if overload != "address_tensor" and any(op.data_type_str is not dtype for op in operands):
        raise ValueError("TransDataTo5HD list entries must use one dtype")
    if any(op.buffer_type is not MemLoc.UB for op in operands):
        raise ValueError("TransDataTo5HD tensor-list overload requires UB entries")
    repeat = tile_op.attrs.get("repeat_times", 1)
    src_stride = tile_op.attrs.get("src_rep_stride", 0)
    dst_stride = tile_op.attrs.get("dst_rep_stride", 0)
    if not isinstance(repeat, int) or not 0 <= repeat <= 255:
        raise ValueError("TransDataTo5HD repeat_times must be in [0, 255]")
    if not isinstance(src_stride, int) or not isinstance(dst_stride, int):
        raise TypeError("TransDataTo5HD repeat strides must be int")
    args = {
        "dstHighHalf": bool(tile_op.attrs.get("dst_high_half", False)),
        "srcHighHalf": bool(tile_op.attrs.get("src_high_half", False)),
        "dstRepeatStride": dst_stride,
        "srcRepeatStride": src_stride,
        "addressListSize": 16,
        "addressMode": overload != "tensor_list",
    }
    load_inst = VInst.VLD_VA_REG if overload == "address_tensor" else VInst.SET_VA_REG_SB
    cce_list = []
    for index in range(4):
        entries = tile_op.o_operand if index < 2 else tile_op.i_operand
        addresses = [x.start_addr for x in entries[(index % 2)*8:(index % 2+1)*8]]
        cce_list.append(CceInst(load_inst, args={"va": index, "addresses": addresses}))
    args["source_op"] = f"scatter_vnchwconv_b{dtype.size * 8}"
    a5 = tile_op.context.arc_config.arch_family is ArchFamily.A5
    if a5:
        args.update(execution_domain="outside_vf", dst_va=0, src_va=2)
    cce_list.append(CceInst(VInst.VNCHWCONV if a5 else VInst.VTRANS,
                            dtype=dtype, repeat=repeat, args=args))
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_trans_data_to_5hd"]
