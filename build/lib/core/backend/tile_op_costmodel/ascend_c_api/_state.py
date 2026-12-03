# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.common.vinst import VInst
from core.arch.names import ArchFamily
from core.common.entity import DType
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def lower_direct_state(
    tile_op: TileOpEntity,
    inst: VInst,
    **metadata,
) -> TileOpLatency:
    """下沉direct state相关内容。"""
    if tile_op.context.arc_config.arch_family is ArchFamily.A5 and inst in {
        VInst.SET_ATOMIC_ADD, VInst.SET_ATOMIC_MAX, VInst.SET_ATOMIC_MIN, VInst.SET_ATOMIC_NONE
    }:
        dtype = tile_op.attrs.get("dtype", DType.FP32)
        if dtype in {DType.FP32, "FP32", "float", "float32"} or inst is VInst.SET_ATOMIC_NONE:
            return _atomic_fp32(tile_op, inst)
    result = evaluate_cce_latency(tile_op, [CceInst(inst, args=dict(tile_op.attrs))])
    result.metadata.update(metadata or {"model_status": "structural_control"})
    return result


def _atomic_fp32(tile_op, inst):
    """CANN dav_3510 FP32 builtins as emitted in the calibrated LLVM window.

    set_atomic_f32 changes CTRL[8:6], mode changes CTRL[10:9].
    None only clears the type field. Max/Min write mode before type.
    """
    type_bits = [(6, 1), (7, 0), (8, 0)]
    mode_bits = {VInst.SET_ATOMIC_ADD: [(9, 0), (10, 0)],
                 VInst.SET_ATOMIC_MAX: [(9, 1), (10, 0)],
                 VInst.SET_ATOMIC_MIN: [(9, 0), (10, 1)]}
    if inst is VInst.SET_ATOMIC_NONE:
        writes = [[(6, 0), (7, 0), (8, 0)]]
    elif inst is VInst.SET_ATOMIC_ADD:
        writes = [type_bits, mode_bits[inst]]
    else:
        writes = [mode_bits[inst], type_bits]
    leaves = []
    for group, bits in enumerate(writes):
        register = f"{tile_op.magic}:ctrl_{group}"
        leaves.append(CceInst(VInst.GET_CTRL, args={"src": "CTRL", "dst": register}))
        for bit, value in bits:
            leaves.append(CceInst(VInst.SBITSET1 if value else VInst.SBITSET0,
                                  args={"src": register, "dst": register, "bit": bit}))
        leaves.append(CceInst(VInst.SET_CTRL, args={"src": register, "dst": "CTRL"}))
    result = evaluate_cce_latency(tile_op, leaves)
    result.metadata.update(model_status="scalar_leaves", writes_state="CTRL.atomic",
                           state_consumer="subsequent GM DMA; cross-TileOp state propagation pending")
    return result


def lower_descriptor_state(tile_op: TileOpEntity, state: str) -> TileOpLatency:
    """下沉descriptor state相关内容。"""
    result = evaluate_cce_latency(tile_op, [])
    result.metadata.update({"model_status": "state_only", "state": state})
    return result


__all__ = ["lower_descriptor_state", "lower_direct_state"]


def memory_operand(tensor, *, builder=None):
    """Bind a CCE pointer to storage plus an element offset; no object-name arithmetic."""
    if builder is None:
        builder = VfSegmentBuilder()
    from .reg_api.continuous import indexed_tensor_value
    value = indexed_tensor_value(tensor, 0, builder=builder)
    return {"storage_object_id": value.storage_object_id,
            "byte_base": tensor.start_addr, "offsets": list(value.offsets),
            "dtype": tensor.data_type_str, "mem_loc": tensor.buffer_type,
            "shape": list(tensor.shape), "storage_shape": list(value.storage_shape)}
