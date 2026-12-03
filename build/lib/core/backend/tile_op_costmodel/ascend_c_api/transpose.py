# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A2/A3 lowering for the fixed-size Ascend C ``Transpose`` API."""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.TRANSPOSE, TileOpType.ASCEND_C_API, version=1, arch=ArchFamily.A2_A3)
def ascend_c_api_transpose(tile_op: TileOpEntity) -> TileOpLatency:
    """Lower CANN 9.0 dav_c220 ``Transpose`` to one ``vtranspose``.

    The public API is a fixed 16-by-16 transpose over 16-bit lanes. Tensor
    shape therefore describes storage, not an instruction repeat count.
    """

    operands = tile_op.o_operand or tile_op.i_operand
    if not operands:
        raise ValueError("Transpose requires a tensor operand")
    dtype = operands[0].data_type_str
    if dtype not in {DType.FP16, DType.INT16}:
        raise NotImplementedError("dav_c220 Transpose supports only 16-bit element types")
    result = evaluate_cce_latency(
        tile_op, [CceInst(VInst.VTRANS, dtype=DType.FP16, repeat=1)]
    )
    result.metadata.update({
        "model_status": "instruction_profile",
    })
    return result


__all__ = ["ascend_c_api_transpose"]
