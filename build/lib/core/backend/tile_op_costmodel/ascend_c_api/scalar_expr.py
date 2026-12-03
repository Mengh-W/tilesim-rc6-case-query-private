"""Native scalar expressions accompanying Ascend C API calls (not vector APIs).

FP32 dependent instruction latencies were measured on 910B1. Unsupported
architecture timing fails explicitly, instead of borrowing vector Sqrt/Div.
"""
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.SCALAR_AIV, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3])
def ascend_c_scalar_expr(tile_op: TileOpEntity) -> TileOpLatency:
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1 or any(
        t.data_type_str is not DType.FP32 or t.buffer_type is not MemLoc.REG or t.shape not in ([1], [1, 1])
        for t in tile_op.i_operand + tile_op.o_operand
    ):
        raise ValueError("Scalar expressions require one FP32 register source and result")
    operation = tile_op.attrs.get("operation")
    mapping = {"neg": VInst.SCALAR_OP, "add": VInst.SCALAR_FADD,
               "sqrt": VInst.SCALAR_FSQRT, "reciprocal": VInst.SCALAR_FDIV}
    if operation not in mapping:
        raise NotImplementedError(f"Unmodeled scalar expression {operation!r}")
    inst = mapping[operation]
    if tile_op.context.arc_config.cce_intrinsic(inst.name, DType.FP32) is None:
        raise NotImplementedError(f"{inst.name} timing is unavailable for this target")
    return evaluate_cce_latency(tile_op, [CceInst(inst, dtype=DType.FP32, repeat=1)])
