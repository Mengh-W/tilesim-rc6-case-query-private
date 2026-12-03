"""dav-c220 LocalTensor.SetValue: scalar register store to UB."""
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.SET_VALUE, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3])
def ascend_c_api_set_value(tile_op: TileOpEntity) -> TileOpLatency:
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("SetValue requires a scalar source and UB destination")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if src.buffer_type is not MemLoc.REG or any(t.data_type_str is not DType.FP32 or t.shape not in ([1], [1, 1]) for t in (src, dst)):
        raise ValueError("SetValue currently models one FP32 scalar")
    if dst.buffer_type is not MemLoc.UB:
        raise ValueError("SetValue requires a UB destination")
    return evaluate_cce_latency(tile_op, [CceInst(VInst.SCALAR_UB_STORE, dtype=DType.FP32, repeat=1,
        args={"dependency_source": tile_op.attrs.get("dependency_source", "scalar_ub")})])
