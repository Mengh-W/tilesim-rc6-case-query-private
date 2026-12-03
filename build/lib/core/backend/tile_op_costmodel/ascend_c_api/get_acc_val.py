"""dav-c220 GetAccVal -> get_acc_val; operand represents VCADD dependency."""
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.GET_ACC_VAL, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3])
def ascend_c_api_get_acc_val(tile_op: TileOpEntity) -> TileOpLatency:
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("GetAccVal requires a reduction dependency and register result")
    dst = tile_op.o_operand[0]
    if dst.data_type_str is not DType.FP32 or dst.buffer_type is not MemLoc.REG or dst.shape not in ([1], [1, 1]):
        raise ValueError("GetAccVal currently models an FP32 accumulator result")
    return evaluate_cce_latency(tile_op, [CceInst(VInst.GET_ACC_VAL, dtype=DType.FP32, repeat=1)])
