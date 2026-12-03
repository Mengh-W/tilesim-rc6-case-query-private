"""Write-only L1 initialization; never synthesize a GM read or a VEC op."""
import json
import math
from functools import lru_cache
from pathlib import Path
from core.arch import ArchName
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.backend.tile_op_costmodel.entity import TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tileop_model


@lru_cache(maxsize=1)
def _profile():
    path = Path(__file__).resolve().parents[3] / 'config/arc_config/950PR_9579/l1_fill_950PR_9579.json'
    return json.loads(path.read_text())


@tileop_model(TileOpCode.L1_FILL, ArchName.N950PR_9579, model_type='default',
              status='approximation', status_reason='Measured isolated FP16/BF16 L1 fill completion; residual synchronization included; see L1_FILL_SOURCE.md')
@tileop_model(TileOpCode.L1_FILL, ArchName.N950PR_9579, model_type='plain',
              status='approximation', status_reason='Measured isolated FP16/BF16 L1 fill completion; residual synchronization included; see L1_FILL_SOURCE.md')
def l1_fill(request):
    op = request.tile_op
    if op.i_operand or len(op.o_operand) != 1:
        raise ValueError('L1_FILL is a write-only scalar initialization')
    dst = op.o_operand[0]
    if dst.buffer_type != MemLoc.L1 or dst.data_type_str not in (DType.FP16, DType.BF16):
        raise ValueError('L1_FILL profile supports FP16/BF16 L1 only')
    if any(type(dim) is not int or dim < 0 for dim in dst.shape):
        raise ValueError('L1 fill dimensions must be nonnegative integers')
    size = math.prod(dst.shape) * dst.data_type_str.size
    profile = _profile()
    blocks = math.ceil(size / profile['block_bytes'])
    if not blocks:
        return TileOpLatency(0, 0, {CoreUnit.AIC_MTE2: 0})
    points = profile['points']['float16' if dst.data_type_str == DType.FP16 else 'bfloat16']
    if blocks > points[-1][0]:
        raise ValueError('L1 fill exceeds measured 64 KiB range')
    latency = points[0][1]
    for (x0,y0),(x1,y1) in zip(points, points[1:]):
        if x0 <= blocks <= x1:
            latency = y0 + (y1-y0)*(blocks-x0)/(x1-x0)
            break
    return TileOpLatency(latency, latency * op.context.arc_config.clock_freq,
                         {CoreUnit.AIC_MTE2: latency},
                         metadata={'instruction':'create_cbuf_matrix', 'l1_write_bytes': blocks*32,
                                   'calibration':profile['source'], 'limitation':profile['limitation']})
