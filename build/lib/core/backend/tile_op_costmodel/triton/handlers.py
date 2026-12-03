"""Price Triton compute and copy TileOps for the shared scheduler."""
from core.arch import ArchFamily
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.plain_ops.copy_op import plain_copy
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode, TileOpType

from .contracts import OPCODES, packet_for_tileop
from .interpolation import MissingShapeCalibration, resolver_for


class UnsupportedTritonTileOp(ValueError):
    """The lowered TileOp cannot be represented by a calibration contract."""


class MissingTritonCalibration(ValueError):
    def __init__(self, spec, reason):
        self.spec = spec
        super().__init__(reason + ': ' + spec['key'])


@tile_op_handler(list(OPCODES), TileOpType.TRITON, version=1, arch=ArchFamily.A5)
def triton_compute(tile_op: TileOpEntity) -> TileOpLatency:
    context = tile_op.context
    if context is None:
        raise ValueError('Triton calibration requires an explicit hardware context')
    if not context.data_dir:
        raise ValueError('Triton costmodel requires data_dir')
    pipe_barrier = tile_op.attrs.get('pipe_barrier_after', False)
    if type(pipe_barrier) is not bool or type(context.barrier) is not bool:
        raise ValueError('Triton barrier mode must resolve to a boolean')
    resolver = resolver_for(context.data_dir, context.barrier or pipe_barrier)
    contract = resolver.contract
    if (contract.get('target') != 'Ascend' + context.arc_config.spec_name or contract.get('backend') != 'triton_simd'
            or contract.get('boundary') != 'retained_vf' or contract.get('output_slots') != 2
            or contract.get('timing_protocol') != 'completed_compute_window-v2'):
        raise ValueError('Incompatible Triton measurement contract')
    try:
        spec = packet_for_tileop(tile_op)
    except ValueError as exc:
        raise UnsupportedTritonTileOp(str(exc)) from exc
    try:
        latency, resolved = resolver.resolve(spec)
    except MissingShapeCalibration as exc:
        raise MissingTritonCalibration(spec, str(exc)) from exc
    # A includes the completed timing-window boundary B; G belongs to the probe
    # loop. Neither is charged per operator node. Q is retained as evidence but
    # NOT silently used as completion or as an inter-event overlap correction.
    metadata = dict(
        model='triton_single_tileop_completion', status='approximation',
        **resolved, packet=spec,
        fusion_mode='unmodeled', same_pipeline_overlap='shared_scheduler_serializes_complete_events',
        cycles_basis='latency_us * nominal_AIV_MHz; not measured physical core cycles')
    cube=tile_op.opcode is TileOpCode.GEMM
    clock=context.arc_config.clock_freq if cube else context.arc_config.aiv_clock_freq
    if cube:metadata['cycles_basis']='latency_us * nominal_AIC_MHz; not measured physical core cycles'
    return TileOpLatency(latency, latency * clock,
                         {CoreUnit.CUBE if cube else CoreUnit.VEC: latency}, metadata=metadata)


@tile_op_handler(TileOpCode.COPY, TileOpType.TRITON, version=1, arch=ArchFamily.A5)
def triton_copy(tile_op: TileOpEntity) -> TileOpLatency:
    result = plain_copy(tile_op)
    result.metadata = {**result.metadata, 'transfer_model': 'existing_plain_copy_bandwidth',
                       'triton_compute_calibration_used': False}
    return result
