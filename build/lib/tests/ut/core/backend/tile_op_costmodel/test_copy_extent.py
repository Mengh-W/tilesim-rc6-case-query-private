from types import SimpleNamespace

from core.backend.tile_op_costmodel.plain_ops.copy_op import _copy_request
from core.common.entity import DType, MemLoc


def test_plain_copy_does_not_guess_payload_from_smaller_allocation():
    src = SimpleNamespace(
        buffer_type=MemLoc.GM, shape=[1024, 64], data_type_str=DType.BF16
    )
    dst = SimpleNamespace(
        buffer_type=MemLoc.L1,
        shape=[1024, 1024, 1024, 1024],
        data_type_str=DType.BF16,
    )

    request = _copy_request(src, dst, core_count=1)

    assert request.burst == 1024**3
    assert request.burst_len == 1024 * DType.BF16.size


def test_hivm_copy_emits_explicit_logical_payload_for_padded_local_buffer():
    from tests.ut.core.frontend.adaptor.hivm.test_hivm_scalar_state import stream
    evaluator, task = stream('''
%c0 = arith.constant 0 : index
%local = hivm.hir.pointer_cast(%c0) : memref<128xi32, #hivm.address_space<ub>>
%logical = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16], strides: [1] : memref<?xi32, #hivm.address_space<gm>> to memref<16xi32, #hivm.address_space<gm>>
hivm.hir.load ins(%logical : memref<16xi32, #hivm.address_space<gm>>) outs(%local : memref<128xi32, #hivm.address_space<ub>>)
''')
    op = next(op for op, env in evaluator._iter_ops(task.body,task) if op.op == 'ts.copy')
    assert op.attrs['valid_shape'] == [16]
    assert op.effects[1].region.sizes == (128,)
    # The public duration provider applies the contract to both operands.
    from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
    from core.frontend.ir.mir.event_view import Event
    from core.common.tile_op_enum import TileOpCode
    event = Event(0,TileOpCode.COPY,reads=[op.effects[0].region],writes=[op.effects[1].region],attrs={'valid_shape':(16,)})
    from core.arch import ArchName, BuiltinHardwareTarget
    from core.common.backend_config import BackendConfig, resolve_backend
    provider = MirCostModelDurationProvider(resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579))))
    inputs,outputs = provider._event_regions(event)
    assert inputs[0].sizes == outputs[0].sizes == (16,)


def test_copy_logical_payload_can_have_different_rank_from_physical_nz_buffer():
    from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
    from core.frontend.ir.mir.event_view import Event
    from core.frontend.ir.mir.effects import TensorRegion
    from core.common.tile_op_enum import TileOpCode
    from core.arch import ArchName, BuiltinHardwareTarget
    from core.common.backend_config import BackendConfig, resolve_backend
    src = TensorRegion('gm', (5, 0), (32, 128), MemLoc.GM, DType.BF16)
    dst = TensorRegion('l1', (0, 0, 0, 0), (8, 2, 16, 16), MemLoc.L1, DType.BF16)
    event = Event(0, TileOpCode.COPY, reads=[src], writes=[dst], attrs={'valid_shape':(32,128)})
    provider = MirCostModelDurationProvider(resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579))))
    inputs, outputs = provider._event_regions(event)
    assert inputs[0].sizes == outputs[0].sizes == (32,128)
    assert inputs[0].offsets == (5,0)
    assert outputs[0].offsets == (0,0)
    assert event.writes[0] is dst and dst.sizes == (8,2,16,16)
    assert event.reads[0] is src
