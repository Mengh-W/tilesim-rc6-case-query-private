"""Structured VF address metadata reaches the installed VFSim without prediction stubs."""
import pytest
from vfsimulator import program_to_canonical, predict_from_program
from core.backend.vf_costmodel.vf_program import vf_segment_to_entity, vf_ir_to_vfsim_program
from core.backend.evaluation.duration_provider import _bind_vf_segment
from core.common.entity import VfMemoryAccess
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp, VfSegment


def address_segment(access, config=None):
    buf = Value('buf', attrs={'storage': 'UB', 'dtype': 'fp32', 'shape': [1024]})
    reg = Value('reg', attrs={'storage': 'Register', 'dtype': 'fp32'})
    return VfSegment(body=[VfInstOp(VInst.VLDS, src=[buf], dst=[reg],
        config=config, memory_accesses=access)])


@pytest.mark.parametrize('write', [False, True])
def test_post_update_survives_binding_program_and_canonical(write, tmp_path):
    access = VfMemoryAccess('buf', 'write' if write else 'read', offset='base', span='lanes',
        address_state_id='ptr', update_mode='post_update', post_update_delta_bytes='step')
    segment = address_segment((access,))
    if write:
        inst = segment.body[0]
        inst.inst, inst.src, inst.dst = VInst.VSTS, inst.dst, inst.src
    bound = _bind_vf_segment(segment, {'base': 16, 'lanes': 64, 'step': 256})
    entity = vf_segment_to_entity(bound)
    program = vf_ir_to_vfsim_program(entity)
    record = program.body[0].memory_accesses[0]
    assert (record.offset, record.span, record.address_state_id, record.update_mode,
            record.post_update_delta_bytes) == (16, 64, 'ptr', 'post_update', 256)
    vf = program_to_canonical(program)
    operands = vf.context[0].outputs if write else vf.context[0].inputs
    memory = next(v.memory_access for v in operands if v.memory_access is not None)
    assert memory.address_state_id == 'ptr'
    assert memory.update_mode == 'post_update'
    assert memory.post_update_delta_bytes.constant == 256
    if write:
        # Stores require a produced vector input in the execution model.
        segment.body.insert(0, VfInstOp(VInst.VLDS, src=inst.dst, dst=inst.src))
        program = vf_ir_to_vfsim_program(vf_segment_to_entity(
            _bind_vf_segment(segment, {'base': 16, 'lanes': 64, 'step': 256})))
    assert predict_from_program(program, out_dir=tmp_path, dump_results=False)['cycles'] > 0
    assert segment.body[-1].memory_accesses[0].offset == 'base'


@pytest.mark.parametrize('key', ['address_state_id', 'update_mode', 'post_update_delta_bytes', 'memory_accesses'])
def test_address_semantics_in_config_are_not_silently_ignored(key):
    with pytest.raises(ValueError, match='structured memory_accesses'):
        vf_ir_to_vfsim_program(vf_segment_to_entity(address_segment((), {key: 'invalid'})))


@pytest.mark.parametrize('kwargs', [
    {'update_mode': 'post_update'},
    {'update_mode': 'post_update', 'address_state_id': 'ptr'},
    {'post_update_delta_bytes': 256}, {'span': 0}, {'offset': True},
])
def test_incomplete_address_records_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        VfMemoryAccess('buf', 'read', **kwargs)


@pytest.mark.parametrize('name,kind', [('missing', 'read'), ('reg', 'read'), ('buf', 'write')])
def test_invalid_memory_operand_or_direction_rejected(name, kind):
    program = vf_ir_to_vfsim_program(vf_segment_to_entity(
        address_segment((VfMemoryAccess(name, kind),))))
    with pytest.raises(ValueError):
        program_to_canonical(program)
