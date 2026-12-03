"""Installed VFSim hoists invariants through the existing TileSim bridge."""
import json

import pytest
from vfsimulator import predict_from_program

from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfSegment
from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program


@pytest.mark.parametrize('producer,feedback,expected', [
    ('PSET_B32', False, 1), ('PLT', False, 1), ('PLT', True, 4),
])
def test_mask_motion_preserves_feedback_and_memory(producer, feedback, expected, tmp_path):
    def value(name, storage='Register', dtype='float32', **attrs):
        return Value(name, attrs={'storage': storage, 'dtype': dtype, **attrs})

    mask = value('mask', 'PredicateRegister', 'bool')
    count = value('count', 'Scalar', 'uint32')
    updated = count if feedback else value('updated', 'Scalar', 'uint32')
    x, y = value('x'), value('y')
    src = value('src', 'UB', shape=[64])
    dst = value('dst', 'UB', shape=[64])
    setup = (VfInstOp(VInst.PSET_B32, dst=[mask]) if producer == 'PSET_B32'
             else VfInstOp(VInst.PLT, src=[count], dst=[mask, updated], config={'form': 'b32'}))
    segment = VfSegment(body=[VfLoopOp(4, name='i', body=[
        setup,
        VfInstOp(VInst.VLDS, src=[src], dst=[x]),
        VfInstOp(VInst.VADD, src=[x, x, mask], dst=[y]),
        VfInstOp(VInst.VSTS, src=[y, mask], dst=[dst]),
    ])])
    result = predict_from_program(vf_ir_to_vfsim_program(segment), out_dir=tmp_path)
    events = [json.loads(line) for line in (tmp_path / 'start_by_cycle.json').read_text().splitlines()]
    assert sum(event['op'] == producer for event in events) == expected
    for op in ('VLDS', 'VADD', 'VSTS'):
        assert sum(event['op'] == op for event in events) == 4
    stats = result['raw']['compiler_optimization_stats']
    assert stats['enabled'] is True
    assert stats['hoisted_instruction_count'] == (0 if feedback else 1)
