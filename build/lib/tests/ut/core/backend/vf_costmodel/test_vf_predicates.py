"""Structured TileSim VF input preserves predicate and multi-result dataflow."""
import json

import pytest
from vfsimulator import StorageKind, program_to_canonical, predict_from_program

from core.common.entity import MemLoc
from core.common.vinst import VInst
from core.frontend.dsl.ast_to_mir import DslLowerer
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfSegment
from core.backend.vf_costmodel.entity import VfStorageKind, VfValueEntity
from core.backend.vf_costmodel.vf_program import vf_segment_to_entity, vf_ir_to_vfsim_program


def value(name, dtype='float32', storage='Register', **attrs):
    return Value(name, attrs={'storage': storage, 'dtype': dtype, **attrs})


def segment():
    mask = value('mask', 'bool', 'PredicateRegister', mem_loc=MemLoc.REG)
    pred = value('p', 'bool', 'PredicateRegister')
    x, y = value('x'), value('y')
    buf = value('buf', storage='UB', shape=[128])
    return VfSegment(body=[
        VfInstOp(VInst.PSET_B32, dst=[mask]),
        VfInstOp(VInst.VLDS, src=[buf], dst=[x]),
        VfInstOp(VInst.VCMP_GT, src=[x, x, mask], dst=[pred]),
        VfInstOp(VInst.VSEL, src=[x, x, pred], dst=[y]),
        VfInstOp(VInst.VSTS, src=[y, mask], dst=[buf]),
    ])


def program(s=None):
    return vf_ir_to_vfsim_program(vf_segment_to_entity(s or segment()))


def test_predicate_names_storage_and_definitions_survive_bridge(tmp_path):
    entity = vf_segment_to_entity(segment())
    assert entity.dtype == 'fp32'  # First PSET's bool is not vector precision.
    assert entity.values['mask'].storage is VfStorageKind.PREDICATE_REGISTER
    assert entity.body[2].src == ['x', 'x', 'mask']
    assert entity.body[2].dst == ['p']
    p = vf_ir_to_vfsim_program(entity)
    assert p.values['mask'].storage is StorageKind.PREDICATE_REGISTER
    vf = program_to_canonical(p)
    assert vf.schema_version == 2
    assert vf.context[2].inputs[-1].value_id == vf.context[0].outputs[0].value_id
    assert vf.context[3].inputs[-1].value_id == vf.context[2].outputs[0].value_id
    assert vf.context[2].form == 'fp32'
    assert predict_from_program(p, out_dir=tmp_path)['cycles'] > 0
    rows = {r['op']: r for r in map(json.loads, (tmp_path/'start_by_cycle.json').read_text().splitlines())}
    assert rows['VSEL']['preg_src'][-1] == rows['VCMP_GT']['preg_dst'][0]
    assert rows['VCMP_GT']['preg_dst'][0].startswith('pred')


def test_predicate_loop_carried_dependency(tmp_path):
    s = segment()
    mask = s.body[0].dst[0]
    s.body[2:4] = [VfLoopOp(6, body=[
        VfInstOp(VInst.PAND, src=[mask, mask, mask], dst=[mask]),
        *s.body[2:4],
    ], name='i')]
    p = program(s)
    vf = program_to_canonical(p)
    carried = next(c for c in vf.context[2].carried_values if c.logical_id == 'mask')
    assert carried.entry_value_id == vf.context[0].outputs[0].value_id
    assert vf.context[2].body[0].inputs[0].value_id == carried.entry_value_id
    p.uarch = {'physical_predicate_registers': 3}
    assert predict_from_program(p, out_dir=tmp_path, dump_results=False)['cycles'] > 0


@pytest.mark.parametrize('kind', ['missing_producer', 'missing_mask', 'ordinary_bool'])
def test_incomplete_predicate_input_is_rejected(kind):
    s = segment()
    if kind == 'missing_producer':
        s.body.pop(0)
    elif kind == 'missing_mask':
        s.body[2].src.pop()
    else:
        s.body[2].dst[0].attrs['storage'] = 'Register'
    with pytest.raises(ValueError):
        program_to_canonical(program(s))


@pytest.mark.parametrize('attrs', [
    {'storage': 'PredicateRegister', 'dtype': 'float32'},
    {'storage': 'PredicateRegister', 'dtype': 'bool', 'mem_loc': MemLoc.UB},
])
def test_invalid_predicate_metadata_rejected(attrs):
    s = VfSegment(body=[VfInstOp(VInst.PSET_B32, dst=[Value('p', attrs=attrs)])])
    with pytest.raises(ValueError):
        vf_segment_to_entity(s)
    with pytest.raises(ValueError):
        VfValueEntity('p', VfStorageKind.PREDICATE_REGISTER, 'fp32')


def test_bool_register_is_not_silently_promoted():
    s = VfSegment(body=[VfInstOp(VInst.VDUP,
        src=[value('bit', 'bool', 'Scalar')], dst=[value('ordinary', 'bool')])])
    assert vf_segment_to_entity(s).values['ordinary'].storage is VfStorageKind.REGISTER


def test_predicates_are_not_external_tensor_operands():
    op = DslLowerer()._build_vf_op(segment(), loc=None)
    assert all(v.attrs['storage'] == 'UB' for v in op.inputs + op.outputs)
    assert len(op.effects) == 2


@pytest.mark.parametrize('op', [VInst.VINTLV, VInst.VDINTLV])
def test_dual_result_load_and_rearrange_reach_core(tmp_path, op):
    s = segment()
    buf, x, y = s.body[1].src[0], s.body[1].dst[0], s.body[3].dst[0]
    s.body[1:4] = [
        VfInstOp(VInst.VLDS, src=[buf], dst=[x, y], config={'catalog_mode': 'DINTLV_B32'}),
        VfInstOp(op, src=[x, y], dst=[x, y]),
    ]
    p = program(s)
    assert p.body[1].dst == ['x', 'y']
    vf = program_to_canonical(p)
    load, rearrange = vf.context[1:3]
    assert load.opcode == 'VLDS'
    access = load.inputs[0].memory_access
    assert (access.span, access.address_unit_bytes) == (512, 1)
    assert [v.value_id for v in rearrange.inputs] == [v.value_id for v in load.outputs]
    assert predict_from_program(p, out_dir=tmp_path, dump_results=False)['cycles'] > 0
    s.body[1].dst = [x, x]
    with pytest.raises(ValueError, match='distinct'):
        program_to_canonical(program(s))


@pytest.mark.parametrize('dtype', ['uint16', 'uint32'])
def test_movvp_operand_types_and_form(dtype):
    src = value('bits', dtype)
    dst = value('p', 'bool', 'PredicateRegister')
    p = program(VfSegment(body=[VfInstOp(VInst.MOVVP, src=[src], dst=[dst])]))
    vf = program_to_canonical(p)
    assert vf.context[0].form == dtype
    assert p.values['bits'].dtype == dtype


def test_catalog_instruction_names_are_available():
    # A signature table is not duplicated here; the enum only names instructions.
    from importlib.resources import files
    catalog = json.loads(files('vfsimulator').joinpath('configs/instruction_catalog.json').read_text())
    for name, spec in catalog['instructions'].items():
        inst = VInst.from_str(name)
        assert inst.mnemonic == name
        assert inst.inst_class.value == spec['class']
    # HiVM preserves this name; VFSim 0.3 requires mode-aware lowering.
    assert VInst.from_str('VLDSX2').inst_class.value == 'load'
    with pytest.raises(ValueError):
        VInst.from_str('UNKNOWN_TEST_INSTRUCTION')
