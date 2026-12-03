"""Dtype-only fallback preserves instructions, operands and memory geometry."""
import copy
import pytest
from vfsimulator import VfSimInst, VfSimLoop, VfSimProgram, VfSimValue, StorageKind, program_to_canonical
from core.backend.vf_costmodel.dtype_fallback import apply_fp16_dtype_fallback, dtype_fallback_records


def program(op='VDUP', form='s8'):
    return VfSimProgram(body=[VfSimInst(op,src=['s'],dst=['r'],form=form)], values={
        's':VfSimValue('s',StorageKind.SCALAR,'s32'),
        'r':VfSimValue('r',StorageKind.REGISTER,'s8',shape=(256,)),
    },dtype='s8')


@pytest.mark.parametrize('op,form',[('VDUP','s8'),('VBR','s16'),('VDUP',None)])
def test_supported_opcode_unsupported_dtype_uses_fp16(op,form):
    p=program(op,form);values=copy.deepcopy(p.values)
    from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG
    # VFSim 0.3 normalizes s8 to int8 and supports that inferred VDUP form.
    inferred_supported = (form is None and p.values['r'].dtype in
                          DEFAULT_INSTRUCTION_CATALOG.lookup(op).forms)
    apply_fp16_dtype_fallback(p)
    if inferred_supported:
        assert p.body[0].form is None and p.values == values
        assert not dtype_fallback_records(p)
        program_to_canonical(p)
        return
    assert p.body[0].op==op and p.body[0].form=='fp16'
    assert p.values==values
    assert p.body[0].src==['s'] and p.body[0].dst==['r']
    assert dtype_fallback_records(p)[0]['used_form']=='fp16'
    program_to_canonical(p)


@pytest.mark.parametrize('form',['fp16','fp32','b16','b32'])
def test_supported_forms_are_unchanged(form):
    p=program(form=form);before=copy.deepcopy(p)
    apply_fp16_dtype_fallback(p)
    assert p==before


@pytest.mark.parametrize('op,form',[('UNSUPPORTED_TEST_OP','s8'),('VCVT','s8_to_fp64'),('VDUP','invalid_mode')])
def test_non_dtype_or_unknown_opcode_is_not_masked(op,form):
    p=program(op,form);apply_fp16_dtype_fallback(p)
    assert p.body[0].form==form
    assert not dtype_fallback_records(p)


def test_store_keeps_original_byte_geometry_and_loop_structure():
    inst=VfSimInst('VSTAS',src=[],dst=['ub'],form='i8',config={'align_state_operation':'consume','align_state_id':'a'})
    p=VfSimProgram(body=[VfSimLoop(count=3,body=[inst])],values={
        'ub':VfSimValue('ub',StorageKind.UB,'s8',shape=(128,),storage_object_id='buf',offsets=(64,),storage_shape=(256,))},dtype='s8')
    old=copy.deepcopy(p.values)
    apply_fp16_dtype_fallback(p)
    assert p.body[0].count==3 and inst.form=='fp16'
    assert p.values==old
    assert dtype_fallback_records(p)[0]['instruction_path']=='body[0].body[0]'
    program_to_canonical(p)


def test_missing_operands_still_fail_validation():
    p=program();p.body[0].src=[]
    apply_fp16_dtype_fallback(p)
    with pytest.raises(ValueError,match='expected'):
        program_to_canonical(p)
