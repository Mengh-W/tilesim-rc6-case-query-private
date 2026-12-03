"""Storage information must survive lowering independently of operand names."""

import pytest

from core.backend.tile_op_costmodel.entity import TileOpLatency  # Initialize model registry.
from core.backend.vf_costmodel.entity import VfInstEntity, VfSegmentEntity, VfStorageKind
from core.backend.vf_costmodel.vf_program import (
    vf_ir_to_vfsim_program,
    vf_segment_to_entity,
)
from core.common.entity import MemLoc
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfSegment


def _value(name, storage, dtype="float32"):
    return Value(name, attrs={"mem_loc": storage, "dtype": dtype, "shape": [64]})


def test_misleading_names_do_not_determine_storage_and_mixed_dtype_survives():
    memory = _value("V_input", MemLoc.UB, "float16")
    half = _value("mem_half", MemLoc.REG, "float16")
    full = _value("plain", MemLoc.REG)
    entity = vf_segment_to_entity(VfSegment(body=[
        VfInstOp(VInst.VLDS, src=[memory], dst=[half]),
        VfInstOp(VInst.VCVT_F16_TO_F32, src=[half], dst=[full]),
    ]))
    assert entity.values["V_input"].storage is VfStorageKind.UB
    assert entity.values["V_input"].storage_object_id == "V_input"
    assert entity.values["mem_half"].storage is VfStorageKind.REGISTER
    assert entity.values["mem_half"].dtype == "fp16"
    assert entity.values["plain"].dtype == "fp32"
    assert entity.body[1].src == ["mem_half"]
    assert entity.body[1].dst == ["plain"]
    assert entity.values["plain"].storage_object_id is None


def test_distinct_operand_names_are_preserved_verbatim():
    a = _value("x.y", MemLoc.REG)
    b = _value("x_y", MemLoc.REG)
    c = _value("out", MemLoc.REG)
    segment = VfSegment(body=[VfInstOp(VInst.VADD, src=[a, b], dst=[c])])
    entity = vf_segment_to_entity(segment)
    assert len(entity.values) == 3
    inst = entity.body[0]
    assert len(set(inst.src + inst.dst)) == 3
    inst = vf_ir_to_vfsim_program(entity).body[0]
    assert inst.src == ["x.y", "x_y"]
    assert inst.dst == ["out"]


def test_scalar_and_loop_references_keep_explicit_input_types():
    acc = _value("acc", MemLoc.REG)
    scalar = Value("mem_scalar", attrs={"storage": "Scalar", "dtype": "int32", "const": 3})
    node = VfInstOp(VInst.VADDS, src=[acc, scalar], dst=[acc])
    entity = vf_segment_to_entity(VfSegment(body=[VfLoopOp(count=4, body=[node])]))
    assert entity.values["mem_scalar"].storage is VfStorageKind.SCALAR
    assert entity.values["mem_scalar"].dtype == "s32"
    assert len(entity.values) == 2
    assert entity.body[0].count == 4
    assert entity.body[0].body[0].src == ["acc", "mem_scalar"]


def test_ub_views_preserve_storage_identity_and_element_offsets():
    first = Value("view", origin_name="buffer", attrs={
        "mem_loc": MemLoc.UB, "dtype": "float32", "shape": [64],
        "region": {"offsets": [0], "sizes": [64]},
    })
    second = Value("second_view", origin_name="buffer", attrs={
        **first.attrs, "region": {"offsets": [64], "sizes": [64]},
    })
    dst = _value("dst", MemLoc.REG)
    entity = vf_segment_to_entity(VfSegment(body=[
        VfInstOp(VInst.VLDS, src=[first], dst=[dst]),
        VfInstOp(VInst.VLDS, src=[second], dst=[dst]),
    ]))
    a = entity.values[entity.body[0].src[0]]
    b = entity.values[entity.body[1].src[0]]
    assert a.storage_object_id == b.storage_object_id == "buffer"
    assert a.offsets == (0,)
    assert b.offsets == (64,)


@pytest.mark.parametrize("operand,match", [
    (Value("V_guess", attrs={"dtype": "float32"}), "missing explicit storage"),
    (Value("constant", type="int", attrs={"const": 3}), "missing explicit storage"),
    (Value("scalar", type="int", attrs={"storage": "Scalar", "const": 3}), "missing dtype"),
    (_value("mem_gm", MemLoc.GM), "Unsupported VF memory location"),
    (_value("unknown", MemLoc.REG, "not_a_dtype"), "Unsupported VF dtype"),
])
def test_missing_or_unsupported_types_are_not_guessed_from_names(operand, match):
    with pytest.raises(ValueError, match=match):
        vf_segment_to_entity(VfSegment(body=[VfInstOp(VInst.VABS, src=[operand], dst=[operand])]))


def test_missing_backend_value_metadata_is_rejected():
    entity = VfSegmentEntity(body=[VfInstEntity("VABS", src=["V_x"], dst=["V_x"])])
    with pytest.raises(ValueError, match="no matching typed value"):
        vf_ir_to_vfsim_program(entity)


def test_placeholder_stays_filtered_from_program():
    value = _value("placeholder", MemLoc.REG)
    entity = vf_segment_to_entity(VfSegment(body=[
        VfInstOp(VInst.VPLACEHOLDER, src=[value], dst=[value]),
    ]))
    assert vf_ir_to_vfsim_program(entity).body == []


@pytest.mark.parametrize("source,reason", [
    ("VBS32", "vf_external_instruction"),
    ("CLEAR_SPR_AR", "vfsim_0_4_0_has_no_AR_state_dependency"),
    ("VDIV_UINT32", "vfsim_0_4_0_has_no_uint32_divide_form"),
])
def test_unsupported_work_is_diagnostic_and_does_not_block_native_program(source, reason):
    from core.backend.vf_costmodel.vf_program import collect_vf_placeholders

    value = _value("native", MemLoc.REG)
    segment = VfSegment(body=[
        VfInstOp(VInst.VPLACEHOLDER, src=[value], dst=[value],
                 config={"source_op": source, "reason": reason}),
        VfInstOp(VInst.VABS, src=[value], dst=[value]),
    ])
    assert collect_vf_placeholders(segment)[0]["source_op"] == source
    assert [inst.op for inst in vf_ir_to_vfsim_program(segment).body] == ["VABS"]


def test_equal_named_inputs_share_one_entry_even_for_distinct_python_objects():
    a = _value("input", MemLoc.REG)
    b = _value("input", MemLoc.REG)
    entity = vf_segment_to_entity(VfSegment(body=[VfInstOp(VInst.VADD, src=[a, b], dst=[a])]))
    assert list(entity.values) == ["input"]
    assert entity.body[0].src == ["input", "input"]
    assert entity.body[0].dst == ["input"]


@pytest.mark.parametrize("change", [
    {"dtype": "float16"},
    {"mem_loc": MemLoc.UB},
    {"shape": [128]},
])
def test_conflicting_same_named_inputs_fail_instead_of_being_renamed(change):
    first = _value("same", MemLoc.REG)
    second = Value("same", attrs={**first.attrs, **change})
    with pytest.raises(ValueError, match="Conflicting VF operand metadata for 'same'"):
        vf_segment_to_entity(VfSegment(body=[VfInstOp(VInst.VADD, src=[first, second], dst=[first])]))


def test_changed_metadata_on_same_object_is_not_hidden_by_identity_cache():
    from core.backend.vf_costmodel.vf_program import _OperandRegistry
    registry = _OperandRegistry()
    value = _value("operand", MemLoc.REG)
    registry.register_value(value)
    value.attrs["dtype"] = "float16"
    with pytest.raises(ValueError, match="Conflicting VF operand metadata"):
        registry.register_value(value)


def test_placeholder_does_not_require_supported_vfsim_operand_dtype():
    source = _value("indices", MemLoc.UB, "int64")
    destination = _value("index", MemLoc.REG, "int32")
    segment = VfSegment(body=[
        VfInstOp(VInst.VPLACEHOLDER, src=[source], dst=[destination], config={"reason": "int64 cast"}),
        VfInstOp(VInst.VABS, src=[destination], dst=[destination]),
    ])
    entity = vf_segment_to_entity(segment)
    assert list(entity.values) == ["index"]
    assert vf_ir_to_vfsim_program(entity).body[0].op == "VABS"
