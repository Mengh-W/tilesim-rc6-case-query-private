import pytest

from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.effects import EffectKind
from core.frontend.ir.mir.op_defs import BUILTIN_OP_DEFS, get_op_def


def _memory_pipeline_defaults():
    return {
        "pipe_barrier_after": False,
        "pipeline_stage": None,
        "workspace": None,
        "workspace_slot": None,
        "pipeline_role": None,
        "aiv_lane": None,
        "gm_strides": None,
        "gm_allocation": None,
        "gm_slot": None,
    }


def _perf_defaults():
    return {
        **_memory_pipeline_defaults(),
        "input_block_shapes": None,
        "output_block_shape": None,
        "arithmetic_flags": None,
        "operand_transforms": None,
        "ttir_signature": None,
        "ttir_operand_dtypes": None,
    }


def test_builtin_registry_contains_phase2_ops():
    expected = {
        "ts.copy",
        "ts.view",
        "ts.add",
        "ts.sub",
        "ts.mul",
        "ts.div",
        "ts.reduce_sum",
        "ts.reduce_max",
        "ts.reduce_min",
        "ts.broadcast",
        "ts.mmad",
    }

    assert expected.issubset(BUILTIN_OP_DEFS)


@pytest.mark.parametrize(
    ("name", "opcode"),
    [
        ("ts.duplicate", TileOpCode.DUPLICATE),
        ("ts.exp_with_tmp", TileOpCode.EXP),
        ("ts.leaky_relu", TileOpCode.LEAKY_RELU),
        ("ts.ln", TileOpCode.LN),
        ("ts.log", TileOpCode.LOG),
        ("ts.brcb", TileOpCode.BRCB),
        ("ts.data_copy_ub2ub", TileOpCode.DATA_COPY_UB2UB),
        ("ts.block_reduce_max", TileOpCode.BLOCK_REDUCE_MAX),
        ("ts.block_reduce_sum", TileOpCode.BLOCK_REDUCE_SUM),
        ("ts.whole_reduce_max", TileOpCode.WHOLE_REDUCE_MAX),
        ("ts.whole_reduce_sum", TileOpCode.WHOLE_REDUCE_SUM),
        ("ts.data_copy", TileOpCode.DATA_COPY),
        ("ts.data_copy_pad", TileOpCode.DATA_COPY_PAD),
        ("ts.fixpipe", TileOpCode.FIXPIPE),
        ("ts.fixpipe_with_tmp", TileOpCode.FIXPIPE),
        ("ts.sync_all", TileOpCode.SYNC_ALL),
        ("ts.trans_data_to_5hd", TileOpCode.TRANS_DATA_TO_5HD),
        ("ts.set_load_data_repeat", TileOpCode.SET_LOAD_DATA_REPEAT),
        ("ts.reduce_sum_ascend_c", TileOpCode.REDUCE_SUM),
        ("ts.reduce_sum_ascend_c_with_tmp", TileOpCode.REDUCE_SUM),
        ("ts.reduce_max_ascend_c", TileOpCode.REDUCE_MAX),
        ("ts.reduce_max_ascend_c_with_tmp", TileOpCode.REDUCE_MAX),
        ("ts.reduce_min_ascend_c", TileOpCode.REDUCE_MIN),
        ("ts.reduce_min_ascend_c_with_tmp", TileOpCode.REDUCE_MIN),
        ("ts.select_with_bytes_mask", TileOpCode.SELECT_WITH_BYTES_MASK),
        ("ts.compare_scalar", TileOpCode.COMPARE_SCALAR),
        ("ts.set_cmp_mask", TileOpCode.SET_CMP_MASK),
        ("ts.sigmoid", TileOpCode.SIGMOID),
        ("ts.sigmoid_with_tmp", TileOpCode.SIGMOID),
        ("ts.swish", TileOpCode.SWISH),
        ("ts.power", TileOpCode.POWER),
        ("ts.power_tensor_scalar", TileOpCode.POWER),
        ("ts.power_scalar_tensor", TileOpCode.POWER),
        ("ts.softmax", TileOpCode.SOFTMAX),
        ("ts.softmax_with_tmp", TileOpCode.SOFTMAX),
        ("ts.softmax_with_stats", TileOpCode.SOFTMAX),
        ("ts.softmax_with_stats_tmp", TileOpCode.SOFTMAX),
        ("ts.softmax_flash_v2", TileOpCode.SOFTMAX_FLASH_V2),
        ("ts.softmax_flash_v2_with_tmp", TileOpCode.SOFTMAX_FLASH_V2),
        ("ts.softmax_flash_v2_update", TileOpCode.SOFTMAX_FLASH_V2),
        ("ts.softmax_flash_v2_update_with_tmp", TileOpCode.SOFTMAX_FLASH_V2),
        ("ts.topk_ascend_c", TileOpCode.TOPK),
        ("ts.sort", TileOpCode.SORT),
    ],
)
def test_ascend_c_api_schemas_map_to_opcodes(name, opcode):
    assert get_op_def(name).op_code is opcode


def test_copy_schema_declares_read_write_effects():
    op_def = get_op_def("ts.copy")

    assert op_def.op_code is TileOpCode.COPY
    assert [(effect.operand, effect.kind) for effect in op_def.effects] == [
        ("src", EffectKind.READ),
        ("dst", EffectKind.WRITE),
    ]
    assert op_def.normalize_attrs({}) == {
        "async": False,
        "valid_shape": None,
        **_memory_pipeline_defaults(),
    }
    assert op_def.normalize_attrs({
        "workspace": "workspace_1",
        "workspace_slot": "kb % 2",
        "pipeline_stage": 1,
        "pipeline_role": "workspace_1_read",
    }) == {
        **_memory_pipeline_defaults(),
        "async": False,
        "pipe_barrier_after": False,
        "pipeline_stage": 1,
        "workspace": "workspace_1",
        "workspace_slot": "kb % 2",
        "pipeline_role": "workspace_1_read",
        "valid_shape": None,
        "aiv_lane": None,
    }


def test_mmad_schema_defaults_and_resource():
    op_def = get_op_def("ts.mmad")

    assert op_def.op_code is TileOpCode.MMAD
    assert op_def.core_units == (CoreUnit.CUBE,)
    assert op_def.normalize_attrs({}) == {
        "accumulate": True,
        "transpose_a": False,
        "transpose_b": False,
        **_perf_defaults(),
    }
    assert [(effect.operand, effect.kind) for effect in op_def.effects] == [
        ("a", EffectKind.READ),
        ("b", EffectKind.READ),
        ("acc", EffectKind.READ_WRITE),
    ]


def test_reduce_schema_requires_axis_and_type_checks_it():
    op_def = get_op_def("ts.reduce_sum")

    with pytest.raises(ValueError, match="Missing required attr 'axis'"):
        op_def.normalize_attrs({})

    assert op_def.normalize_attrs({"axis": 1}) == {"axis": 1, "keepdim": False, "independent_reductions": False, "reduction_combiner": None, "reduction_padding_valid": None, **_perf_defaults()}

    with pytest.raises(TypeError, match="must be int"):
        op_def.normalize_attrs({"axis": "1"})


def test_high_level_multi_output_schemas_freeze_source_operands():
    assert get_op_def("ts.softmax_with_stats").inputs == ("src",)
    assert get_op_def("ts.softmax_with_stats").outputs == ("dst", "sum", "max")
    assert get_op_def("ts.softmax_with_stats_tmp").inputs == ("src", "workspace")
    assert get_op_def("ts.softmax_flash_v2").outputs == ("dst", "exp_sum", "max")
    assert get_op_def("ts.softmax_flash_v2_update_with_tmp").inputs == (
        "src",
        "in_exp_sum",
        "in_max",
        "workspace",
    )
    assert get_op_def("ts.softmax_flash_v2_update").outputs == ("dst", "exp_sum", "max", "exp_max")
    assert get_op_def("ts.topk_ascend_c").inputs == ("src", "src_index", "finish", "workspace")
    assert get_op_def("ts.topk_ascend_c").outputs == ("values", "indices")
    assert [(effect.operand, effect.kind) for effect in get_op_def("ts.topk_ascend_c").effects] == [
        ("src", EffectKind.READ_WRITE),
        ("src_index", EffectKind.READ),
        ("finish", EffectKind.READ),
        ("workspace", EffectKind.READ_WRITE),
        ("values", EffectKind.WRITE),
        ("indices", EffectKind.WRITE),
    ]
    assert get_op_def("ts.sort").inputs == ("src", "src_index", "workspace")
    assert get_op_def("ts.sort").outputs == ("dst", "dst_index")


def test_high_level_workspace_schemas_preserve_tensor_effects():
    select = get_op_def("ts.select_with_bytes_mask")
    assert select.inputs == ("src", "mask", "workspace")
    assert [(effect.operand, effect.kind) for effect in select.effects] == [
        ("src", EffectKind.READ),
        ("mask", EffectKind.READ_WRITE),
        ("workspace", EffectKind.READ_WRITE),
        ("dst", EffectKind.WRITE),
    ]
    assert get_op_def("ts.exp_with_tmp").inputs == ("src", "workspace")
    assert get_op_def("ts.sigmoid_with_tmp").inputs == ("src", "workspace")


def test_composite_api_workspace_and_address_list_schemas_are_explicit():
    assert get_op_def("ts.fixpipe_with_tmp").inputs == ("src", "cbuf_workspace")
    reduce_with_tmp = get_op_def("ts.reduce_sum_ascend_c_with_tmp")
    assert reduce_with_tmp.inputs == ("src", "workspace")
    assert ("workspace", EffectKind.READ_WRITE) in [
        (effect.operand, effect.kind) for effect in reduce_with_tmp.effects
    ]
    trans = get_op_def("ts.trans_data_to_5hd")
    assert trans.inputs == tuple(f"src{index}" for index in range(16))
    assert trans.outputs == tuple(f"dst{index}" for index in range(16))
    assert get_op_def("ts.set_load_data_repeat").core_units == ()

def test_bool_attr_rejects_int_values():
    op_def = get_op_def("ts.mmad")

    with pytest.raises(TypeError, match="must be bool"):
        op_def.normalize_attrs({"accumulate": 1})


def test_view_schema_requires_offsets_and_sizes_lists():
    op_def = get_op_def("ts.view")

    assert op_def.normalize_attrs({"offsets": [0, 1], "sizes": [16, 16]}) == {
        "offsets": [0, 1],
        "sizes": [16, 16],
    }

    with pytest.raises(TypeError, match="must be list"):
        op_def.normalize_attrs({"offsets": (0, 1), "sizes": [16, 16]})


def test_unknown_schema_raises_key_error():
    with pytest.raises(KeyError, match="Unknown MIR op schema"):
        get_op_def("ts.unknown")
