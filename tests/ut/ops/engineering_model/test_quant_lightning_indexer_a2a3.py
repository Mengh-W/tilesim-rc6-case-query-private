from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp, TaskOp
from core.frontend.ir.mir.verifier import verify_module
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.quant_lightning_indexer.a2a3_ascend_c import EngQuantLightningIndexer


def _operator(**overrides):
    data = {
        "b": 1,
        "s1": 4,
        "s2": 512,
        "n1": 64,
        "sparse_count": 32,
        "block_size": 128,
        **overrides,
    }
    return EngQuantLightningIndexer(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=1, aiv_core_num=2),
        input_dict=data,
        param=OperatorExtraParam(),
    ))


def _ops(nodes):
    result = []
    for node in nodes:
        if isinstance(node, MirOp):
            result.append(node)
        elif isinstance(node, TaskOp | ForOp):
            result.extend(_ops(node.body))
        elif isinstance(node, IfOp):
            result.extend(_ops(node.then_body))
            result.extend(_ops(node.else_body))
    return result


def test_arch22_tiling_and_branch_summary():
    op = _operator()
    op._input_check()
    shape = op._shape_values()
    assert shape["layout_query"] == "BSND"
    assert shape["layout_key"] == "BSND"
    assert shape["sparse_mode"] == 3
    assert op.tiling.s1_base == 4
    assert op.tiling.s2_base == 2048
    assert op.tiling.key_tiles == 1
    assert op.branch_summary()["launch_topology"] == "1AIC+2AIV per CV group"
    assert op.branch_summary()["branch_id"] == "arch22_bsnd_bsnd_int8_sparse3_no_ld"
    assert op._dynamic_shape_assign()["CAUSAL"] == 1
    assert all("GatherMask" not in item for item in op.branch_summary()["substitutions"])


def test_dsl_contains_source_stages_and_ascend_c_apis():
    op = _operator()
    module = dsl_to_mir(op.operator_dsl, op._dynamic_shape_assign())
    verify_module(module)
    tasks = module.funcs[0].body
    assert [task.name for task in tasks] == [
        "qli_vec0_weight", "qli_cube_mm1", "qli_vec1_topk", "qli_vec1_ld",
    ]
    assert [task.attrs["core_type"] for task in tasks] == ["AIV", "AIC", "AIV", "AIV"]

    names = {node.op for node in _ops(tasks)}
    assert {
        "ts.data_copy",
        "ts.data_copy_pad",
        "ts.load_data",
        "ts.mmad",
        "ts.fixpipe",
        "ts.mul",
        "ts.cast",
        "ts.brcb",
        "ts.duplicate",
        "ts.adds_scalar",
        "ts.sort32",
        "ts.mrg_sort",
        "ts.gather_mask",
        "ts.sync_all",
        "ts.data_copy_ub2ub",
        "ts.copy",
    } <= names


def test_end_to_end_uses_only_declared_plain_fallbacks():
    result = _operator().run()
    assert result.latency > 0
    assert result.aic_cycles > 0
    assert result.aiv_cycles > 0
    fallbacks = result._diagnostics["costmodel"]["fallbacks"]
    assert {item["tileop"] for item in fallbacks} == {"copy"}
    assert all(item["used_suite"] == "default" for item in fallbacks)


def test_multi_group_multi_tile_workspace_is_pipe_scoped():
    result = EngQuantLightningIndexer(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=2, aiv_core_num=4),
        input_dict={
            "b": 1,
            "s1": 8,
            "s2": 4096,
            "n1": 64,
            "sparse_count": 32,
            "block_size": 128,
        },
        param=OperatorExtraParam(),
    )).run()
    assert result.latency > 0
    assert {item["tileop"] for item in result._diagnostics["costmodel"]["fallbacks"]} == {"copy"}


def test_measured_bsnd_causal_case_enables_cross_core_ld():
    op = EngQuantLightningIndexer(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=20, aiv_core_num=40),
        input_dict={
            "b": 1,
            "s1": 16,
            "s2": 4096,
            "n1": 64,
            "sparse_count": 2048,
            "layout_query": "BSND",
            "layout_key": "BSND",
            "sparse_mode": 3,
        },
        param=OperatorExtraParam(),
    ))
    op._input_check()
    assert op.tiling.active_cv_groups == 8
    assert op.tiling.fragments_per_query_group == 2
    assert op.tiling.key_tiles_per_fragment == 1
    assert op.tiling.needs_ld
    result = op.run()
    assert result.latency > 0


def test_unsupported_sparse_and_metadata_branches_fail_explicitly():
    with pytest.raises(ValueError, match="sparse_mode 0 or 3"):
        _operator(sparse_mode=2)._input_check()
    with pytest.raises(NotImplementedError, match="cross-core LD"):
        _operator(metadata_splits_s2=True)._input_check()
