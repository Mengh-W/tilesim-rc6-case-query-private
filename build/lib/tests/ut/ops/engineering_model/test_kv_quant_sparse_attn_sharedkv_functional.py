# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.tile_op_costmodel.entity import TileOpLatency
from core.common.entity import BackendType, CoreUnit, OpType
from core.common.op_registry import op_registry
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.kv_quant_sparse_attn_sharedkv.a5 import (
    EngKvQuantSparseAttnSharedkv,
    kv_quant_sparse_attn_sharedkv,
)


TARGET = BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=2, aiv_core_num=4)


def _input(*, target=TARGET, param=None, **overrides):
    data = {
        "b": 1,
        "s1": 1,
        "n1": 64,
        "n2": 1,
        "d": 512,
        "kv_d": 640,
        "s2": 128,
        "ori_block_size": 128,
        "actual_kv_lengths": [128],
        "kv_quant_mode": 1,
        "tile_size": 64,
        "rope_head_dim": 64,
        "softmax_scale": 0.04419417,
        "cmp_ratio": 1,
        "ori_mask_mode": 4,
        "cmp_mask_mode": 3,
        "ori_win_left": 127,
        "ori_win_right": 0,
        "layout_q": "BSND",
        "layout_kv": "PA_ND",
    }
    data.update(overrides)
    return OperatorInput(
        target=target,
        input_dict=data,
        param=param or OperatorExtraParam(),
    )


@pytest.fixture
def vf_cost_stub(monkeypatch):
    import core.backend.evaluation.duration_provider as duration_provider

    def predict(_segment, arc_config, **_kwargs):
        cycles = 11
        latency = cycles / arc_config.clock_freq
        return TileOpLatency(
            latency=latency,
            cycles=cycles,
            unit_latency={CoreUnit.VEC: latency},
        )

    monkeypatch.setattr(duration_provider, "predict_vf_latency", predict)


def _walk(nodes):
    for node in nodes:
        yield node
        for attr in ("body", "then_body", "else_body"):
            child = getattr(node, attr, None)
            if child:
                yield from _walk(child)


def _flatten_vf(nodes):
    for node in nodes:
        if isinstance(node, VfInstOp):
            yield node
        elif isinstance(node, VfLoopOp):
            yield from _flatten_vf(node.body)


@pytest.mark.parametrize(
    ("overrides", "mode", "split_g"),
    [
        ({}, "SWA", False),
        ({"kv_quant_mode": 10, "kv_dtype": "HIFLOAT8"}, "SWA", False),
        ({"has_cmp": True, "cmp_ratio": 4, "cmp_selected_tokens": 128}, "CFA", False),
        (
            {
                "has_cmp": True,
                "has_sparse": True,
                "cmp_ratio": 4,
                "sparse_count": 128,
                "cmp_selected_tokens": 128,
                "n1": 128,
            },
            "SCFA",
            True,
        ),
    ],
)
def test_kvqsa_replays_reachable_template_modes(overrides, mode, split_g):
    op = EngKvQuantSparseAttnSharedkv(_input(**overrides))
    op._input_check()
    summary = op.branch_summary()
    assert summary["template_mode"] == mode
    assert summary["split_g"] is split_g
    assert summary["tile_counts"]["ori"] == 1


def test_kvqsa_rejects_unreachable_public_parameters():
    with pytest.raises(ValueError, match="N1"):
        EngKvQuantSparseAttnSharedkv(_input(n1=32))._input_check()
    with pytest.raises(ValueError, match="cmp_sparse_indices"):
        EngKvQuantSparseAttnSharedkv(_input(has_sparse=True))._input_check()
    with pytest.raises(ValueError, match="return_softmax_lse"):
        EngKvQuantSparseAttnSharedkv(_input(return_softmax_lse=True))._input_check()


def test_kvqsa_rejects_split_g_without_a_core_pair():
    target = BuiltinHardwareTarget(ArchName.N950PR_9579, aic_core_num=1, aiv_core_num=2)
    op = EngKvQuantSparseAttnSharedkv(_input(
        target=target, n1=128, s2=1028, actual_kv_lengths=[1028], has_cmp=True, cmp_ratio=4,
    ))
    with pytest.raises(ValueError, match="(?i)split.?g"):
        op.run()


def test_kvqsa_lowers_source_stages_and_vf_ids():
    op = EngKvQuantSparseAttnSharedkv(
        _input(
            has_cmp=True,
            has_sparse=True,
            cmp_ratio=4,
            sparse_count=128,
            cmp_selected_tokens=128,
        )
    )
    module = dsl_to_mir(kv_quant_sparse_attn_sharedkv, op._dynamic_shape_assign())
    nodes = list(_walk(module.funcs[0].body))
    task_names = {getattr(node, "name", None) for node in module.funcs[0].body}
    assert {
        "kvqsa_dequant_ori",
        "kvqsa_dequant_cmp",
        "kvqsa_load_qk",
        "kvqsa_bmm1",
        "kvqsa_vec1_first",
        "kvqsa_vec1_update",
        "kvqsa_bmm2",
        "kvqsa_vec2_first",
        "kvqsa_vec2_last",
    }.issubset(task_names)
    mir_ops = {getattr(node, "op", None) for node in nodes}
    assert {
        "ts.data_copy",
        "ts.data_copy_pad",
        "ts.load_data",
        "ts.load_data_with_transpose",
        "ts.mmad",
        "ts.fixpipe",
        "ts.vf",
    }.issubset(mir_ops)
    vf_ops = [node for node in nodes if getattr(node, "op", None) == "ts.vf"]
    vf_ids = {node.attrs["_vf_config"]["vf_id"] for node in vf_ops}
    assert {
        "AntiquantVFImplFp8D448",
        "GetKVPhyAddrVFImpl",
        "ProcessVec1NoUpdate",
        "ProcessVec1Update",
        "FlashUpdateLastBasicVF",
    }.issubset(vf_ids)
    placeholders = {
        inst.config["source_op"]
        for vf in vf_ops
        for inst in _flatten_vf(vf.attrs["_vf_root"].body)
        if inst.inst.value == "VPLACEHOLDER"
    }
    executable = {
        inst.inst.value
        for vf in vf_ops
        for inst in _flatten_vf(vf.attrs["_vf_root"].body)
    }
    assert placeholders == set()
    assert {
        "VLDS",
        "VSTS",
        "VSUB",
        "VEXP",
        "VCVT_F16_TO_F32",
        "VCVT_F32_TO_F16",
    }.issubset(executable)


def test_kvqsa_runs_minimal_swa_with_ascend_api_suite(vf_cost_stub):
    result = EngKvQuantSparseAttnSharedkv(_input()).run()
    assert result.latency > 0
    counts = result.tuning_result["event_summary"]["op_counts"]
    assert counts["mmad"] == 3
    assert counts["vf_begin"] == 6
    fallbacks = result._diagnostics["costmodel"]["fallbacks"]
    assert {item["tileop"] for item in fallbacks} <= {"view"}


@pytest.mark.parametrize(
    ("overrides", "expected_mmad"),
    [
        ({"has_cmp": True, "cmp_ratio": 4, "cmp_selected_tokens": 128}, 6),
        (
            {
                "has_cmp": True,
                "has_sparse": True,
                "cmp_ratio": 4,
                "sparse_count": 128,
                "cmp_selected_tokens": 128,
                "n1": 128,
            },
            12,
        ),
    ],
)
def test_kvqsa_runs_cmp_and_sparse_paths_with_ascend_api_suite(
    vf_cost_stub, overrides, expected_mmad
):
    result = EngKvQuantSparseAttnSharedkv(_input(**overrides)).run()
    assert result.latency > 0
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] == expected_mmad
    fallbacks = result._diagnostics["costmodel"]["fallbacks"]
    assert {item["tileop"] for item in fallbacks} <= {"view"}


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "s1": 2,
            "has_cmp": True,
            "cmp_ratio": 4,
            "cmp_selected_tokens": 128,
        },
        {
            "has_cmp": True,
            "has_sparse": True,
            "cmp_ratio": 4,
            "sparse_count": 512,
            "cmp_selected_tokens": 512,
        },
    ],
)
def test_kvqsa_wavefront_schedules_reused_core_and_multi_tile(
    vf_cost_stub, overrides
):
    target = BuiltinHardwareTarget(
        ArchName.N950PR_9599,
        aic_core_num=1,
        aiv_core_num=2,
    )
    result = EngKvQuantSparseAttnSharedkv(
        _input(target=target, **overrides)
    ).run()

    assert result.latency > 0
    assert result.tuning_result["schedule"]["policy"] == "WavefrontPolicy"
    assert {item["tileop"] for item in result._diagnostics["costmodel"]["fallbacks"]} <= {"view"}


def test_kvqsa_registry_points_to_engineering_model():
    assert (
        op_registry.get_handler(OpType.KvQuantSparseAttnSharedkv, BackendType.ENG)
        is EngKvQuantSparseAttnSharedkv
    )
