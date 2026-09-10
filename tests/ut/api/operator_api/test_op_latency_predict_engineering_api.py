from types import SimpleNamespace

import pytest

from api.operator_api.models.operator_api_models import OperatorPredictRequest
from api.operator_api import op_latency_predict_engineering as api
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.common.entity import CoreType, DType, OpType, ResultKey


class _FakeOpModel:
    pass


def test_parse_precision_list_and_fallback():
    parsed = api._parse_precision_list(["BF16", ("x", "FP16"), DType.INT8], "FP32")
    # Current implementation only normalizes str / tuple[list]-of-str entries.
    assert parsed == [DType.BF16, DType.FP16]

    fallback = api._parse_precision_list(["NOT_A_DTYPE"], "BF16")
    assert fallback == [DType.BF16]


def test_convert_tuning_tiling_param_empty_raises():
    with pytest.raises(ValueError, match="tiling_param is empty"):
        api._convert_tuning_tiling_param([])

    with pytest.raises(ValueError, match="tiling_param is empty"):
        api._convert_tuning_tiling_param([None])


def test_fix_core_num_for_mix_updates_aiv_tiles_with_dup_core():
    t_aiv = TilingParam(0, 0, 0, 8, 8, 0, 0, 1, 1)
    t_aic = TilingParam(16, 16, 16, 16, 16, 16, 16, 1, 1)
    api._fix_core_num([t_aiv, t_aic], core_num=4, core_type=CoreType.MIX)

    assert t_aiv.core_num == 8
    assert t_aiv.parallel_core_num == 8
    assert t_aic.core_num == 4
    assert t_aic.parallel_core_num == 4


def test_run_tuning_config_selects_lowest_latency(monkeypatch):
    op_input = SimpleNamespace(tiling_config=[[["catlass", 64, 64, 16, 16, 4, 1, 0]], [["catlass", 32, 32, 16, 16, 4, 1, 0]]],
                               input_shapes=[[1, 1]])

    calls = {"count": 0}

    def _fake_run_op(_op_model, _tiling, _input_shapes, _arc_config):
        calls["count"] += 1
        if calls["count"] == 1:
            return {ResultKey.CORE_TIME: 20.0}
        return {ResultKey.CORE_TIME: 10.0}

    monkeypatch.setattr(api, "_run_op", _fake_run_op)

    best_tiling, predict_result = api._run_tuning_config(op_input, OpType.Add, 4, _FakeOpModel(), arc_config={})

    assert predict_result[ResultKey.CORE_TIME] == 10.0
    assert isinstance(best_tiling, list)
    assert len(best_tiling) == 1


def test_format_tiling_output_contains_expected_fields():
    tilings = [
        TilingParam(16, 32, 64, 16, 32, 64, 64, 1, 1, swizzle_offset=2, swizzle_direction=1),
        TilingParam(0, 32, 0, 8, 32, 0, 0, 1, 1, swizzle_offset=1, swizzle_direction=0),
    ]

    out = api.format_tiling_output("Add", tilings)

    assert out["name_0"]["item_name"].endswith("AIC tiling参数")
    assert out["name_1"]["item_name"].endswith("AIV tiling参数")
    assert out["name_0"]["param"] == {"swizzle_dir": 1, "swizzle_offset": 2}


def test_to_output_aiv_mem_access_910b_branch_uses_sum():
    op_input = OperatorPredictRequest(
        op_name="Add",
        input_shapes=[[1, 1]],
        output_shapes=[[1, 1]],
        input_precision=["BF16"],
        output_precision=["BF16"],
        accelerator="core/config/arc_config/910B1/910B1.yaml",
    )

    predict = {
        ResultKey.CORE_TIME: 10.0,
        ResultKey.CUBE_TIME: 4.0,
        ResultKey.MTE1_TIME: 2.0,
        ResultKey.MTE2_TIME_AIC: 3.0,
        ResultKey.FIXPIPE_TIME: 1.0,
        ResultKey.VEC_TIME: 5.0,
        ResultKey.MTE2_TIME_AIV: 7.0,
        ResultKey.MTE3_TIME: 11.0,
        ResultKey.L2_MISS_RATE: 0.2,
        ResultKey.AIC_TOTAL_MKN: 100.0,
        ResultKey.AIV_TOTAL_CYCLES: 50.0,
        ResultKey.L1_CACHE: 1,
        ResultKey.L0A_CACHE: 2,
        ResultKey.L0B_CACHE: 3,
        ResultKey.L0C_CACHE: 4,
        ResultKey.L2_CACHE: 5,
        ResultKey.UB_CACHE: 6,
    }

    out = api.to_output(op_input, predict, [TilingParam(16, 16, 16, 16, 16, 16, 16, 1, 1)])

    assert out["l2_hit_rate"] == 0.8
    assert out["component_latency"]["AIC_MEM_ACCESS"] == 3.0
    assert out["component_latency"]["AIV_MEM_ACCESS"] == 18.0  # 910B path uses sum
    assert out["compute_workload"]["CUBE_FlOPs"] == 200.0


def test_to_output_non_910b_branch_uses_max_for_aiv_mem_access():
    op_input = OperatorPredictRequest(
        op_name="Add",
        input_shapes=[[1, 1]],
        output_shapes=[[1, 1]],
        input_precision=["BF16"],
        output_precision=["BF16"],
        accelerator="core/config/arc_config/H20/H20.yaml",
    )

    predict = {
        ResultKey.CORE_TIME: 10.0,
        ResultKey.CUBE_TIME: 0.0,
        ResultKey.MTE1_TIME: 0.0,
        ResultKey.MTE2_TIME_AIC: 0.0,
        ResultKey.FIXPIPE_TIME: 0.0,
        ResultKey.VEC_TIME: 1.0,
        ResultKey.MTE2_TIME_AIV: 7.0,
        ResultKey.MTE3_TIME: 11.0,
        ResultKey.L2_MISS_RATE: 0.0,
        ResultKey.AIC_TOTAL_MKN: 0.0,
        ResultKey.AIV_TOTAL_CYCLES: 1.0,
        ResultKey.L1_CACHE: 0,
        ResultKey.L0A_CACHE: 0,
        ResultKey.L0B_CACHE: 0,
        ResultKey.L0C_CACHE: 0,
        ResultKey.L2_CACHE: 0,
        ResultKey.UB_CACHE: 0,
    }

    out = api.to_output(op_input, predict, [TilingParam(16, 16, 16, 16, 16, 16, 16, 1, 1)])
    assert out["component_latency"]["AIV_MEM_ACCESS"] == 11.0


def test_op_latency_predict_success_and_error(monkeypatch):
    op_input = OperatorPredictRequest(
        op_name="Add",
        input_shapes=[[1, 1]],
        output_shapes=[[1, 1]],
        input_precision=["BF16"],
        output_precision=["BF16"],
        accelerator="dummy.yaml",
        core_num=8,
        extra_param={},
    )

    fake_op_model = object()
    monkeypatch.setitem(api.function_mapping, OpType.Add, lambda *_args, **_kwargs: "op")
    monkeypatch.setattr(api, "_resolve_accelerator_path", lambda _p: "dummy.yaml")
    monkeypatch.setattr(api.os.path, "exists", lambda _p: True)
    monkeypatch.setattr(api, "load_arc_config", lambda _p: {"cfg": 1})
    monkeypatch.setattr(api, "_build_op", lambda *_args, **_kwargs: fake_op_model)
    monkeypatch.setattr(
        api,
        "_run_tuning_config",
        lambda *_args, **_kwargs: ([TilingParam(16, 16, 16, 16, 16, 16, 16, 1, 1)], {ResultKey.CORE_TIME: 10.0}),
    )
    monkeypatch.setattr(api, "to_output", lambda *_args, **_kwargs: {"ok": True})

    out = api.op_latency_predict(op_input)
    assert out == {"ok": True}

    monkeypatch.setitem(api.function_mapping, OpType.Add, None)
    err = api.op_latency_predict(op_input)
    assert "error" in err
    assert "not implemented" in err["error"]
