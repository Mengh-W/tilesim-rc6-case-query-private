import pytest

from api.operator_api import op_latency_predict as api
from core.arch import ArchName, BuiltinHardwareTarget, CustomHardwareTarget
from core.pipeline.basic_operator import OperatorResult
from tests.st.profiling_convert_util import profiling_hardware_target


def test_op_latency_predict_success(monkeypatch):
    class FakeModel:
        @staticmethod
        def op_input_convert(op_input):
            return {"converted": True, **op_input}

        def __init__(self, op_input):
            self.op_input = op_input

        op_name = "FakeOp"

        def run(self):
            return OperatorResult(
                latency=10.0,
                kernel_body_latency=8.0,
                kernel_launch_overhead=2.0,
                aic_cube_time=4.0,
                aic_mte1_time=1.0,
                aic_mte2_time=2.0,
                aic_fixpipe_time=0.5,
                aiv_vec_time=3.0,
                aiv_mte2_time=1.2,
                aiv_mte3_time=0.8,
                data_transfer={"GM_2_UB": 100.0},
                small_pkt_transfer={"GM_2_UB": 20.0},
                aic_cycles=111,
                aiv_cycles=222,
                l2_access_rate=0.7,
                tuning_result={"best": {"m": 128}},
            )

    monkeypatch.setattr(api, "init", lambda: None)
    monkeypatch.setattr(api.OpType, "from_str", staticmethod(lambda _x: "OP"))
    monkeypatch.setattr(api.BackendType, "from_str", staticmethod(lambda _x: "BACKEND"))
    monkeypatch.setattr(api.op_registry, "get_handler", lambda _op, _backend: FakeModel)

    op_input = {
        "op_name": "Add",
        "backend_type": "theo",
        "target": {
            "type": "builtin",
            "arch": "910B1",
            "aic_core_num": 1,
            "aiv_core_num": 2,
        },
        "input_precision": ["BF16"],
        "output_precision": ["BF16"],
        "input_shapes": [[1, 128]],
        "output_shapes": [[1, 128]],
    }
    out = api.op_latency_predict(op_input)

    assert out["op_name"] == "FakeOp"
    assert out["latency"] == 10.0
    assert out["kernel_body_latency"] == 8.0
    assert out["kernel_launch_overhead"] == 2.0
    assert out["component_latency"]["CUBE"] == 4.0
    assert out["cube_utilization_rate"] == 0.4
    assert out["vec_utilization_rate"] == 0.3
    assert out["compute_workload"] == {"CUBE": 111, "VEC": 222}
    assert out["optimization_hints"][0]["根因"] == "小包搬运"


def test_op_latency_predict_exception_returns_error(monkeypatch):
    monkeypatch.setattr(api, "init", lambda: None)
    monkeypatch.setattr(api.OpType, "from_str", staticmethod(lambda _x: "OP"))
    monkeypatch.setattr(api.BackendType, "from_str", staticmethod(lambda _x: "BACKEND"))

    def _raise(_op, _backend):
        raise RuntimeError("boom")

    monkeypatch.setattr(api.op_registry, "get_handler", _raise)

    out = api.op_latency_predict(
        {
            "op_name": "Add",
            "backend_type": "theo",
            "target": {"type": "builtin", "arch": "910B1"},
            "input_precision": ["BF16"],
            "output_precision": ["BF16"],
            "input_shapes": [[1, 1]],
            "output_shapes": [[1, 1]],
        }
    )

    assert "error" in out
    assert "error_stack" in out
    assert "boom" in out["error"]


def test_target_from_serialized_input():
    builtin = api._target_from_serialized_input(
        {
            "type": "builtin",
            "arch": "910B1",
            "aic_core_num": 8,
            "aiv_core_num": 16,
        }
    )
    assert builtin == BuiltinHardwareTarget(ArchName.N910B1, 8, 16)

    custom = api._target_from_serialized_input(
        {
            "type": "custom",
            "config_path": "custom.yaml",
            "aiv_core_num": 4,
        }
    )
    assert isinstance(custom, CustomHardwareTarget)
    assert custom.config_path.name == "custom.yaml"
    assert custom.aiv_core_num == 4


def test_target_from_serialized_input_rejects_ambiguous_or_unknown_fields():
    invalid_targets = [
        {"type": "builtin", "arch": "910B1", "config_path": "x.yaml"},
        {"type": "custom", "config_path": "x.yaml", "arch": "910B1"},
        {"type": "builtin", "arch": "910B1", "core_num": 8},
        {"type": "other", "arch": "910B1"},
    ]

    for target in invalid_targets:
        try:
            api._target_from_serialized_input(target)
        except ValueError:
            pass
        else:
            raise AssertionError(f"target should be rejected: {target}")


def test_profiling_hardware_target_maps_block_dim_to_explicit_core_counts():
    aic = profiling_hardware_target("910B1", "MatMul", 8)
    aiv = profiling_hardware_target("910B1", "Add", 8)
    mix = profiling_hardware_target("910B1", "FlashAttention", 8)
    unspecified = profiling_hardware_target("910B1", "Add", 0)

    assert (aic.aic_core_num, aic.aiv_core_num) == (8, None)
    assert (aiv.aic_core_num, aiv.aiv_core_num) == (None, 8)
    assert (mix.aic_core_num, mix.aiv_core_num) == (8, 16)
    assert (unspecified.aic_core_num, unspecified.aiv_core_num) == (None, None)


def test_save_optimization_hints_csv(tmp_path):
    out = tmp_path / "hints.csv"
    api.save_optimization_hints_csv(
        [{"算子性能影响表征": "访存", "根因": "小包搬运", "瓶颈定位结果": "占比 10%"}],
        str(out),
    )

    content = out.read_text(encoding="utf-8")
    assert "算子性能影响表征" in content
    assert "小包搬运" in content


@pytest.mark.parametrize('legacy_value', [True, False, None])
def test_removed_l2_switch_is_rejected_before_operator_initialization(monkeypatch, legacy_value):
    from importlib import import_module
    service = import_module('api.operator_api.op_latency_predict')
    def unexpected_init():
        raise AssertionError('removed configuration should be rejected before init')
    monkeypatch.setattr(service, 'init', unexpected_init)
    request = {'use_l2_sdcm': legacy_value,
               'extra_param': {'l2_cache': {'model': 'sdcm', 'shared_mode': 'replay', 'shared_max_seconds': 3}}}
    result = service.op_latency_predict(request)
    assert 'use_l2_sdcm has been removed' in result['error']
    assert 'extra_param.l2_cache' in result['error']
    assert request['extra_param']['l2_cache']['shared_max_seconds'] == 3
