from types import SimpleNamespace

from api.operator_api import op_latency_predict as api
from core.common.entity import CoreType
from core.pipeline.basic_operator import OperatorResult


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
                aic_total_mkn=333,
                aiv_cycles=222,
                l2_access_rate=0.7,
                tuning_result={"best": {"m": 128}},
            )

    monkeypatch.setattr(api, "init", lambda: None)
    monkeypatch.setattr(api, "_reset_core_num", lambda x: x)
    monkeypatch.setattr(api.OpType, "from_str", staticmethod(lambda _x: "OP"))
    monkeypatch.setattr(api.BackendType, "from_str", staticmethod(lambda _x: "BACKEND"))
    monkeypatch.setattr(api.op_registry, "get_handler", lambda _op, _backend: FakeModel)

    op_input = {
        "op_name": "Add",
        "backend_type": "theo",
        "accelerator": "dummy.yaml",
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
    assert out["compute_workload"] == {"CUBE": 111, "CUBE_FlOPs": 666, "VEC": 222}
    assert out["optimization_hints"][0]["根因"] == "小包搬运"


def test_theoretical_matmul_reports_cube_flops():
    result = api.op_latency_predict(
        {
            "op_name": "MatMul",
            "backend_type": "theo",
            "accelerator": "core/config/arc_config/910B1/910B1.yaml",
            "core_num": 20,
            "input_shapes": [[16, 32], [32, 64]],
            "output_shapes": [[16, 64]],
            "input_precision": ["BF16", "BF16"],
            "output_precision": ["BF16"],
        }
    )

    assert "error" not in result
    assert result["compute_workload"]["CUBE_FlOPs"] == 16 * 32 * 64 * 2


def test_op_latency_predict_exception_returns_error(monkeypatch):
    monkeypatch.setattr(api, "init", lambda: None)
    monkeypatch.setattr(api, "_reset_core_num", lambda x: x)
    monkeypatch.setattr(api.OpType, "from_str", staticmethod(lambda _x: "OP"))
    monkeypatch.setattr(api.BackendType, "from_str", staticmethod(lambda _x: "BACKEND"))

    def _raise(_op, _backend):
        raise RuntimeError("boom")

    monkeypatch.setattr(api.op_registry, "get_handler", _raise)

    out = api.op_latency_predict(
        {
            "op_name": "Add",
            "backend_type": "theo",
            "accelerator": "dummy.yaml",
            "input_precision": ["BF16"],
            "output_precision": ["BF16"],
            "input_shapes": [[1, 1]],
            "output_shapes": [[1, 1]],
        }
    )

    assert "error" in out
    assert "error_stack" in out
    assert "boom" in out["error"]


def test_reset_core_num_for_core_types(monkeypatch):
    monkeypatch.setattr(
        api,
        "_get_arc_config",
        lambda _x: {"core_config": {"cube_core_num": 12, "vec_core_num": 24}},
    )

    cases = [
        (CoreType.AIC, {"core_num": 8}, (8, 24)),
        (CoreType.AIV, {"core_num": 8}, (12, 8)),
        (CoreType.MIX, {"core_num": 8}, (8, 16)),
        (CoreType.AIC, {"core_num": None}, (12, 24)),
    ]

    for core_type, extra, expected in cases:
        monkeypatch.setattr(
            api.OpType,
            "from_str",
            staticmethod(lambda _x, core_type=core_type: SimpleNamespace(core_type=core_type)),
        )

        op_input = {"op_name": "X", "accelerator": "x.yaml", **extra}
        got = api._reset_core_num(op_input)
        assert (got["aic_core_num"], got["aiv_core_num"]) == expected


def test_save_optimization_hints_csv(tmp_path):
    out = tmp_path / "hints.csv"
    api.save_optimization_hints_csv(
        [{"算子性能影响表征": "访存", "根因": "小包搬运", "瓶颈定位结果": "占比 10%"}],
        str(out),
    )

    content = out.read_text(encoding="utf-8")
    assert "算子性能影响表征" in content
    assert "小包搬运" in content
