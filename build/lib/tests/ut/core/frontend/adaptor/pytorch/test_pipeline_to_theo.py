from types import SimpleNamespace

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType
from core.common.backend_config import BackendConfig
from core.frontend.adaptor.pytorch.pipeline import (
    TheoFrontendConfig,
    evaluate_mir_roofline,
    pt_to_mir,
    pt_to_roofline,
)
from core.frontend.adaptor.pytorch.tracer import NodeInfo


def test_pt_to_roofline_routes_ts_mir_to_new_theoretical_pipeline(monkeypatch):
    calls = {}
    module = object()
    backend_config = BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=1, aiv_core_num=2)
    )
    # pt_to_roofline 出口与 op_latency_predict 对齐：record 之后执行
    # finalize_kernel_launch_overhead（快照 kernel_body 并叠加 launch 开销），
    # 因此 mock 结果需携带 latency / kernel_launch_overhead 字段。
    result = SimpleNamespace(latency=10.0, kernel_launch_overhead=2.6)

    def fake_trace_model(model_fn, sample_inputs):
        calls["trace"] = (model_fn, sample_inputs)
        # tracer.trace_model 现返回 (node_list, final_output_names) 二元组
        return ["node"], None

    def fake_build_mir(node_list, op_name, final_output_names=None, strict=True):
        calls["build"] = (node_list, op_name, final_output_names, strict)
        return SimpleNamespace(module=module, variable_ctx={"s0": 8})

    def fake_mir_module_to_theo_sim(module, backend):
        calls["theo"] = (module, backend)
        return result

    monkeypatch.setattr("core.frontend.adaptor.pytorch.tracer.trace_model", fake_trace_model)
    monkeypatch.setattr("core.frontend.adaptor.pytorch.ir_builder.build_mir", fake_build_mir)
    monkeypatch.setattr(
        "core.pipeline.tilesim_theo.dsl_to_theo_sim.mir_module_to_theo_sim",
        fake_mir_module_to_theo_sim,
    )

    def model(x):
        return x

    assert pt_to_roofline(
        model,
        ["input"],
        op_name="pt_case",
        backend_config=backend_config,
        theo_frontend_config=TheoFrontendConfig(frontend="legacy_fx", loop_handling="off"),
    ) is result
    assert calls["trace"] == (model, ["input"])
    assert calls["build"] == (["node"], "pt_case", None, True)
    assert calls["theo"][0] is module
    # finalize 已接入：body 快照 + launch 开销叠加
    assert result.kernel_body_latency == 10.0
    assert result.latency == 12.6


def test_built_mir_can_be_reused_without_retracing(monkeypatch):
    calls = {"trace": 0, "build": 0, "theo": 0}
    module = object()
    result = SimpleNamespace(latency=1.0, kernel_launch_overhead=0.0)
    backend_config = BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=1, aiv_core_num=2)
    )

    def fake_trace_model(model_fn, sample_inputs):
        calls["trace"] += 1
        return ["node"], None

    def fake_build_mir(node_list, op_name, final_output_names=None, strict=True):
        calls["build"] += 1
        return SimpleNamespace(module=module)

    def fake_mir_module_to_theo_sim(built_module, backend):
        calls["theo"] += 1
        assert built_module is module
        return result

    monkeypatch.setattr("core.frontend.adaptor.pytorch.tracer.trace_model", fake_trace_model)
    monkeypatch.setattr("core.frontend.adaptor.pytorch.ir_builder.build_mir", fake_build_mir)
    monkeypatch.setattr(
        "core.pipeline.tilesim_theo.dsl_to_theo_sim.mir_module_to_theo_sim",
        fake_mir_module_to_theo_sim,
    )

    mir_result = pt_to_mir(
        lambda x: x,
        ["input"],
        theo_frontend_config=TheoFrontendConfig(frontend="legacy_fx", loop_handling="off"),
    )
    assert evaluate_mir_roofline(mir_result, backend_config=backend_config) is result
    assert calls == {"trace": 1, "build": 1, "theo": 1}
    assert result.frontend_report["frontend"] == "legacy_fx"


def test_pt_to_roofline_exports_whitebox_review(monkeypatch, tmp_path):
    module = object()
    result = SimpleNamespace(
        latency=1.0,
        kernel_launch_overhead=0.0,
        tuning_result={
            "whitebox_costmodel": [
                {
                    "op_code": "muls",
                    "cycles": 233.187008,
                    "latency_us": 0.129548338,
                    "memory_access": [
                        {"reason": "copy_in", "path": "GM_2_UB", "bytes": 49152, "time_us": 0.032020847},
                    ],
                },
                {"op_code": "exp", "cycles": 993.428114, "latency_us": 0.551904508},
                {"op_code": "adds", "cycles": 233.187008, "latency_us": 0.129548338},
                {"op_code": "div", "cycles": 233.187008, "latency_us": 0.129548338},
            ],
        },
    )
    backend_config = BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=1, aiv_core_num=2)
    )
    nodes = [
        NodeInfo(
            name="x",
            op="input",
            input_shapes=[],
            output_shapes=[(4, 3072)],
            input_dtypes=[],
            output_dtypes=[DType.FP32],
            outputs=["x"],
        ),
        NodeInfo(
            name="silu",
            op="silu",
            input_shapes=[(4, 3072)],
            output_shapes=[(4, 3072)],
            input_dtypes=[DType.FP32],
            output_dtypes=[DType.FP32],
            inputs=["x"],
            outputs=["y"],
            target="aten.silu.default",
        ),
    ]

    def fake_trace_model(model_fn, sample_inputs):
        return nodes, None

    def fake_build_mir(node_list, op_name, final_output_names=None, strict=True):
        return SimpleNamespace(module=module, variable_ctx={"s0": 4, "s1": 3072})

    def fake_mir_module_to_theo_sim(built_module, backend):
        assert built_module is module
        return result

    monkeypatch.setattr("core.frontend.adaptor.pytorch.tracer.trace_model", fake_trace_model)
    monkeypatch.setattr("core.frontend.adaptor.pytorch.ir_builder.build_mir", fake_build_mir)
    monkeypatch.setattr(
        "core.pipeline.tilesim_theo.dsl_to_theo_sim.mir_module_to_theo_sim",
        fake_mir_module_to_theo_sim,
    )

    pt_to_roofline(
        lambda x: x,
        ["input"],
        op_name="silu_case",
        backend_config=backend_config,
        theo_frontend_config=TheoFrontendConfig(
            frontend="legacy_fx",
            loop_handling="off",
            export_whitebox_review=True,
            whitebox_review_dir=str(tmp_path),
        ),
    )

    path = tmp_path / "whitebox_review.csv"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "row_type" in text
    assert "silu_expand" in text
    assert "sum(child cycles)" in text
    assert "1692.989138" in text
    assert "actual tile_op_dispatch cycles; TileOpCode=exp" in text
    assert "memory_path" in text
    assert "GM_2_UB" in text
    assert "memory层：检查访存路径、搬运量和访存时间是否合理" in text
    assert result.whitebox_review_path == str(path)
