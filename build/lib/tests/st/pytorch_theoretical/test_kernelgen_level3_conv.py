"""Level-3 golden: convolution (theoretical-path migration).

Structural (torch-free) checks validate the conv expansion -> TS-MIR wiring.
The golden numerical check runs the full PyTorch pipeline (trace -> TS-MIR ->
roofline) when torch is available, and is skipped otherwise.
"""

import pytest

from core.common.entity import DType
from core.arch import ArchName, BuiltinHardwareTarget
from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.ir_builder import build_mir


def _conv_nodes():
    return [
        NodeInfo(name="x", op="input", input_shapes=[], output_shapes=[(1, 8, 28, 28)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["x"]),
        NodeInfo(name="w", op="input", input_shapes=[], output_shapes=[(16, 8, 3, 3)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["w"]),
        NodeInfo(name="c", op="conv2d", input_shapes=[(1, 8, 28, 28), (16, 8, 3, 3)],
                 output_shapes=[(1, 16, 26, 26)], input_dtypes=[DType.FP16, DType.FP16],
                 output_dtypes=[DType.FP16], inputs=["x", "w"], outputs=["o"],
                 kwargs={"stride": (1, 1), "padding": (0, 0), "dilation": (1, 1),
                         "groups": 1, "transposed": False}),
    ]


def test_conv_structural_mir():
    res = build_mir(_conv_nodes(), op_name="conv")
    assert len(res.module.funcs[0].body) > 0


def test_conv_golden_pipeline():
    torch = pytest.importorskip("torch")
    from core.frontend.adaptor.pytorch.pipeline import TheoFrontendConfig, pt_to_roofline

    model = torch.nn.Conv2d(8, 16, kernel_size=3, padding=0, bias=False)
    sample_inputs = [torch.empty(1, 8, 28, 28, device="meta")]
    result = pt_to_roofline(
        model_fn=model,
        sample_inputs=sample_inputs,
        target=BuiltinHardwareTarget(ArchName.N910B3),
        theo_frontend_config=TheoFrontendConfig(frontend="export", strict=True),
    )
    assert result.latency > 0, "conv roofline latency must be positive"
    report = getattr(result, "frontend_report", None)
    assert report is not None, "frontend_report must be attached to the result"
    assert report.get("frontend") in (None, "export", "legacy_fx")
