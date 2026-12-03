"""Level-4 golden: fused inference attention (theoretical-path migration).

Structural (torch-free) checks validate the npu_fused_infer_attention_score
expansion -> TS-MIR wiring.  The golden numerical check runs the full PyTorch
pipeline (trace -> TS-MIR -> roofline) when torch + torch_npu are available, and
is skipped otherwise.

The fused attention op is an NPU custom op (torch.ops.npu.npu_fused_infer_
attention_score); it can only be traced end-to-end in an environment that has
the torch_npu extension installed, so the golden test is gated on it and
degrades to a skip in plain torch / torch-free environments.
"""

import pytest

from core.common.entity import DType
from core.arch import ArchName, BuiltinHardwareTarget
from core.frontend.adaptor.pytorch.tracer import NodeInfo
from core.frontend.adaptor.pytorch.ir_builder import build_mir


def _fia_nodes():
    return [
        NodeInfo(name="q", op="input", input_shapes=[], output_shapes=[(2, 4, 64)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["q"]),
        NodeInfo(name="k", op="input", input_shapes=[], output_shapes=[(2, 4, 64)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["k"]),
        NodeInfo(name="v", op="input", input_shapes=[], output_shapes=[(2, 4, 64)],
                 input_dtypes=[], output_dtypes=[DType.FP16], inputs=[], outputs=["v"]),
        NodeInfo(name="a", op="npu_fused_infer_attention_score",
                 input_shapes=[(2, 4, 64), (2, 4, 64), (2, 4, 64)],
                 output_shapes=[(2, 4, 64)],
                 input_dtypes=[DType.FP16, DType.FP16, DType.FP16],
                 output_dtypes=[DType.FP16], inputs=["q", "k", "v"], outputs=["o"],
                 kwargs={"num_heads": 2, "input_layout": "BSH", "scale": 1.0}),
    ]


def test_fia_structural_mir():
    res = build_mir(_fia_nodes(), op_name="fia")
    assert len(res.module.funcs[0].body) > 0


def test_fia_golden_pipeline():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    from core.frontend.adaptor.pytorch.pipeline import TheoFrontendConfig, pt_to_roofline

    def model(q, k, v):
        return torch.ops.npu.npu_fused_infer_attention_score(
            q, k, v, num_heads=2, input_layout="BSH", scale=1.0,
        )

    sample_inputs = [
        torch.empty(2, 4, 64, device="meta"),
        torch.empty(2, 4, 64, device="meta"),
        torch.empty(2, 4, 64, device="meta"),
    ]
    result = pt_to_roofline(
        model_fn=model,
        sample_inputs=sample_inputs,
        target=BuiltinHardwareTarget(ArchName.N910B3),
        theo_frontend_config=TheoFrontendConfig(frontend="export", strict=True),
    )

    assert result.latency > 0, "fused attention roofline latency must be positive"
    report = getattr(result, "frontend_report", None)
    assert report is not None, "frontend_report must be attached to the result"
