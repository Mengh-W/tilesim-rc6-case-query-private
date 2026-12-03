import pytest


torch = pytest.importorskip("torch")

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.entity import DType
from core.frontend.adaptor.pytorch.pipeline import (
    TheoFrontendConfig,
    count_mir_flops,
    pt_to_mir,
)


class _LstmInputModel(torch.nn.Module):
    def __init__(self, *, batch_first, has_bias):
        super().__init__()
        self.batch_first = batch_first
        self.has_bias = has_bias

    def forward(self, x, weight_ih, weight_hh, bias_ih, bias_hh, h_0, c_0):
        params = [weight_ih, weight_hh]
        if self.has_bias:
            params.extend([bias_ih, bias_hh])
        output, h_n, c_n = torch.ops.aten.lstm.input(
            x,
            [h_0, c_0],
            params,
            self.has_bias,
            1,
            0.0,
            False,
            False,
            self.batch_first,
        )
        # Match the public LSTM contract despite the extra singleton dimension
        # reported by the Torch 2.6 FakeTensor implementation.
        return output, h_n.reshape(h_0.shape), c_n.reshape(c_0.shape)


@pytest.mark.parametrize(
    ("dtype", "batch_first", "has_bias", "expected_dtype"),
    [
        (torch.float16, False, True, DType.FP16),
        (torch.float32, True, False, DType.FP32),
    ],
)
def test_lstm_expansion_preserves_dtype_outputs_and_cube_flops(
    dtype, batch_first, has_bias, expected_dtype
):
    seq_len, batch, input_size, hidden = 3, 2, 8, 4
    x_shape = (
        (batch, seq_len, input_size)
        if batch_first
        else (seq_len, batch, input_size)
    )
    bias_ih = torch.randn(4 * hidden, dtype=dtype) if has_bias else None
    bias_hh = torch.randn(4 * hidden, dtype=dtype) if has_bias else None
    inputs = [
        torch.randn(x_shape, dtype=dtype),
        torch.randn(4 * hidden, input_size, dtype=dtype),
        torch.randn(4 * hidden, hidden, dtype=dtype),
        bias_ih,
        bias_hh,
        torch.randn(1, batch, hidden, dtype=dtype),
        torch.randn(1, batch, hidden, dtype=dtype),
    ]

    result = pt_to_mir(
        _LstmInputModel(batch_first=batch_first, has_bias=has_bias),
        inputs,
        op_name="lstm_expansion_test",
        theo_frontend_config=TheoFrontendConfig(
            strict=True,
            frontend="export",
            fallback_to_legacy_fx=False,
            loop_handling="off",
        ),
    )

    assert result.frontend_report["frontend"] == "export"
    body = result.module.funcs[0].body
    gemms = [op for op in body if op.op == "ts.gemm"]
    assert len(gemms) == 2
    assert all(op.outputs[0].attrs["dtype"] == expected_dtype for op in gemms)
    assert all(op.outputs[0].attrs["shape"] == [seq_len * batch, 4 * hidden] for op in gemms)

    stores = [op for op in body if op.op == "ts.store"]
    assert len(stores) == 3
    expected_output_shape = (
        [batch, seq_len, hidden]
        if batch_first
        else [seq_len, batch, hidden]
    )
    assert [op.inputs[0].attrs["shape"] for op in stores] == [
        expected_output_shape,
        [1, batch, hidden],
        [1, batch, hidden],
    ]

    arc = resolve_backend(
        BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1))
    ).hardware.config
    report = count_mir_flops(result, arc)
    expected_cube_flops = (
        2 * seq_len * batch * input_size * (4 * hidden)
        + 2 * seq_len * batch * hidden * (4 * hidden)
    )
    assert report.cube_flops == expected_cube_flops
