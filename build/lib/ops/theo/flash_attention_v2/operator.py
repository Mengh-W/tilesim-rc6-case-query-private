"""Registered, PyTorch-frontended CANN FlashAttentionScore theoretical model."""

from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.pytorch_operator import PytorchTheoreticalOperator

_TORCH_DTYPES = {
    DType.FP16: "float16",
    DType.BF16: "bfloat16",
    DType.FP32: "float32",
}


@op_registry.register(OpType.FlashAttentionV2, BackendType.THEO)
class TheoFlashAttentionV2(PytorchTheoreticalOperator):
    """CANN FlashAttentionScore Q/K/V model; no surrounding projection cost."""

    def _input_check(self):
        shapes = self.op_input.input_shapes
        outputs = self.op_input.output_shapes
        dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        if len(shapes) != 3:
            raise ValueError("[TheoOp.FlashAttentionV2]: input_shapes must contain Q, K and V")
        if len(outputs) != 1:
            raise ValueError("[TheoOp.FlashAttentionV2]: output_shapes must contain attentionOut")
        if (self.op_input.layout_format or "BNSD").upper() != "BNSD":
            raise ValueError(
                "[TheoOp.FlashAttentionV2]: layout_format must be 'BNSD' "
                "for this CANN FlashAttentionScore model"
            )
        if any(len(shape) != 4 for shape in shapes):
            raise ValueError("[TheoOp.FlashAttentionV2]: Q/K/V BNSD shapes must be [B, N, S, D]")
        q, k, v = shapes
        batch, heads, query_length, qk_dim = q
        kb, kh, key_length, key_dim = k
        vb, vh, value_length, value_dim = v
        if any(value <= 0 for value in (*q, *k, *v)):
            raise ValueError("[TheoOp.FlashAttentionV2]: all Q/K/V dimensions must be positive")
        if (batch, heads) != (kb, kh) or (kb, kh) != (vb, vh):
            raise ValueError("[TheoOp.FlashAttentionV2]: Q/K/V batch and head dimensions must match")
        if key_length != value_length:
            raise ValueError("[TheoOp.FlashAttentionV2]: K and V sequence lengths must match")
        if qk_dim != key_dim or value_dim > key_dim:
            raise ValueError("[TheoOp.FlashAttentionV2]: CANN requires qD == kD >= vD")
        expected_output = [batch, heads, query_length, value_dim]
        if outputs[0] != expected_output:
            raise ValueError(
                "[TheoOp.FlashAttentionV2]: attentionOut BNSD shape must be "
                f"{expected_output} ([B, N, Sq, Dv])"
            )
        if len(dtypes) != 3 or len(output_dtypes) != 1 or any(dtype != dtypes[0] for dtype in dtypes):
            raise ValueError("[TheoOp.FlashAttentionV2]: Q/K/V and attentionOut must share one dtype")
        if dtypes[0] not in _TORCH_DTYPES or output_dtypes[0] != dtypes[0]:
            raise ValueError("[TheoOp.FlashAttentionV2]: supported dtypes are FLOAT16, BF16 and FLOAT32")

    def _dynamic_shape_assign(self) -> dict:
        return {}

    def pytorch_model(self):
        from .ref_impl import Model

        return Model()

    def pytorch_sample_inputs(self) -> list:
        import torch
        from .ref_impl import make_meta_inputs

        dtype = getattr(torch, _TORCH_DTYPES[self.op_input.input_dtypes[0]])
        return make_meta_inputs(
            *self.op_input.input_shapes,
            dtype=dtype,
        )
