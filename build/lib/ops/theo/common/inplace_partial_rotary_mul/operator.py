# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math
from typing import Any

from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import inplace_partial_rotary_mul


@op_registry.register(OpType.InplacePartialRotaryMul, BackendType.THEO)
class TheoInplacePartialRotaryMul(TheoreticalOperator):
    """InplacePartialRotaryMul 理论极限模型（移植自 master vector_fused_op/inplace_partial_rotary_mul.py）。

    输入:
      x:   [B, S, N, all_head_dim] FP16/BF16/FP32
      cos: 可广播到 x 的 [B, S, N, rotary_dim]
      sin: 与 cos shape/dtype 相同
    输出:
      x:   原地输出, 与输入同 shape 和 dtype
    """

    operator_dsl = inplace_partial_rotary_mul

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['num_tokens', 'num_heads', 'rotary_dim', 'input_dtype', 'rope_dtype']
            missing = [k for k in required_keys if k not in input_dict]
            if missing:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: missing keys: {missing}"
                )
            num_tokens = int(input_dict['num_tokens'])
            num_heads = int(input_dict['num_heads'])
            rotary_dim = int(input_dict['rotary_dim'])
            if num_tokens <= 0 or num_heads <= 0:
                raise ValueError(f"[TheoOp.{self.op_name}]: num_tokens and num_heads must be positive")
            if rotary_dim <= 0 or rotary_dim % 2 != 0:
                raise ValueError(f"[TheoOp.{self.op_name}]: rotary_dim must be a positive even number")
            self._check_dtype_pair(
                DType.from_str(input_dict['input_dtype']),
                DType.from_str(input_dict['rope_dtype']),
            )
        else:
            input_shapes = self.op_input.input_shapes
            output_shapes = self.op_input.output_shapes
            input_dtypes = self.op_input.input_dtypes
            output_dtypes = self.op_input.output_dtypes
            if len(input_shapes) != 3:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: inputs len must be 3"
                )
            if len(output_shapes) != 1:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: outputs len must be 1"
                )
            if any(len(shape) != 4 for shape in input_shapes):
                raise ValueError(f"[TheoOp.{self.op_name}]: x, cos and sin must be 4D tensors")
            if output_shapes[0] != input_shapes[0]:
                raise ValueError(f"[TheoOp.{self.op_name}]: output shape must match x")
            if input_shapes[1] != input_shapes[2]:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: cos and sin shapes must match"
                )
            rotary_dim = input_shapes[1][-1]
            if rotary_dim <= 0 or rotary_dim % 2 != 0:
                raise ValueError(f"[TheoOp.{self.op_name}]: rotary_dim must be a positive even number")
            if rotary_dim > input_shapes[0][-1]:
                raise ValueError(f"[TheoOp.{self.op_name}]: rotary_dim must not exceed x last dimension")
            for x_dim, rope_dim in zip(input_shapes[0][:-1], input_shapes[1][:-1]):
                if rope_dim not in (1, x_dim):
                    raise ValueError(f"[TheoOp.{self.op_name}]: cos/sin shape is not broadcastable to x")
            if len(input_dtypes) != 3 or len(output_dtypes) != 1:
                raise ValueError(f"[TheoOp.{self.op_name}]: dtype count mismatch")
            if input_dtypes[1] != input_dtypes[2]:
                raise ValueError(f"[TheoOp.{self.op_name}]: cos and sin dtypes must match")
            if output_dtypes[0] != input_dtypes[0]:
                raise ValueError(f"[TheoOp.{self.op_name}]: output dtype must match x")
            self._check_dtype_pair(input_dtypes[0], input_dtypes[1])

    @staticmethod
    def _check_dtype_pair(input_dtype: DType, rope_dtype: DType):
        supported = {DType.FP16, DType.BF16, DType.FP32}
        if input_dtype not in supported or rope_dtype not in supported:
            raise ValueError("[TheoOp.TheoInplacePartialRotaryMul]: only FP16, BF16 and FP32 are supported")
        if rope_dtype != input_dtype and rope_dtype != DType.FP32:
            raise ValueError(
                "[TheoOp.TheoInplacePartialRotaryMul]: cos/sin must match x dtype or use FP32"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            num_tokens = int(input_dict['num_tokens'])
            num_heads = int(input_dict['num_heads'])
            rotary_dim = int(input_dict['rotary_dim'])
            input_dtype = DType.from_str(input_dict['input_dtype'])
            rope_dtype = DType.from_str(input_dict['rope_dtype'])
        else:
            input_shapes = self.op_input.input_shapes
            x_shape = input_shapes[0]
            cos_shape = input_shapes[1]
            rotary_dim = cos_shape[-1]
            input_dtype = self.op_input.input_dtypes[0]
            rope_dtype = self.op_input.input_dtypes[1]

        if input_dict:
            # input_dict 表示 DeepSeek V4 的标准广播形态：
            # x=[num_tokens, 1, num_heads, D], rope=[num_tokens, 1, 1, rotary_dim]
            x_size = num_tokens * num_heads * rotary_dim
            cos_sin_size = num_tokens * rotary_dim
        else:
            # shape 模式保留 cos/sin 实际的广播前元素量。
            x_size = math.prod(x_shape[:-1]) * rotary_dim
            cos_sin_size = math.prod(cos_shape)

        return {
            'x_size': x_size,
            'cos_sin_size': cos_sin_size,
            'x_dtype': input_dtype,
            'rope_dtype': rope_dtype,
        }
