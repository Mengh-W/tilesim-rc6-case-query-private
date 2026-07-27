# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.common.backend_config import BackendConfig, FitParamKey
from core.pipeline.basic_operator import OperatorResult
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

x_size, cos_sin_size, dtype = T.define_symbol(3)


# ============================================================================
# vllm-ascend 源码参考 (repo: vllm-project/vllm-ascend, branch: main)
#
# 算子定义 (op_def):
#   csrc/attention/inplace_partial_rotary_mul/op_host/inplace_partial_rotary_mul_def.cpp
# Tiling 实现:
#   csrc/attention/inplace_partial_rotary_mul/op_host/inplace_partial_rotary_mul_tiling.h
#   csrc/attention/inplace_partial_rotary_mul/op_host/inplace_partial_rotary_mul_tiling.cpp
#   csrc/attention/inplace_partial_rotary_mul/op_host/inplace_partial_rotary_mul_a3_tiling.cpp
# Kernel 实现:
#   csrc/attention/inplace_partial_rotary_mul/op_kernel/inplace_partial_rotary_mul.cpp
#   csrc/attention/inplace_partial_rotary_mul/op_kernel/inplace_partial_rotary_mul.h
#   csrc/attention/inplace_partial_rotary_mul/op_kernel/inplace_partial_rotary_mul_common.h
#   csrc/attention/inplace_partial_rotary_mul/op_kernel/apply_rotary_pos_emb_common.h
#   csrc/attention/inplace_partial_rotary_mul/op_kernel/rotate_half.h
#   csrc/attention/inplace_partial_rotary_mul/op_kernel/rotate_half_base.h
#   csrc/attention/inplace_partial_rotary_mul/op_kernel/rotate_half_bf16.h
#   csrc/attention/inplace_partial_rotary_mul/op_kernel/rotate_interleaved_common.h
# Python 调用方:
#   vllm_ascend/ops/rope_dsv4.py (ComplexExpRotaryEmbedding.forward)
#   vllm_ascend/ops/rotary_embedding.py (AscendRotaryEmbedding 等)
# ============================================================================


def inplace_partial_rotary_mul(
    x: Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.GM),
    cos: Tensor(shape=[cos_sin_size], dtype=dtype, mem_loc=MemLoc.GM),
    sin: Tensor(shape=[cos_sin_size], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.GM),
):
    """InplacePartialRotaryMul 算子DSL实现

    交错式部分旋转位置编码，算法为:
      output = x * cos + rotate_interleaved(x) * sin

    其中 rotate_interleaved 通过奇偶交换实现（Gather + 奇数位取反）。
    仅对 head_dim 的前 rotary_dim 维度应用 RoPE，其余维度直接透传。

    实际 kernel 中还包含:
      - bf16->fp32 Cast (计算前)
      - fp32->bf16 Cast (计算后)
      - Gather (奇偶交换)
      - Muls (奇数位取反, *= -1)
    这些操作在 DSL 中通过 copy 近似，并由拟合系数补偿。
    """
    x_ub = Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.UB)
    rotated_ub = Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.UB)
    cos_ub = Tensor(shape=[cos_sin_size], dtype=dtype, mem_loc=MemLoc.UB)
    sin_ub = Tensor(shape=[cos_sin_size], dtype=dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.UB)

    # 搬入数据 (MTE2): x, cos, sin 从 GM -> UB
    T.TensorOp.null_op(x_ub, x)
    T.TensorOp.copy(rotated_ub, x_ub)
    T.TensorOp.null_op(cos_ub, cos)
    T.TensorOp.null_op(sin_ub, sin)

    # 计算: output = x * cos
    T.TensorOp.mul(output_ub, x_ub, cos_ub)

    # 计算: rotated = rotate_interleaved(x) * sin
    # copy 已经完成奇偶交换，此处直接乘 sin
    T.TensorOp.mul(rotated_ub, rotated_ub, sin_ub)

    # 计算: output = x * cos + rotated * sin
    T.TensorOp.add(output_ub, output_ub, rotated_ub)

    # 搬出 (MTE3)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.InplacePartialRotaryMul, BackendType.THEO)
class TheoInplacePartialRotaryMul(TheoreticalOperator):
    """InplacePartialRotaryMul 理论极限模型

    输入:
      x:   [num_tokens, num_heads, 1, all_head_dim] bf16
      cos: [num_tokens, 1, 1, rotary_dim] fp32
      sin: [num_tokens, 1, 1, rotary_dim] fp32
    输出:
      x:   原地输出, 与输入同 shape 和 dtype

    仅对 all_head_dim 中的前 rotary_dim 维度做 RoPE。
    """

    operator_dsl = inplace_partial_rotary_mul

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['num_tokens', 'rotary_dim', 'input_dtype']
            missing = [k for k in required_keys if k not in input_dict]
            if missing:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: missing keys: {missing}"
                )
        else:
            input_shapes = self.op_input.input_shapes
            output_shapes = self.op_input.output_shapes
            if len(input_shapes) != 3:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: inputs len must be 3"
                )
            if len(output_shapes) != 1:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: outputs len must be 1"
                )
            # cos 和 sin shape 必须相同
            if input_shapes[1] != input_shapes[2]:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: cos and sin shapes must match"
                )
            # x 的第一维必须与 cos 的第一维相同
            if input_shapes[0][0] != input_shapes[1][0]:
                raise ValueError(
                    f"[TheoOp.{TheoInplacePartialRotaryMul.op_name}]: x and cos first dim must match"
                )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            num_tokens = int(input_dict['num_tokens'])
            num_heads = int(input_dict.get('num_heads', 1))
            rotary_dim = int(input_dict['rotary_dim'])
            d_type = DType.from_str(input_dict['input_dtype'])
        else:
            input_shapes = self.op_input.input_shapes
            # x: [num_tokens, num_heads, 1, all_head_dim]
            # cos/sin: [num_tokens, 1, 1, rotary_dim]
            x_shape = input_shapes[0]
            cos_shape = input_shapes[1]
            num_tokens = x_shape[0]
            # num_heads = x_shape 中间维度的乘积
            num_heads = math.prod(x_shape[1:-1]) if len(x_shape) > 2 else 1
            rotary_dim = cos_shape[-1]
            d_type = self.op_input.input_dtypes[0]

        # x_size: 参与旋转计算的总元素数 = num_tokens * num_heads * rotary_dim
        x_size = num_tokens * num_heads * rotary_dim
        # cos_sin_size: cos/sin 的总元素数 = num_tokens * rotary_dim
        cos_sin_size = num_tokens * rotary_dim

        return {
            'x_size': x_size,
            'cos_sin_size': cos_sin_size,
            'dtype': d_type,
        }

    def _adjust_coeff(self, backend_config: BackendConfig):
        """拟合系数设置

        实际 kernel 中包含 DSL 未显式建模的操作:
        - 2x Cast (bf16<->fp32): 约 2 倍 x_size 的 VEC 开销
        - Gather (奇偶交换): 约 1 倍 x_size 的 VEC 开销
        - Muls (奇数位取反): 约 0.5 倍 x_size 的 VEC 开销

        通过 COMP_COEFF 和 SCALAR_TIME 进行整体拟合。
        """
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 0.5

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 0.8

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 2.0
