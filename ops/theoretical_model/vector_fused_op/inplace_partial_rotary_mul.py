# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

x_size, cos_sin_size, x_dtype, rope_dtype = T.define_symbol(4)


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
#   vllm_ascend/attention/dsa_v1.py
#   vllm_ascend/attention/context_parallel/dsa_cp.py
# ============================================================================


def inplace_partial_rotary_mul(
    x: Tensor(shape=[x_size], dtype=x_dtype, mem_loc=MemLoc.GM),
    cos: Tensor(shape=[cos_sin_size], dtype=rope_dtype, mem_loc=MemLoc.GM),
    sin: Tensor(shape=[cos_sin_size], dtype=rope_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[x_size], dtype=x_dtype, mem_loc=MemLoc.GM),
):
    """InplacePartialRotaryMul 算子DSL实现

    交错式部分旋转位置编码，算法为:
      output = x * cos + rotate_interleaved(x) * sin

    其中 rotate_interleaved 通过奇偶交换实现（Gather + 交替位置取反）。
    算子只读写 x 最后一维 [start, end) 对应的 partial slice；该 DSL
    使用 x_size 表示 slice 的元素数，因此 slice 的绝对位置不影响代价。

    FP16/BF16 输入和 rope table 都转换到 FP32 后计算，再转换回 x_dtype。

    建模限制与后续公共层改进建议:
      1. 实际 kernel 的 rotate_interleaved 由 Gather 奇偶交换和交替位置
         取反组成。TileOpCode 已有 GATHER 且理论后端以 VCOPY 吞吐作为
         代理，但 TensorOp DSL 尚未暴露 gather 方法。为避免修改公共
         core 层，本模型暂时使用 copy 作为 Gather 的等价代价代理。
      2. 实际 MULS 的 -1 是指令立即数，不产生 GM 搬运。当前理论后端
         会把 DSL 中的标量 Tensor 当作普通输入搬入。为避免修改公共
         evaluator，本模型暂不显式加入 MULS；因此 VEC 时间缺少一次
         符号翻转开销。后续若统一修改公共层，应让 *S 指令跳过标量
         立即数搬运，并在 TensorOp 中正式暴露 gather。
    """
    x_ub = Tensor(shape=[x_size], dtype=x_dtype, mem_loc=MemLoc.UB)
    cos_ub = Tensor(shape=[cos_sin_size], dtype=rope_dtype, mem_loc=MemLoc.UB)
    sin_ub = Tensor(shape=[cos_sin_size], dtype=rope_dtype, mem_loc=MemLoc.UB)

    x_fp32 = Tensor(shape=[x_size], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rotated_fp32 = Tensor(shape=[x_size], dtype=DType.FP32, mem_loc=MemLoc.UB)
    cos_fp32 = Tensor(shape=[cos_sin_size], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sin_fp32 = Tensor(shape=[cos_sin_size], dtype=DType.FP32, mem_loc=MemLoc.UB)
    term1_fp32 = Tensor(shape=[x_size], dtype=DType.FP32, mem_loc=MemLoc.UB)
    term2_fp32 = Tensor(shape=[x_size], dtype=DType.FP32, mem_loc=MemLoc.UB)
    output_fp32 = Tensor(shape=[x_size], dtype=DType.FP32, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[x_size], dtype=x_dtype, mem_loc=MemLoc.UB)

    # 搬入数据 (MTE2): x, cos, sin 从 GM -> UB
    T.TensorOp.null_op(x_ub, x)
    T.TensorOp.null_op(cos_ub, cos)
    T.TensorOp.null_op(sin_ub, sin)

    # 实际 kernel 统一使用 FP32 做旋转计算
    T.TensorOp.cast(x_fp32, x_ub)
    T.TensorOp.cast(cos_fp32, cos_ub)
    T.TensorOp.cast(sin_fp32, sin_ub)

    # rotate_interleaved 的 Gather 暂以一次 VCOPY 代价近似。
    # 交替位置取反的 MULS 暂不显式建模，原因见函数注释。
    T.TensorOp.copy(rotated_fp32, x_fp32)

    T.TensorOp.mul(term1_fp32, x_fp32, cos_fp32)
    T.TensorOp.mul(term2_fp32, rotated_fp32, sin_fp32)
    T.TensorOp.add(output_fp32, term1_fp32, term2_fp32)
    T.TensorOp.cast(output_ub, output_fp32)

    # 只将 partial slice 原地写回 x
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.InplacePartialRotaryMul, BackendType.THEO)
class TheoInplacePartialRotaryMul(TheoreticalOperator):
    """InplacePartialRotaryMul 理论极限模型

    输入:
      x:   [B, S, N, all_head_dim] FP16/BF16/FP32
      cos: 可广播到 x 的 [B, S, N, rotary_dim]
      sin: 与 cos shape/dtype 相同
    输出:
      x:   原地输出, 与输入同 shape 和 dtype

    仅对 all_head_dim 的 [start, end) slice 做 RoPE；rotary_dim=end-start。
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
            # cos 和 sin shape 必须相同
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
