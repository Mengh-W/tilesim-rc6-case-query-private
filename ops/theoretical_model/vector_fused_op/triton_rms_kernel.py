# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

ROW, DIM, input_dtype = T.define_symbol(3)


# ============================================================================
# vllm-ascend 源码参考 (repo: vllm-project/vllm-ascend)
#
# Triton kernel:
#   vllm_ascend/ops/triton/rms_norm.py
# DeepSeek DSA 调用:
#   vllm_ascend/attention/dsa_v1.py
#   vllm_ascend/attention/context_parallel/dsa_cp.py
#   vllm_ascend/device/device_op.py::apply_dsa_q_rms
#
# 实际输入 q 为 [tokens, heads, dim]，wrapper 将其展平为
# [tokens * heads, dim]。Kernel 不带 gamma，也不输出 rstd：
#   variance = sum(x * x, axis=-1) / dim
#   output = x * rsqrt(variance + epsilon)
# ============================================================================


def triton_rms_kernel(
    x: Tensor(shape=[ROW, DIM], dtype=input_dtype, mem_loc=MemLoc.GM),
    output: Tensor(shape=[ROW, DIM], dtype=input_dtype, mem_loc=MemLoc.GM),
):
    """triton_q_rms 的理论极限 DSL。

    FP16/BF16 输入转换为 FP32 完成平方、归约、rsqrt 和归一化，最后转回
    输入 dtype；FP32 输入的首尾 cast 会被后端视为无操作。

    当前 DSL/Core 层限制（不修改公共实现）:
      1. 真实 kernel 的 `/ DIM` 与 `+ epsilon` 分别是 MULS/ADDS 立即数
         指令。当前 evaluator 会把标量 Tensor 当作普通输入搬入 GM。
         为避免虚构 8 字节 GM 流量，这里分别用一次同规模 MUL 和 ADD
         代理对应向量指令吞吐；数值语义不用于理论性能计算。
      2. Triton grid 固定为 num_vectorcore，BLOCK_M=min(16,
         ceil(ROW/num_vectorcore))。理论后端按总工作量在配置的 AIV 核间
         理想均分，没有显式模拟尾核空闲和每核 row 分配，因此小 ROW
         Case 可能略偏乐观。
    """
    x_ub = Tensor(shape=[ROW, DIM], dtype=input_dtype, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[ROW, DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
    square_fp32 = Tensor(shape=[ROW, DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sum_fp32 = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    mean_fp32 = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    eps_fp32 = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd_fp32 = Tensor(shape=[ROW, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd_broadcast = Tensor(shape=[ROW, DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
    normalized_fp32 = Tensor(shape=[ROW, DIM], dtype=DType.FP32, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[ROW, DIM], dtype=input_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(x_ub, x)
    T.TensorOp.cast(x_fp32, x_ub)
    T.TensorOp.mul(square_fp32, x_fp32, x_fp32)
    T.TensorOp.reduce_sum(sum_fp32, square_fp32, config={"reduce_axis": 1})

    # MUL/ADD 分别代理 MULS(1/DIM) 和 ADDS(epsilon)，避免标量 GM 搬运。
    T.TensorOp.mul(mean_fp32, sum_fp32, sum_fp32)
    T.TensorOp.add(eps_fp32, mean_fp32, mean_fp32)
    T.TensorOp.rsqrt(rstd_fp32, eps_fp32)
    T.TensorOp.broadcast(rstd_broadcast, rstd_fp32)
    T.TensorOp.mul(normalized_fp32, x_fp32, rstd_broadcast)
    T.TensorOp.cast(output_ub, normalized_fp32)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.TritonRmsKernel, BackendType.THEO)
class TheoTritonRmsKernel(TheoreticalOperator):
    """DeepSeek triton_q_rms 理论极限模型."""

    operator_dsl = triton_rms_kernel

    def _input_check(self):
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            required = ["num_tokens", "num_heads", "dim", "input_dtype"]
            missing = [key for key in required if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{self.op_name}]: missing keys: {missing}")
            self._check_common(
                int(input_dict["num_tokens"]),
                int(input_dict["num_heads"]),
                int(input_dict["dim"]),
                DType.from_str(input_dict["input_dtype"]),
            )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        if len(input_shapes) != 1 or len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected one input and one output")
        if len(input_dtypes) != 1 or len(output_dtypes) != 1:
            raise ValueError(f"[TheoOp.{self.op_name}]: dtype count mismatch")
        if len(input_shapes[0]) not in {2, 3}:
            raise ValueError(
                f"[TheoOp.{self.op_name}]: q must have shape [rows, dim] or [tokens, heads, dim]"
            )
        if output_shapes[0] != input_shapes[0]:
            raise ValueError(f"[TheoOp.{self.op_name}]: output shape must match q")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"[TheoOp.{self.op_name}]: output dtype must match q")
        if len(input_shapes[0]) == 2:
            rows, dim = input_shapes[0]
            self._check_common(rows, 1, dim, input_dtypes[0])
        else:
            self._check_common(*input_shapes[0], input_dtypes[0])

    @staticmethod
    def _check_common(num_tokens: int, num_heads: int, dim: int, dtype: DType):
        if num_tokens <= 0 or num_heads <= 0 or dim <= 0:
            raise ValueError("[TheoOp.TheoTritonRmsKernel]: dimensions must be positive")
        if dim > 2048:
            raise ValueError("[TheoOp.TheoTritonRmsKernel]: dim must not exceed 2048")
        if dtype not in {DType.FP16, DType.BF16, DType.FP32}:
            raise ValueError("[TheoOp.TheoTritonRmsKernel]: only FP16, BF16 and FP32 are supported")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            return {
                "ROW": int(input_dict["num_tokens"]) * int(input_dict["num_heads"]),
                "DIM": int(input_dict["dim"]),
                "input_dtype": DType.from_str(input_dict["input_dtype"]),
            }

        shape = self.op_input.input_shapes[0]
        if len(shape) == 2:
            row, dim = shape
        else:
            row, dim = shape[0] * shape[1], shape[2]
        return {
            "ROW": row,
            "DIM": dim,
            "input_dtype": self.op_input.input_dtypes[0],
        }
