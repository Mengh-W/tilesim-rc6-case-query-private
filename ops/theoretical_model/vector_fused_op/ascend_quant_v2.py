# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype_x, dtype_y = T.define_symbol(4)


def _ascend_quant_base_fp16bf16(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    x_ub = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_scaled = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[ROW, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[ROW, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(x_ub, x)
    T.TensorOp.cast(x_fp32, x_ub)
    T.TensorOp.mul(x_scaled, x_fp32, scale)
    T.TensorOp.cast(x_int32, x_scaled)
    T.TensorOp.cast(x_fp16, x_int32)
    T.TensorOp.cast(out, x_fp16)
    T.TensorOp.store(out)


def _ascend_quant_base_fp32(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    x_scaled = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[ROW, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[ROW, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)

    T.TensorOp.mul(x_scaled, x, scale)
    T.TensorOp.cast(x_int32, x_scaled)
    T.TensorOp.cast(x_fp16, x_int32)
    T.TensorOp.cast(out, x_fp16)
    T.TensorOp.store(out)


def _ascend_quant_offset_fp16bf16(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    x_ub = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_scaled = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_bias = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[ROW, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[ROW, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(x_ub, x)
    T.TensorOp.cast(x_fp32, x_ub)
    T.TensorOp.mul(x_scaled, x_fp32, scale)
    T.TensorOp.add(x_bias, x_scaled, offset)
    T.TensorOp.cast(x_int32, x_bias)
    T.TensorOp.cast(x_fp16, x_int32)
    T.TensorOp.cast(out, x_fp16)
    T.TensorOp.store(out)


def _ascend_quant_offset_fp32(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    x_scaled = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_bias = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[ROW, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[ROW, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)

    T.TensorOp.mul(x_scaled, x, scale)
    T.TensorOp.add(x_bias, x_scaled, offset)
    T.TensorOp.cast(x_int32, x_bias)
    T.TensorOp.cast(x_fp16, x_int32)
    T.TensorOp.cast(out, x_fp16)
    T.TensorOp.store(out)


def _ascend_quant_sqrt_fp16bf16(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    x_ub = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_scaled = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[ROW, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[ROW, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(x_ub, x)
    T.TensorOp.cast(x_fp32, x_ub)
    T.TensorOp.mul(x_scaled, x_fp32, scale)
    T.TensorOp.mul(x_scaled, x_scaled, scale)
    T.TensorOp.cast(x_int32, x_scaled)
    T.TensorOp.cast(x_fp16, x_int32)
    T.TensorOp.cast(out, x_fp16)
    T.TensorOp.store(out)


def _ascend_quant_sqrt_fp32(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    x_scaled = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[ROW, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[ROW, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)

    T.TensorOp.mul(x_scaled, x, scale)
    T.TensorOp.mul(x_scaled, x_scaled, scale)
    T.TensorOp.cast(x_int32, x_scaled)
    T.TensorOp.cast(x_fp16, x_int32)
    T.TensorOp.cast(out, x_fp16)
    T.TensorOp.store(out)


def _ascend_quant_offset_sqrt_fp16bf16(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    x_ub = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_scaled = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_bias = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[ROW, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[ROW, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(x_ub, x)
    T.TensorOp.cast(x_fp32, x_ub)
    T.TensorOp.mul(x_scaled, x_fp32, scale)
    T.TensorOp.mul(x_scaled, x_scaled, scale)
    T.TensorOp.add(x_bias, x_scaled, offset)
    T.TensorOp.cast(x_int32, x_bias)
    T.TensorOp.cast(x_fp16, x_int32)
    T.TensorOp.cast(out, x_fp16)
    T.TensorOp.store(out)


def _ascend_quant_offset_sqrt_fp32(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    x_scaled = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_bias = Tensor(shape=[ROW, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[ROW, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[ROW, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)

    T.TensorOp.mul(x_scaled, x, scale)
    T.TensorOp.mul(x_scaled, x_scaled, scale)
    T.TensorOp.add(x_bias, x_scaled, offset)
    T.TensorOp.cast(x_int32, x_bias)
    T.TensorOp.cast(x_fp16, x_int32)
    T.TensorOp.cast(out, x_fp16)
    T.TensorOp.store(out)


def ascend_quant_v2(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    _ascend_quant_base_fp16bf16(x, scale, offset, out)


@op_registry.register(OpType.AscendQuantV2, BackendType.THEO)
class TheoAscendQuantV2(TheoreticalOperator):
    @property
    def operator_dsl(self):
        input_dict = self.op_input.input_dict or {}
        has_offset = int(input_dict.get("has_offset", 1))
        sqrt_mode = int(input_dict.get("sqrt_mode", 0))
        if input_dict:
            dtype_x = DType.from_str(input_dict["input_dtype"])
        else:
            dtype_x = self.op_input.input_dtypes[0]

        if dtype_x == DType.FP32:
            if has_offset and sqrt_mode:
                return _ascend_quant_offset_sqrt_fp32
            if has_offset:
                return _ascend_quant_offset_fp32
            if sqrt_mode:
                return _ascend_quant_sqrt_fp32
            return _ascend_quant_base_fp32

        if has_offset and sqrt_mode:
            return _ascend_quant_offset_sqrt_fp16bf16
        if has_offset:
            return _ascend_quant_offset_fp16bf16
        if sqrt_mode:
            return _ascend_quant_sqrt_fp16bf16
        return _ascend_quant_base_fp16bf16

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "row",
                "col",
                "input_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoAscendQuantV2.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError(
                f"[TheoOp.{TheoAscendQuantV2.op_name}]: inputs len must be 3"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[TheoOp.{TheoAscendQuantV2.op_name}]: outputs len must be 1"
            )
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                f"[TheoOp.{TheoAscendQuantV2.op_name}]: input and output shape must be equal"
            )
        if input_shapes[1][0] != input_shapes[0][1]:
            raise ValueError(
                f"[TheoOp.{TheoAscendQuantV2.op_name}]: scale shape mismatch"
            )
        if input_shapes[2][0] != input_shapes[0][1]:
            raise ValueError(
                f"[TheoOp.{TheoAscendQuantV2.op_name}]: offset shape mismatch"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ROW": int(input_dict["row"]),
                "COL": int(input_dict["col"]),
                "dtype_x": DType.from_str(input_dict["input_dtype"]),
                "dtype_y": DType.from_str(
                    input_dict.get("output_dtype", input_dict["input_dtype"])
                ),
            }

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        return {
            "ROW": input_shapes[0][0],
            "COL": input_shapes[0][1],
            "dtype_x": input_dtypes[0],
            "dtype_y": output_dtypes[0],
        }
