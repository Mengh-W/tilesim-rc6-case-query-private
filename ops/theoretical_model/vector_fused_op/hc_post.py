# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

TOK, N, D, N_N, x_dtype, out_dtype = T.define_symbol(6)


def hc_post(
    h_out: Tensor(shape=[TOK, D], dtype=x_dtype, mem_loc=MemLoc.GM),
    x: Tensor(shape=[TOK, N, D], dtype=x_dtype, mem_loc=MemLoc.GM),
    h_post: Tensor(shape=[TOK, N], dtype=DType.FP32, mem_loc=MemLoc.GM),
    h_res: Tensor(shape=[TOK, N, N], dtype=DType.FP32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[TOK, N, D], dtype=out_dtype, mem_loc=MemLoc.GM),
):
    """Source-level MhcPost tensor flow.

    The arch35 kernel computes h_out * h_post plus h_res-weighted x rows,
    accumulating in FP32 before casting back to the output dtype.
    """
    h_out_ub = Tensor(shape=[TOK, N, D], dtype=x_dtype, mem_loc=MemLoc.UB)
    x_ub = Tensor(shape=[TOK, N_N, D], dtype=x_dtype, mem_loc=MemLoc.UB)
    h_post_ub = Tensor(shape=[TOK, N, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    h_res_ub = Tensor(shape=[TOK, N_N, D], dtype=DType.FP32, mem_loc=MemLoc.UB)

    h_out_fp32 = Tensor(shape=[TOK, N, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[TOK, N_N, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    post_term = Tensor(shape=[TOK, N, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    res_term = Tensor(shape=[TOK, N_N, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    res_sum = Tensor(shape=[TOK, N, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_fp32 = Tensor(shape=[TOK, N, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_out = Tensor(shape=[TOK, N, D], dtype=out_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.broadcast(h_out_ub, h_out)
    T.TensorOp.cast(h_out_fp32, h_out_ub)
    T.TensorOp.broadcast(h_post_ub, h_post)
    T.TensorOp.mul(post_term, h_out_fp32, h_post_ub)

    T.TensorOp.broadcast(x_ub, x)
    T.TensorOp.cast(x_fp32, x_ub)
    T.TensorOp.broadcast(h_res_ub, h_res)
    T.TensorOp.mul(res_term, x_fp32, h_res_ub)
    T.TensorOp.reduce_sum(res_sum, res_term, config={"reduce_axis": 2})
    T.TensorOp.add(y_fp32, post_term, res_sum)
    T.TensorOp.cast(y_out, y_fp32)
    T.TensorOp.store(y_out)


@op_registry.register(OpType.HcPost, BackendType.THEO)
class TheoHcPost(TheoreticalOperator):
    operator_dsl = hc_post

    def _input_check(self):
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            self._parse_input_dict(input_dict)
            return
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 4:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: inputs len must be 4")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: outputs len must be 1")
        if len(input_dtypes) != 4 or len(output_dtypes) != 1:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: dtype count mismatch")

        tok, n, d = self._parse_output_shape(output_shapes[0])
        h_out_shape = self._flatten_h_out(input_shapes[0])
        x_shape = self._flatten_x(input_shapes[1])
        h_post_shape = self._flatten_h_post(input_shapes[2])
        h_res_shape = self._flatten_h_res(input_shapes[3])

        if h_out_shape != [tok, d]:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: h_out must be [TOK, D]")
        if x_shape != [tok, n, d]:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: x must be [TOK, N, D]")
        if h_post_shape != [tok, n]:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: h_post must be [TOK, N]")
        if h_res_shape != [tok, n, n]:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: h_res must be [TOK, N, N]")
        if input_dtypes[0] != input_dtypes[1] or output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: h_out/x/out dtypes must match")
        if input_dtypes[2] != DType.FP32 or input_dtypes[3] != DType.FP32:
            raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: h_post/h_res dtypes must be FP32")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            return self._parse_input_dict(input_dict)
        tok, n, d = self._parse_output_shape(self.op_input.output_shapes[0])
        return {
            "TOK": tok,
            "N": n,
            "D": d,
            "N_N": n * n,
            "x_dtype": self.op_input.input_dtypes[0],
            "out_dtype": self.op_input.output_dtypes[0],
        }

    @staticmethod
    def _parse_output_shape(shape: list[int]) -> tuple[int, int, int]:
        if len(shape) == 4:
            return shape[0] * shape[1], shape[2], shape[3]
        if len(shape) == 3:
            return shape[0], shape[1], shape[2]
        raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: output rank must be 3 or 4")

    @staticmethod
    def _flatten_h_out(shape: list[int]) -> list[int]:
        if len(shape) == 3:
            return [shape[0] * shape[1], shape[2]]
        if len(shape) == 2:
            return shape
        return []

    @staticmethod
    def _flatten_x(shape: list[int]) -> list[int]:
        if len(shape) == 4:
            return [shape[0] * shape[1], shape[2], shape[3]]
        if len(shape) == 3:
            return shape
        return []

    @staticmethod
    def _dict_int(input_dict: dict, *keys, default=None) -> int:
        for key in keys:
            if key in input_dict:
                return int(input_dict[key])
        if default is not None:
            return int(default)
        raise ValueError(f"[TheoOp.{TheoHcPost.op_name}]: inputs dict missing one of keys: {keys}")

    def _parse_input_dict(self, input_dict: dict) -> dict[str, Any]:
        tok = self._dict_int(input_dict, "tok", "t", "seq", "tokens")
        n = self._dict_int(input_dict, "n", "num_heads", "post_heads", default=4)
        d = self._dict_int(input_dict, "d", "hidden_dim", "head_dim")
        x_dtype = DType.from_str(input_dict.get("input_dtype", input_dict.get("x_dtype", "BFLOAT16")))
        return {
            "TOK": tok,
            "N": n,
            "D": d,
            "N_N": n * n,
            "x_dtype": x_dtype,
            "out_dtype": DType.from_str(input_dict.get("output_dtype", input_dict.get("out_dtype", x_dtype.desc))),
        }

    @staticmethod
    def _flatten_h_post(shape: list[int]) -> list[int]:
        if len(shape) == 3:
            return [shape[0] * shape[1], shape[2]]
        if len(shape) == 2:
            return shape
        return []

    @staticmethod
    def _flatten_h_res(shape: list[int]) -> list[int]:
        if len(shape) == 4:
            return [shape[0] * shape[1], shape[2], shape[3]]
        if len(shape) == 3:
            return shape
        return []
