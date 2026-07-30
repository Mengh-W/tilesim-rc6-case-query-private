# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for ReshapeAndCacheNdKernel."""

from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

TOKENS, HEADS, HEAD_DIM, data_dtype, index_dtype = T.define_symbol(5)
ERR_PREFIX = "[TheoOp.ReshapeAndCacheNdKernel]"


def reshape_and_cache_nd(
    key: Tensor(shape=[TOKENS, HEADS, HEAD_DIM], dtype=data_dtype, mem_loc=MemLoc.GM),
    value: Tensor(shape=[TOKENS, HEADS, HEAD_DIM], dtype=data_dtype, mem_loc=MemLoc.GM),
    key_cache: Tensor(
        shape=[TOKENS, HEADS, HEAD_DIM], dtype=data_dtype, mem_loc=MemLoc.GM
    ),
    value_cache: Tensor(
        shape=[TOKENS, HEADS, HEAD_DIM], dtype=data_dtype, mem_loc=MemLoc.GM
    ),
    slot_mapping: Tensor(shape=[TOKENS], dtype=index_dtype, mem_loc=MemLoc.GM),
    key_cache_out: Tensor(
        shape=[TOKENS, HEADS, HEAD_DIM], dtype=data_dtype, mem_loc=MemLoc.GM
    ),
    value_cache_out: Tensor(
        shape=[TOKENS, HEADS, HEAD_DIM], dtype=data_dtype, mem_loc=MemLoc.GM
    ),
):
    """Write new K/V rows into their paged-cache destinations by slot."""
    key_ub = Tensor(
        shape=[TOKENS, HEADS, HEAD_DIM], dtype=data_dtype, mem_loc=MemLoc.UB
    )
    value_ub = Tensor(
        shape=[TOKENS, HEADS, HEAD_DIM], dtype=data_dtype, mem_loc=MemLoc.UB
    )
    slots_ub = Tensor(shape=[TOKENS], dtype=index_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(key_ub, key)
    T.TensorOp.null_op(value_ub, value)
    T.TensorOp.null_op(slots_ub, slot_mapping)
    T.TensorOp.as_strided(key_cache_out, key_ub)
    T.TensorOp.as_strided(value_cache_out, value_ub)
    T.TensorOp.store(key_ub)
    T.TensorOp.store(value_ub)


@op_registry.register(OpType.ReshapeAndCacheNdKernel, BackendType.THEO)
class TheoReshapeAndCacheNdKernel(TheoreticalOperator):
    operator_dsl = reshape_and_cache_nd

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "tokens",
                "heads",
                "head_dim",
                "input_dtype",
                "index_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"{ERR_PREFIX}: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 5 or len(output_shapes) != 2:
            raise ValueError(f"{ERR_PREFIX}: requires 5 inputs and 2 outputs")
        if len(input_dtypes) != 5 or len(output_dtypes) != 2:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")
        if input_shapes[0] != input_shapes[1]:
            raise ValueError(f"{ERR_PREFIX}: key and value shapes must match")
        if output_shapes != input_shapes[2:4]:
            raise ValueError(f"{ERR_PREFIX}: outputs must match cache shapes")
        if input_shapes[4][0] != input_shapes[0][0]:
            raise ValueError(
                f"{ERR_PREFIX}: slot_mapping length must match token count"
            )
        if (
            input_dtypes[0] != input_dtypes[1]
            or input_dtypes[0] != output_dtypes[0]
            or input_dtypes[0] != output_dtypes[1]
        ):
            raise ValueError(f"{ERR_PREFIX}: K/V cache dtypes must match")
        if input_dtypes[4] not in (DType.INT32, DType.INT64):
            raise ValueError(f"{ERR_PREFIX}: slot_mapping dtype must be INT32 or INT64")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "TOKENS": int(input_dict["tokens"]),
                "HEADS": int(input_dict["heads"]),
                "HEAD_DIM": int(input_dict["head_dim"]),
                "data_dtype": DType.from_str(input_dict["input_dtype"]),
                "index_dtype": DType.from_str(input_dict["index_dtype"]),
            }

        key_shape = self.op_input.input_shapes[0]
        return {
            "TOKENS": key_shape[0],
            "HEADS": key_shape[1],
            "HEAD_DIM": key_shape[2],
            "data_dtype": self.op_input.input_dtypes[0],
            "index_dtype": self.op_input.input_dtypes[4],
        }
