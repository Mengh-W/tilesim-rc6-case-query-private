# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from ops.theoretical_model.cv_fused_op.ffn_swiglu import ffn_swiglu

m, k, n = [128] * 3
d_type = DType.FP32


def theo_addmm_bias_2d(
    input_bias: Tensor(shape=[m, n], dtype=d_type, mem_loc=MemLoc.GM),
    input1: Tensor(shape=[m, k], dtype=d_type, mem_loc=MemLoc.GM),
    input2: Tensor(shape=[k, n], dtype=d_type, mem_loc=MemLoc.GM),
    output: Tensor(shape=[m, n], dtype=d_type, mem_loc=MemLoc.GM),
):
    """AddMM: output = mat1 @ mat2 + bias, with 2-D bias."""
    temp_value = Tensor(shape=[m, n], dtype=d_type, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[m, n], dtype=d_type, mem_loc=MemLoc.UB)

    T.TensorOp.gemm(temp_value, input1, input2)
    T.TensorOp.add(output_ub, temp_value, input_bias)
    T.TensorOp.store(output_ub)


def theo_addmm_bias_1d(
    input_bias: Tensor(shape=[n], dtype=d_type, mem_loc=MemLoc.GM),
    input1: Tensor(shape=[m, k], dtype=d_type, mem_loc=MemLoc.GM),
    input2: Tensor(shape=[k, n], dtype=d_type, mem_loc=MemLoc.GM),
    output: Tensor(shape=[m, n], dtype=d_type, mem_loc=MemLoc.GM),
):
    """AddMM: output = mat1 @ mat2 + bias, with 1-D bias."""
    temp_value = Tensor(shape=[m, n], dtype=d_type, mem_loc=MemLoc.UB)
    bias_bc = Tensor(shape=[m, n], dtype=d_type, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[m, n], dtype=d_type, mem_loc=MemLoc.UB)

    T.TensorOp.gemm(temp_value, input1, input2)
    T.TensorOp.broadcast(bias_bc, input_bias)
    T.TensorOp.add(output_ub, temp_value, bias_bc)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.AddMM, BackendType.THEO)
class TheoAddMm(TheoreticalOperator):
    @property
    def operator_dsl(self):
        if len(self.op_input.input_shapes) == 4:
            return ffn_swiglu
        if len(self.op_input.input_shapes[0]) == 1:
            return theo_addmm_bias_1d
        return theo_addmm_bias_2d

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = ["m", "k", "n", "input_dtype"]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoAddMm.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) == 4:
            if input_shapes[0][0] != output_shapes[0][0]:
                raise ValueError("[TheoOp.ffn_swiglu]: SEQ mismatch")
            if input_shapes[3][1] != output_shapes[0][1]:
                raise ValueError("[TheoOp.ffn_swiglu]: HIDDEN mismatch")
            return

        if len(input_shapes) != 3:
            raise ValueError("[TheoOp.addMm]: inputs len must be 3")

        bias_shape = input_shapes[0]
        if bias_shape == output_shapes[0] and input_shapes[1][0] == output_shapes[0][1]:
            raise ValueError("[TheoOp.ffn_swiglu]: inputs len must be 4")

        ma_size, ka_size = input_shapes[1]
        kb_size, nb_size = input_shapes[2]
        mc_size, nc_size = output_shapes[0]

        if ka_size != kb_size:
            nb_size, kb_size = input_shapes[2]

        if ma_size != mc_size:
            raise ValueError("[TheoOp.addMm]: m dim do not match")
        if ka_size != kb_size:
            raise ValueError("[TheoOp.addMm]: k dim do not match")
        if nb_size != nc_size:
            raise ValueError("[TheoOp.addMm]: n dim do not match")
        if bias_shape not in ([nc_size], [mc_size, nc_size]):
            raise ValueError("[TheoOp.addMm]: bias shape mismatch")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m": int(input_dict["m"]),
                "k": int(input_dict["k"]),
                "n": int(input_dict["n"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        input_shapes = self.op_input.input_shapes

        if len(input_shapes) == 4:
            return {
                "SEQ": input_shapes[0][0],
                "HIDDEN": input_shapes[0][1],
                "INTER": input_shapes[1][1],
                "dtype_x": self.op_input.input_dtypes[0],
                "dtype_w": self.op_input.input_dtypes[1],
            }

        ma_size, ka_size = input_shapes[1]
        kb_size, nb_size = input_shapes[2]

        if ka_size != kb_size and nb_size == ka_size:
            nb_size, kb_size = input_shapes[2]

        return {
            "m": ma_size,
            "k": ka_size,
            "n": nb_size,
            "d_type": self.op_input.input_dtypes[0],
        }
