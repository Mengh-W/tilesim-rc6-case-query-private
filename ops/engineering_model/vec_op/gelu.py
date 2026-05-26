# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

ROW, COL, TM = T.define_symbol(3)
dtype_x, dtype_y = T.define_symbol(2)


def gelu_l0(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    one: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    neg_alpha: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    GELU 算子 DSL 实现，使用 sigmoid 近似版本

    gelu(x) ≈ x * sigmoid(1.702 * x)
            = x / (1 + exp(-1.702 * x))

    输入:
        x:         [ROW, COL]
        one:       [1], 值为 1.0
        neg_alpha: [1], 值为 -1.702

    输出:
        y: [ROW, COL]
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    one_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    neg_alpha_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)

    x_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    one_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    neg_alpha_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    neg_alpha_x_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    exp_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    denom_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)

    with T.Task(name="gelu", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        x_fp32_valid = x_fp32[0:row_size, :]
        neg_alpha_x_fp32_valid = neg_alpha_x_fp32[0:row_size, :]
        exp_fp32_valid = exp_fp32[0:row_size, :]
        denom_fp32_valid = denom_fp32[0:row_size, :]
        y_fp32_valid = y_fp32[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]

        y_gm = y[row_start:row_end, :]

        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])
        T.TileOp.copy(one_tile, one)
        T.TileOp.copy(neg_alpha_tile, neg_alpha)

        T.TileOp.cast(x_fp32_valid, x_tile_valid)
        T.TileOp.cast(one_fp32, one_tile)
        T.TileOp.cast(neg_alpha_fp32, neg_alpha_tile)

        # neg_alpha_x = -1.702 * x
        T.TileOp.muls(neg_alpha_x_fp32_valid, x_fp32_valid, neg_alpha_fp32)

        # exp_val = exp(-1.702 * x)
        T.TileOp.exp(exp_fp32_valid, neg_alpha_x_fp32_valid)

        # denom = 1 + exp(-1.702 * x)
        T.TileOp.add(denom_fp32_valid, exp_fp32_valid, one_fp32)

        # y = x / denom
        T.TileOp.div(y_fp32_valid, x_fp32_valid, denom_fp32_valid)

        T.TileOp.cast(y_tile_valid, y_fp32_valid)
        T.TileOp.copy(y_gm, y_tile_valid)


@op_registry.register(OpType.Gelu, BackendType.ENG)
class EngGelu(EngineeringOperator):
    """GELU 算子的工程表示"""

    @property
    def operator_dsl(self):
        return gelu_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngGelu.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 3:
            raise ValueError(f"[EngOp.{EngGelu.op_name}]: inputs len must be 3")
        if len(output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngGelu.op_name}]: outputs len must be 1")

        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                f"[EngOp.{EngGelu.op_name}]: input shape {input_shapes[0]} must match output shape {output_shapes[0]}"
            )
        if input_shapes[1] != [1]:
            raise ValueError(
                f"[EngOp.{EngGelu.op_name}]: one shape {input_shapes[1]} must be [1]"
            )
        if input_shapes[2] != [1]:
            raise ValueError(
                f"[EngOp.{EngGelu.op_name}]: neg_alpha shape {input_shapes[2]} must be [1]"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "gelu": [
                    TaskIndexConfig(
                        index_name="i",
                        seq_num=0,
                        split_core_stride=1,
                        enable_swizzle=False,
                    )
                ]
            },
        )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(input_dict["row"])
            col = int(input_dict["col"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x_val = input_dtypes[0]
            dtype_y_val = self.op_input.output_dtypes[0]

        tile_m = max(1, 10000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [
        [2048, 1024],  # x
        [1],  # one
        [1],  # neg_alpha
    ]
    output_shapes = [[2048, 1024]]

    input_dtypes = [
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
    ]
    output_dtypes = [DType.FP16.name]

    accelerator = "../../../core/config/arc_config/910B1/910B1.yaml"

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "accelerator": accelerator,
        "aiv_core_num": 48,
    }

    op_input_obj = EngGelu.op_input_convert(op_input)
    res = EngGelu(op_input_obj).run()

    res.print_format()
