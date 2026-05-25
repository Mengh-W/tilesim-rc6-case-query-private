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
dtype_x, dtype_gamma, dtype_y, dtype_rstd = T.define_symbol(4)


def rms_norm_l0(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.GM),
    d_inv: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    eps: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    one: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
    rstd_out: Tensor(shape=[ROW, 1], dtype=dtype_rstd, mem_loc=MemLoc.GM),
):
    """
    RmsNorm 算子 DSL 实现

    mean_square = reduce_sum(x * x, axis=-1) * d_inv
    rstd = 1 / sqrt(mean_square + eps)
    y = x * rstd * gamma

    输入:
        x:      [ROW, COL]
        gamma:  [COL]
        d_inv:  [1], 通常为 1.0 / COL
        eps:    [1]
        one:    [1], 值为 1.0
    输出:
        y:        [ROW, COL]
        rstd_out: [ROW, 1]
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    gamma_tile = Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.UB)
    d_inv_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    eps_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    one_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)

    x_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    gamma_fp32 = Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    d_inv_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    eps_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    one_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    x_square_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    reduce_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sqrt_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd_bc_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    y_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    rstd_tile = Tensor(shape=[TM, 1], dtype=dtype_rstd, mem_loc=MemLoc.UB)

    with T.Task(name="rms_norm", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        x_fp32_valid = x_fp32[0:row_size, :]
        x_square_fp32_valid = x_square_fp32[0:row_size, :]
        reduce_fp32_valid = reduce_fp32[0:row_size, :]
        sqrt_fp32_valid = sqrt_fp32[0:row_size, :]
        rstd_fp32_valid = rstd_fp32[0:row_size, :]
        rstd_bc_fp32_valid = rstd_bc_fp32[0:row_size, :]
        y_fp32_valid = y_fp32[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]
        rstd_tile_valid = rstd_tile[0:row_size, :]

        y_gm = y[row_start:row_end, :]
        rstd_gm = rstd_out[row_start:row_end, :]

        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])
        T.TileOp.copy(gamma_tile, gamma)
        T.TileOp.copy(d_inv_tile, d_inv)
        T.TileOp.copy(eps_tile, eps)
        T.TileOp.copy(one_tile, one)

        T.TileOp.cast(x_fp32_valid, x_tile_valid)
        T.TileOp.cast(gamma_fp32, gamma_tile)
        T.TileOp.cast(d_inv_fp32, d_inv_tile)
        T.TileOp.cast(eps_fp32, eps_tile)
        T.TileOp.cast(one_fp32, one_tile)

        # x_square = x * x
        T.TileOp.mul(x_square_fp32_valid, x_fp32_valid, x_fp32_valid)

        # reduce = sum(x_square, axis=-1)
        T.TileOp.reduce_sum(reduce_fp32_valid, x_square_fp32_valid, axis=-1)

        # mean_square = reduce * d_inv
        T.TileOp.muls(reduce_fp32_valid, reduce_fp32_valid, d_inv_fp32)

        # mean_square_eps = mean_square + eps
        T.TileOp.add(reduce_fp32_valid, reduce_fp32_valid, eps_fp32)

        # sqrt = sqrt(mean_square + eps)
        T.TileOp.sqrt(sqrt_fp32_valid, reduce_fp32_valid)

        # rstd = 1 / sqrt(mean_square + eps)
        T.TileOp.div(rstd_fp32_valid, one_fp32, sqrt_fp32_valid)

        # save rstd
        T.TileOp.cast(rstd_tile_valid, rstd_fp32_valid)
        T.TileOp.copy(rstd_gm, rstd_tile_valid)

        # broadcast rstd: [TM, 1] -> [TM, COL]
        T.TileOp.broadcast(rstd_bc_fp32_valid, rstd_fp32_valid, axis=-1)

        # y = x * rstd
        T.TileOp.mul(y_fp32_valid, x_fp32_valid, rstd_bc_fp32_valid)

        # y = y * gamma
        # 这里参考 AddRmsNormBias 的写法，gamma_fp32 是 [COL]，通常可以和 [TM, COL] 做隐式 broadcast
        T.TileOp.mul(y_fp32_valid, y_fp32_valid, gamma_fp32)

        T.TileOp.cast(y_tile_valid, y_fp32_valid)
        T.TileOp.copy(y_gm, y_tile_valid)


@op_registry.register(OpType.RmsNorm, BackendType.ENG)
class EngRmsNorm(EngineeringOperator):
    """RmsNorm 算子的工程表示"""

    @property
    def operator_dsl(self):
        return rms_norm_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngRmsNorm.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 5:
            raise ValueError(f"[EngOp.{EngRmsNorm.op_name}]: inputs len must be 5")
        if len(output_shapes) != 2:
            raise ValueError(f"[EngOp.{EngRmsNorm.op_name}]: outputs len must be 2")

        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]

        if input_shapes[1] != [col]:
            raise ValueError(
                f"[EngOp.{EngRmsNorm.op_name}]: gamma shape {input_shapes[1]} is not compatible with input shape {input_shapes[0]}"
            )
        if input_shapes[2] != [1]:
            raise ValueError(
                f"[EngOp.{EngRmsNorm.op_name}]: d_inv shape {input_shapes[2]} must be [1]"
            )
        if input_shapes[3] != [1]:
            raise ValueError(
                f"[EngOp.{EngRmsNorm.op_name}]: eps shape {input_shapes[3]} must be [1]"
            )
        if input_shapes[4] != [1]:
            raise ValueError(
                f"[EngOp.{EngRmsNorm.op_name}]: one shape {input_shapes[4]} must be [1]"
            )

        if output_shapes[0] != input_shapes[0]:
            raise ValueError(
                f"[EngOp.{EngRmsNorm.op_name}]: y output shape {output_shapes[0]} must match input shape {input_shapes[0]}"
            )
        if output_shapes[1] != input_shapes[0][:-1] + [1]:
            raise ValueError(
                f"[EngOp.{EngRmsNorm.op_name}]: rstd output shape {output_shapes[1]} must be {input_shapes[0][:-1] + [1]}"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "rms_norm": [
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
            dtype_gamma_val = DType.from_str(
                input_dict.get("gamma_dtype", input_dict["input_dtype"])
            )
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
            dtype_rstd_val = DType.from_str(input_dict.get("rstd_dtype", "FLOAT"))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x_val = input_dtypes[0]
            dtype_gamma_val = input_dtypes[1]
            dtype_y_val = self.op_input.output_dtypes[0]
            dtype_rstd_val = self.op_input.output_dtypes[1]

        if col == 1536:
            tile_m = 8
        elif col == 128:
            tile_m = 95
        else:
            tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_gamma": dtype_gamma_val,
            "dtype_y": dtype_y_val,
            "dtype_rstd": dtype_rstd_val,
        }


if __name__ == "__main__":
    input_shapes = [
        [1, 20, 1024, 128],  # x
        [128],  # gamma
        [1],  # d_inv
        [1],  # eps
        [1],  # one
    ]
    output_shapes = [
        [1, 20, 1024, 128],  # y
        [1, 20, 1024, 1],  # rstd
    ]
    input_dtypes = [
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
    ]
    output_dtypes = [
        DType.FP16.name,
        DType.FP32.name,
    ]

    accelerator = "../../../core/config/arc_config/910B1/910B1.yaml"

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "accelerator": accelerator,
        "aiv_core_num": 48,
    }

    op_input_obj = EngRmsNorm.op_input_convert(op_input)
    res = EngRmsNorm(op_input_obj).run()

    res.print_format()
