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
dtype_x, dtype_gamma, dtype_beta, dtype_y, dtype_mean, dtype_rstd = T.define_symbol(6)


def layer_norm_v3_l0(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.GM),
    beta: Tensor(shape=[COL], dtype=dtype_beta, mem_loc=MemLoc.GM),
    d_inv: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    eps: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    one: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
    mean_out: Tensor(shape=[ROW, 1], dtype=dtype_mean, mem_loc=MemLoc.GM),
    rstd_out: Tensor(shape=[ROW, 1], dtype=dtype_rstd, mem_loc=MemLoc.GM),
):
    """
    LayerNormV3 算子 DSL 实现

    mean = reduce_sum(x, axis=-1) * d_inv
    x_centered = x - mean
    var = reduce_sum(x_centered * x_centered, axis=-1) * d_inv
    rstd = 1 / sqrt(var + eps)
    y = x_centered * rstd * gamma + beta

    输入:
        x:     [ROW, COL]
        gamma: [COL]
        beta:  [COL]
        d_inv: [1], 通常是 1.0 / COL
        eps:   [1]
        one:   [1], 值为 1.0

    输出:
        y:        [ROW, COL]
        mean_out: [ROW, 1]
        rstd_out: [ROW, 1]
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    gamma_tile = Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.UB)
    beta_tile = Tensor(shape=[COL], dtype=dtype_beta, mem_loc=MemLoc.UB)
    d_inv_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    eps_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    one_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)

    x_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    gamma_fp32 = Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    beta_fp32 = Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    d_inv_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    eps_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    one_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    mean_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    mean_bc_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    x_centered_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_square_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    var_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sqrt_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd_bc_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    y_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    mean_tile = Tensor(shape=[TM, 1], dtype=dtype_mean, mem_loc=MemLoc.UB)
    rstd_tile = Tensor(shape=[TM, 1], dtype=dtype_rstd, mem_loc=MemLoc.UB)

    with T.Task(name="layer_norm_v3", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        x_fp32_valid = x_fp32[0:row_size, :]

        mean_fp32_valid = mean_fp32[0:row_size, :]
        mean_bc_fp32_valid = mean_bc_fp32[0:row_size, :]

        x_centered_fp32_valid = x_centered_fp32[0:row_size, :]
        x_square_fp32_valid = x_square_fp32[0:row_size, :]

        var_fp32_valid = var_fp32[0:row_size, :]
        sqrt_fp32_valid = sqrt_fp32[0:row_size, :]
        rstd_fp32_valid = rstd_fp32[0:row_size, :]
        rstd_bc_fp32_valid = rstd_bc_fp32[0:row_size, :]

        y_fp32_valid = y_fp32[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]
        mean_tile_valid = mean_tile[0:row_size, :]
        rstd_tile_valid = rstd_tile[0:row_size, :]

        y_gm = y[row_start:row_end, :]
        mean_gm = mean_out[row_start:row_end, :]
        rstd_gm = rstd_out[row_start:row_end, :]

        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])
        T.TileOp.copy(gamma_tile, gamma)
        T.TileOp.copy(beta_tile, beta)
        T.TileOp.copy(d_inv_tile, d_inv)
        T.TileOp.copy(eps_tile, eps)
        T.TileOp.copy(one_tile, one)

        T.TileOp.cast(x_fp32_valid, x_tile_valid)
        T.TileOp.cast(gamma_fp32, gamma_tile)
        T.TileOp.cast(beta_fp32, beta_tile)
        T.TileOp.cast(d_inv_fp32, d_inv_tile)
        T.TileOp.cast(eps_fp32, eps_tile)
        T.TileOp.cast(one_fp32, one_tile)

        # mean = reduce_sum(x, axis=-1) * d_inv
        T.TileOp.reduce_sum(mean_fp32_valid, x_fp32_valid, axis=-1)
        T.TileOp.muls(mean_fp32_valid, mean_fp32_valid, d_inv_fp32)

        # mean_out = mean
        T.TileOp.cast(mean_tile_valid, mean_fp32_valid)
        T.TileOp.copy(mean_gm, mean_tile_valid)

        # mean broadcast: [TM, 1] -> [TM, COL]
        T.TileOp.broadcast(mean_bc_fp32_valid, mean_fp32_valid, axis=-1)

        # x_centered = x - mean
        T.TileOp.sub(x_centered_fp32_valid, x_fp32_valid, mean_bc_fp32_valid)

        # x_square = x_centered * x_centered
        T.TileOp.mul(x_square_fp32_valid, x_centered_fp32_valid, x_centered_fp32_valid)

        # var = reduce_sum(x_square, axis=-1) * d_inv
        T.TileOp.reduce_sum(var_fp32_valid, x_square_fp32_valid, axis=-1)
        T.TileOp.muls(var_fp32_valid, var_fp32_valid, d_inv_fp32)

        # var_eps = var + eps
        T.TileOp.add(var_fp32_valid, var_fp32_valid, eps_fp32)

        # sqrt = sqrt(var + eps)
        T.TileOp.sqrt(sqrt_fp32_valid, var_fp32_valid)

        # rstd = 1 / sqrt(var + eps)
        T.TileOp.div(rstd_fp32_valid, one_fp32, sqrt_fp32_valid)

        # rstd_out = rstd
        T.TileOp.cast(rstd_tile_valid, rstd_fp32_valid)
        T.TileOp.copy(rstd_gm, rstd_tile_valid)

        # rstd broadcast: [TM, 1] -> [TM, COL]
        T.TileOp.broadcast(rstd_bc_fp32_valid, rstd_fp32_valid, axis=-1)

        # y = x_centered * rstd
        T.TileOp.mul(y_fp32_valid, x_centered_fp32_valid, rstd_bc_fp32_valid)

        # y = y * gamma
        # 这里假设 TileOp.mul 支持 [TM, COL] 和 [COL] 的隐式 broadcast
        T.TileOp.mul(y_fp32_valid, y_fp32_valid, gamma_fp32)

        # y = y + beta
        # 这里假设 TileOp.add 支持 [TM, COL] 和 [COL] 的隐式 broadcast
        T.TileOp.add(y_fp32_valid, y_fp32_valid, beta_fp32)

        T.TileOp.cast(y_tile_valid, y_fp32_valid)
        T.TileOp.copy(y_gm, y_tile_valid)


@op_registry.register(OpType.LayerNorm, BackendType.ENG)
class EngLayerNormV3(EngineeringOperator):
    """LayerNormV3 算子的工程表示"""

    @property
    def operator_dsl(self):
        return layer_norm_v3_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngLayerNormV3.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 6:
            raise ValueError(f"[EngOp.{EngLayerNormV3.op_name}]: inputs len must be 6")
        if len(output_shapes) != 3:
            raise ValueError(f"[EngOp.{EngLayerNormV3.op_name}]: outputs len must be 3")

        col = input_shapes[0][-1]

        if input_shapes[1] != [col]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: gamma shape {input_shapes[1]} is not compatible with input shape {input_shapes[0]}"
            )
        if input_shapes[2] != [col]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: beta shape {input_shapes[2]} is not compatible with input shape {input_shapes[0]}"
            )
        if input_shapes[3] != [1]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: d_inv shape {input_shapes[3]} must be [1]"
            )
        if input_shapes[4] != [1]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: eps shape {input_shapes[4]} must be [1]"
            )
        if input_shapes[5] != [1]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: one shape {input_shapes[5]} must be [1]"
            )

        if output_shapes[0] != input_shapes[0]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: y output shape {output_shapes[0]} must match input shape {input_shapes[0]}"
            )

        expect_stat_shape = input_shapes[0][:-1] + [1]

        if output_shapes[1] != expect_stat_shape:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: mean output shape {output_shapes[1]} must be {expect_stat_shape}"
            )
        if output_shapes[2] != expect_stat_shape:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: rstd output shape {output_shapes[2]} must be {expect_stat_shape}"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "layer_norm_v3": [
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
            dtype_beta_val = DType.from_str(
                input_dict.get("beta_dtype", input_dict["input_dtype"])
            )
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
            dtype_mean_val = DType.from_str(input_dict.get("mean_dtype", "FLOAT"))
            dtype_rstd_val = DType.from_str(input_dict.get("rstd_dtype", "FLOAT"))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]

            dtype_x_val = input_dtypes[0]
            dtype_gamma_val = input_dtypes[1]
            dtype_beta_val = input_dtypes[2]
            dtype_y_val = self.op_input.output_dtypes[0]
            dtype_mean_val = self.op_input.output_dtypes[1]
            dtype_rstd_val = self.op_input.output_dtypes[2]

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
            "dtype_beta": dtype_beta_val,
            "dtype_y": dtype_y_val,
            "dtype_mean": dtype_mean_val,
            "dtype_rstd": dtype_rstd_val,
        }


if __name__ == "__main__":
    input_shapes = [
        [1, 20, 1024, 128],  # x
        [128],  # gamma
        [128],  # beta
        [1],  # d_inv
        [1],  # eps
        [1],  # one
    ]
    output_shapes = [
        [1, 20, 1024, 128],  # y
        [1, 20, 1024, 1],  # mean
        [1, 20, 1024, 1],  # rstd
    ]

    input_dtypes = [
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
    ]
    output_dtypes = [
        DType.FP16.name,
        DType.FP32.name,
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

    op_input_obj = EngLayerNormV3.op_input_convert(op_input)
    res = EngLayerNormV3(op_input_obj).run()

    res.print_format()
