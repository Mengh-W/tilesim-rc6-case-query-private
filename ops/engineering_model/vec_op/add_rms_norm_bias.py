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
dtype_x, dtype_gamma, dtype_eps, dtype_rstd = T.define_symbol(4)


def add_rms_norm_bias_l0(
    x1: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    x2: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    bias: Tensor(shape=[COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    d_inv: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.GM),
    y_out: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    rstd_out: Tensor(shape=[ROW, 1], dtype=dtype_rstd, mem_loc=MemLoc.GM),
):
    """
    AddRMSNormBias 算子 DSL 实现
    
    完整的归一化公式:
    y_out = (x1 + x2 + bias) * gamma / sqrt(var + eps)
    rstd_out = 1 / sqrt(var + eps)
    
    输入:
        x1: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        x2: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        bias: [COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        d_inv: [COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        gamma: [COL] 形状的输入张量，数据类型为 dtype_gamma，存储位置为 GM
    输出:
        y_out: [ROW, COL] 形状的输出张量，数据类型为 dtype_x，存储位置为 GM
        rstd_out: [COL] 形状的输出张量，数据类型为 dtype_rstd，存储位置为 GM
    """
    row_tiles = T.ceil(ROW / TM)
    
    x1_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x2_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x1_tile_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x2_tile_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    bias_tile = Tensor(shape=[COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    bias_tile_fp32 = Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    d_inv_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    d_inv_tile_fp32 = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    gamma_tile = Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.UB)
    gamma_tile_fp32 = Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_add_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_add = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_square_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    reduce_n_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    broadcast_n_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    rstd_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rstd = Tensor(shape=[TM, 1], dtype=dtype_rstd, mem_loc=MemLoc.UB)
    
    with T.Task(name="add_rms_norm_bias", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start
        
        x1_tile_valid = x1_tile[0:row_size, :]
        x2_tile_valid = x2_tile[0:row_size, :]
        x1_tile_fp32_valid = x1_tile_fp32[0:row_size, :]
        x2_tile_fp32_valid = x2_tile_fp32[0:row_size, :]
        x_add_fp32_valid = x_add_fp32[0:row_size, :]
        x_add_valid = x_add[0:row_size, :]
        x_square_fp32_valid = x_square_fp32[0:row_size, :]
        reduce_n_fp32_valid = reduce_n_fp32[0:row_size, :]
        broadcast_n_fp32_valid = broadcast_n_fp32[0:row_size, :]
        y_fp32_valid = y_fp32[0:row_size, :]
        y_valid = y[0:row_size, :]
        rstd_fp32_valid = rstd_fp32[0:row_size, :]
        rstd_valid = rstd[0:row_size, :]
        
        y_tile = y_out[row_start:row_end, :]
        rstd_tile = rstd_out[row_start:row_end, :]
        
        T.TileOp.copy(x1_tile_valid, x1[row_start:row_end, :])
        T.TileOp.copy(x2_tile_valid, x2[row_start:row_end, :])
        T.TileOp.copy(bias_tile, bias)
        T.TileOp.copy(d_inv_tile, d_inv)
        T.TileOp.copy(gamma_tile, gamma)
        
        T.TileOp.cast(x1_tile_fp32_valid, x1_tile_valid)
        T.TileOp.cast(x2_tile_fp32_valid, x2_tile_valid)
        T.TileOp.cast(bias_tile_fp32, bias_tile)
        T.TileOp.cast(d_inv_tile_fp32, d_inv_tile)
        T.TileOp.cast(gamma_tile_fp32, gamma_tile)
        
        T.TileOp.add(x_add_fp32_valid, x1_tile_fp32_valid, x2_tile_fp32_valid)
        T.TileOp.broadcast(bias_tile_fp32, bias_tile_fp32, axis=-1)
        T.TileOp.add(x_add_fp32_valid, x_add_fp32_valid, bias_tile_fp32)
        T.TileOp.cast(x_add_valid, x_add_fp32_valid)
        
        T.TileOp.mul(x_square_fp32_valid, x_add_fp32_valid, x_add_fp32_valid)
        T.TileOp.reduce_sum(reduce_n_fp32_valid, x_square_fp32_valid, axis=-1)
        T.TileOp.muls(reduce_n_fp32_valid, reduce_n_fp32_valid, d_inv_tile_fp32)
        
        T.TileOp.sqrt(rstd_fp32_valid, reduce_n_fp32_valid)
        T.TileOp.cast(rstd_valid, rstd_fp32_valid)
        T.TileOp.copy(rstd_tile, rstd_valid)
        
        T.TileOp.div(reduce_n_fp32_valid, d_inv_tile_fp32, reduce_n_fp32_valid)
        T.TileOp.broadcast(broadcast_n_fp32_valid, reduce_n_fp32_valid, axis=-1)
        
        T.TileOp.mul(x_square_fp32_valid, broadcast_n_fp32_valid, x_add_fp32_valid)
        T.TileOp.mul(y_fp32_valid, x_square_fp32_valid, gamma_tile_fp32)
        T.TileOp.cast(y_valid, y_fp32_valid)
        T.TileOp.copy(y_tile, y_valid)
        
        
@op_registry.register(OpType.AddRmsNormBias, BackendType.ENG)
class EngAddRmsNormBias(EngineeringOperator):
    """AddRmsNormBias 算子的工程表示"""

    @property
    def operator_dsl(self):
        return add_rms_norm_bias_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngAddRmsNormBias.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 5:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: inputs len must be 5"
            )
        if len(output_shapes) != 2:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: outputs len must be 2"
            )

        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]
        if input_shapes[0][:-1] != input_shapes[1][:-1] or input_shapes[0][-1] != input_shapes[1][-1]:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: input shapes {input_shapes[0]} and {input_shapes[1]} must have the same shape"
            )
        if col != input_shapes[2][0]:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: bias shape {input_shapes[2]} is not compatible with input shape {input_shapes[0]}"
            )
        if col != input_shapes[4][0]:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: gamma shape {input_shapes[4]} is not compatible with input shape {input_shapes[0]}"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "add_rms_norm_bias": [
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
            dtype_x = DType.from_str(input_dict["input_dtype"])
            dtype_gamma = DType.from_str(input_dict.get("gamma_dtype", input_dict["input_dtype"]))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x = input_dtypes[0]
            dtype_gamma = input_dtypes[4]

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
            "dtype_x": dtype_x,
            "dtype_gamma": dtype_gamma,
            "dtype_eps": DType.FP32,
            "dtype_rstd": DType.FP32
        }


if __name__ == "__main__":
    input_shapes = [[1, 20, 1024, 128], [1, 20, 1024, 128], [128], [1], [128]]
    output_shapes = [[1, 20, 1024, 128], [1, 20, 1024, 1]]
    input_dtypes = ["FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT"]
    output_dtypes = ["FLOAT", "FLOAT"]

    accelerator = "../../../core/config/arc_config/910B1/910B1.yaml"

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "accelerator": accelerator,
        "aiv_core_num": 48,
    }

    op_input_obj = EngAddRmsNormBias.op_input_convert(op_input)
    res = EngAddRmsNormBias(op_input_obj).run()

    res.print_format()
