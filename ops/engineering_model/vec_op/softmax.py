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


def softmax_l0(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    Softmax 算子 DSL 实现

    max_val = reduce_max(x, axis=-1)
    x_shift = x - max_val
    exp_val = exp(x_shift)
    sum_val = reduce_sum(exp_val, axis=-1)
    y = exp_val / sum_val

    输入:
        x: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
    输出:
        y: [ROW, COL] 形状的输出张量，数据类型为 dtype_y，存储位置为 GM
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)

    x_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    max_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    max_bc_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    x_shift_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    exp_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    sum_fp32 = Tensor(shape=[TM, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sum_bc_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)

    y_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)

    with T.Task(name="softmax", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        x_fp32_valid = x_fp32[0:row_size, :]

        max_fp32_valid = max_fp32[0:row_size, :]
        max_bc_fp32_valid = max_bc_fp32[0:row_size, :]

        x_shift_fp32_valid = x_shift_fp32[0:row_size, :]
        exp_fp32_valid = exp_fp32[0:row_size, :]

        sum_fp32_valid = sum_fp32[0:row_size, :]
        sum_bc_fp32_valid = sum_bc_fp32[0:row_size, :]

        y_fp32_valid = y_fp32[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]

        y_gm = y[row_start:row_end, :]

        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])
        T.TileOp.cast(x_fp32_valid, x_tile_valid)

        # max_val = reduce_max(x, axis=-1)
        T.TileOp.reduce_max(max_fp32_valid, x_fp32_valid, axis=-1)

        # broadcast max_val: [TM, 1] -> [TM, COL]
        T.TileOp.broadcast(max_bc_fp32_valid, max_fp32_valid, axis=-1)

        # x_shift = x - max_val
        T.TileOp.sub(x_shift_fp32_valid, x_fp32_valid, max_bc_fp32_valid)

        # exp_val = exp(x_shift)
        T.TileOp.exp(exp_fp32_valid, x_shift_fp32_valid)

        # sum_val = reduce_sum(exp_val, axis=-1)
        T.TileOp.reduce_sum(sum_fp32_valid, exp_fp32_valid, axis=-1)

        # broadcast sum_val: [TM, 1] -> [TM, COL]
        T.TileOp.broadcast(sum_bc_fp32_valid, sum_fp32_valid, axis=-1)

        # y = exp_val / sum_val
        T.TileOp.div(y_fp32_valid, exp_fp32_valid, sum_bc_fp32_valid)

        T.TileOp.cast(y_tile_valid, y_fp32_valid)
        T.TileOp.copy(y_gm, y_tile_valid)


@op_registry.register(OpType.Softmax, BackendType.ENG)
class EngSoftmax(EngineeringOperator):
    """Softmax 算子的工程表示"""

    @property
    def operator_dsl(self):
        return softmax_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngSoftmax.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 1:
            raise ValueError(f"[EngOp.{EngSoftmax.op_name}]: inputs len must be 1")
        if len(output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngSoftmax.op_name}]: outputs len must be 1")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                f"[EngOp.{EngSoftmax.op_name}]: input shape {input_shapes[0]} must match output shape {output_shapes[0]}"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "softmax": [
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

        # Softmax 中间 buffer 较多，而且全部用 FP32，tile_m 不宜太大
        if col == 1536:
            tile_m = 8
        elif col == 128:
            tile_m = 95
        else:
            tile_m = max(1, 8000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [[2048, 1024]]
    output_shapes = [[2048, 1024]]
    input_dtypes = [DType.FP16.name]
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

    op_input_obj = EngSoftmax.op_input_convert(op_input)
    res = EngSoftmax(op_input_obj).run()

    res.print_format()
