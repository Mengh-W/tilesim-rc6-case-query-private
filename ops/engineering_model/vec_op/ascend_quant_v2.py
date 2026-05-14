# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)


def ascend_quant_v2(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    offset: Tensor(shape=[COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    AscendQuantV2 算子 DSL 实现

    y = quantize(x, scale, offset)

    输入:
        x: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        scale: [COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        offset: [COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
    输出:
        y: [ROW, COL] 形状的输出张量，数据类型为 dtype_y，存储位置为 GM
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    scale_tile = Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    offset_tile = Tensor(shape=[COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_scaled = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_bias = Tensor(shape=[TM, COL], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_int32 = Tensor(shape=[TM, COL], dtype=DType.INT32, mem_loc=MemLoc.UB)
    x_fp16 = Tensor(shape=[TM, COL], dtype=DType.FP16, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)

    with T.Task(name="ascend_quant_v2", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        x_fp32_valid = x_fp32[0:row_size, :]
        x_scaled_valid = x_scaled[0:row_size, :]
        x_bias_valid = x_bias[0:row_size, :]
        x_int32_valid = x_int32[0:row_size, :]
        x_fp16_valid = x_fp16[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]

        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])
        T.TileOp.copy(scale_tile, scale)
        T.TileOp.copy(offset_tile, offset)

        T.TileOp.cast(x_fp32_valid, x_tile_valid)
        T.TileOp.mul(x_scaled_valid, x_fp32_valid, scale_tile)
        T.TileOp.add(x_bias_valid, x_scaled_valid, offset_tile)
        T.TileOp.cast(x_int32_valid, x_bias_valid)
        T.TileOp.cast(x_fp16_valid, x_int32_valid)
        T.TileOp.cast(y_tile_valid, x_fp16_valid)
        T.TileOp.copy(y[row_start:row_end, :], y_tile_valid)


@op_registry.register(OpType.AscendQuantV2, BackendType.ENG)
class EngAscendQuantV2(EngineeringOperator):
    """AscendQuantV2 算子的工程表示"""

    @property
    def operator_dsl(self):
        return ascend_quant_v2

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngAscendQuantV2.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 3:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: inputs len must be 3"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: outputs len must be 1"
            )

        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]
        if col != input_shapes[1][0]:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: scale shape {input_shapes[1]} is not compatible with input shape {input_shapes[0]}"
            )
        if col != input_shapes[2][0]:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: offset shape {input_shapes[2]} is not compatible with input shape {input_shapes[0]}"
            )
        if self.op_input.input_dtypes[1] != DType.FP32:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: scale dtype must be FP32"
            )
        if self.op_input.input_dtypes[2] != DType.FP32:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: offset dtype must be FP32"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "ascend_quant_v2": [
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
            dtype_y_val = self.op_input.output_dtypes[0]
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            output_dtypes = self.op_input.output_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x_val = input_dtypes[0]
            dtype_y_val = output_dtypes[0]

        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [128], [128]]
    output_shapes = [[32, 128]]
    input_dtypes = [DType.FP16.name, DType.FP32.name, DType.FP32.name]
    output_dtypes = [DType.INT8.name]

    accelerator = "../../../core/config/arc_config/910B1/910B1.yaml"

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "accelerator": accelerator,
        "aiv_core_num": 48,
    }

    op_input_obj = EngAscendQuantV2.op_input_convert(op_input)
    res = EngAscendQuantV2(op_input_obj).run()

    res.print_format()
