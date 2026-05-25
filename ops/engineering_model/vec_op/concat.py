# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from pyparsing import col

from pyparsing import col

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

ROW, D1, D2, TM, dtype_x, dtype_y = T.define_symbol(6)


def concat_l0(
    x1: Tensor(shape=[ROW, D1], dtype=dtype_x, mem_loc=MemLoc.GM),
    x2: Tensor(shape=[ROW, D2], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, D1 + D2], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    Concat 算子 DSL 实现

    输入:
        x1: [ROW, D1] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        x2: [ROW, D2] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
    输出:
        y: [ROW, D1 + D2] 形状的输出张量，数据类型为 dtype_y，存储位置为 GM
    """
    row_tiles = T.ceil(ROW / TM)

    x1_tile = Tensor(shape=[TM, D1], dtype=dtype_x, mem_loc=MemLoc.UB)
    x2_tile = Tensor(shape=[TM, D2], dtype=dtype_x, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, D1 + D2], dtype=dtype_y, mem_loc=MemLoc.UB)

    with T.Task(name="concat", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x1_tile_valid = x1_tile[0:row_size, :]
        x2_tile_valid = x2_tile[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]

        T.TileOp.copy(x1_tile_valid, x1[row_start:row_end, :])
        T.TileOp.copy(x2_tile_valid, x2[row_start:row_end, :])

        T.TileOp.copy(y_tile_valid, x1_tile_valid)
        T.TileOp.copy(y_tile_valid[0:row_size, D1 : D1 + D2], x2_tile_valid)

        T.TileOp.copy(y[row_start:row_end, :], y_tile_valid)


@op_registry.register(OpType.Concat, BackendType.ENG)
class EngConcat(EngineeringOperator):
    """Concat 算子的工程表示"""

    @property
    def operator_dsl(self):
        return concat_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "d1", "d2", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngConcat.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 2:
            raise ValueError(f"[EngOp.{EngConcat.op_name}]: inputs len must be 2")
        if len(output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngConcat.op_name}]: outputs len must be 1")

        row1 = math.prod(input_shapes[0][:-1])
        row2 = math.prod(input_shapes[1][:-1])
        d1 = input_shapes[0][-1]
        d2 = input_shapes[1][-1]
        out_row = math.prod(output_shapes[0][:-1])

        if row1 != row2:
            raise ValueError(
                f"[EngOp.{EngConcat.op_name}]: input rows must be the same"
            )
        if row1 != out_row or d1 + d2 != output_shapes[0][-1]:
            raise ValueError(
                f"[EngOp.{EngConcat.op_name}]: output row must match input rows"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "concat": [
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
            row = int(self.op_input.input_dict["row"])
            d1 = int(self.op_input.input_dict["d1"])
            d2 = int(self.op_input.input_dict["d2"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            d1 = input_shapes[0][-1]
            d2 = input_shapes[1][-1]
            dtype_x_val = input_dtypes[0]

        col = d1 + d2
        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "D1": d1,
            "D2": d2,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [32, 256]]
    output_shapes = [[32, 384]]
    input_dtypes = [DType.FP16.name, DType.FP16.name]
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

    op_input_obj = EngConcat.op_input_convert(op_input)
    res = EngConcat(op_input_obj).run()

    res.print_format()
