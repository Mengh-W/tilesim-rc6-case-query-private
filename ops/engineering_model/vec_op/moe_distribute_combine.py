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


def moe_distribute_combine(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    bias: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    MoEDistributeCombine 算子 DSL 实现

    操作:
    - y = x * scale + bias

    输入:
        x: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        scale: [1] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        bias: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
    输出:
        y: [ROW, COL] 形状的输出张量，数据类型为 dtype_y，存储位置为 GM
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    scale_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    bias_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_scaled = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    shm_x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.SHM)
    shm_bias_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.SHM)
    shm_scale = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.SHM)
    shm_y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.SHM)

    with T.Task(name="moe_distribute_combine", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        bias_tile_valid = bias_tile[0:row_size, :]
        x_scaled_valid = x_scaled[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]
        shm_x_tile_valid = shm_x_tile[0:row_size, :]
        shm_bias_tile_valid = shm_bias_tile[0:row_size, :]
        shm_y_tile_valid = shm_y_tile[0:row_size, :]

        T.TileOp.copy(shm_x_tile_valid, x[row_start:row_end, :])
        T.TileOp.copy(shm_bias_tile_valid, bias[row_start:row_end, :])
        T.TileOp.copy(shm_scale, scale)

        T.TileOp.copy(x_tile_valid, shm_x_tile_valid)
        T.TileOp.copy(bias_tile_valid, shm_bias_tile_valid)
        T.TileOp.copy(scale_tile, shm_scale)

        T.TileOp.mul(x_scaled_valid, x_tile_valid, scale_tile)
        T.TileOp.add(y_tile_valid, x_scaled_valid, bias_tile_valid)
        T.TileOp.copy(shm_y_tile_valid, y_tile_valid)
        T.TileOp.copy(y[row_start:row_end, :], shm_y_tile_valid)


@op_registry.register(OpType.MoeDistributeCombineV2, BackendType.ENG)
class EngMoeDistributeCombine(EngineeringOperator):
    """MoeDistributeCombine 算子的工程表示"""

    @property
    def operator_dsl(self):
        return moe_distribute_combine

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngMoeDistributeCombine.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 3:
            raise ValueError(
                f"[EngOp.{EngMoeDistributeCombine.op_name}]: inputs len must be 3"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngMoeDistributeCombine.op_name}]: outputs len must be 1"
            )

        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]
        if input_shapes[1] != [1]:
            raise ValueError(
                f"[EngOp.{EngMoeDistributeCombine.op_name}]: scale shape must be [1]"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "moe_distribute_combine": [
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

        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [1], [32, 128]]
    output_shapes = [[32, 128]]
    input_dtypes = [DType.FP16.name, DType.FP16.name, DType.FP16.name]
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

    op_input_obj = EngMoeDistributeCombine.op_input_convert(op_input)
    res = EngMoeDistributeCombine(op_input_obj).run()

    res.print_format()
