# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)


def abs_l0(
        x: Tensor(shape=(ROW, COL), dtype=dtype_x, mem_loc=MemLoc.GM),
        y: Tensor(shape=(ROW, COL), dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    Abs 算子 DSL 实现
    
    y = abs(x)
    
    输入:
        x: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
    输出:
        y: [ROW, COL] 形状的输出张量，数据类型为 dtype_y，存储位置为 GM
    """
    row_tiles = T.ceil(ROW / TM)
    
    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    
    with T.Task(name="abs", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start
        
        x_tile_valid = x_tile[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]
        
        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])
        T.TileOp.abs(y_tile_valid, x_tile_valid)
        T.TileOp.copy(y[row_start:row_end, :], y_tile_valid)
        
        
@op_registry.register(OpType.ABS, BackendType.ENG)
class EngAbs(EngineeringOperator):
    """Abs 算子的工程表示"""
    
    @property
    def operator_dsl(self):
        return abs_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM
    
    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_output.output_shapes
        
        if len(input_shapes) != 1:
            raise ValueError(f"[EngOp.{EngAbs.op_name}]: inputs len must be 1")
        if len(output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngAbs.op_name}]: outputs len must be 1")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(f"[EngOp.{EngAbs.op_name}]: input shape {input_shapes[0]} must match output shape {output_shapes[0]}")
        
    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_type=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "abs": [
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
        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        
        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]
        dtype_x_val = input_dtypes[0]
        dtype_y_val = self.op_output.output_dtypes[0]
        
        tile_m = max(1, 13000 // col)
        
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
    input_dtypes = [DType.FLOAT16.name]
    output_dtypes = [DType.FLOAT16.name]
    
    accelerator = "../../../core/config/arc_config/910B1/910B1.yaml"
    
    op_input = {
        'input_shapes': input_shapes,
        'output_shapes': output_shapes,
        'input_dtypes': input_dtypes,
        'output_dtypes': output_dtypes,
        'accelerator': accelerator,
        'aiv_core_num': 48
    }
    
    op_input_obj = EngAbs.op_input_convert(op_input)
    res = EngAbs(op_input_obj).run()
    
    res.print_format()