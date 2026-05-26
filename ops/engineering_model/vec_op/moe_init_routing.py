# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

ROW, COL, TM, NUM_EXPERTS, dtype_x, dtype_idx, dtype_y, dtype_rowidx = T.define_symbol(8)


def moe_init_routing(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    expertIdx: Tensor(shape=[ROW], dtype=dtype_idx, mem_loc=MemLoc.GM),
    expandedXOut: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
    expandedRowIdxOut: Tensor(shape=[ROW], dtype=dtype_rowidx, mem_loc=MemLoc.GM),
    expertTokensCountOrCumsumOut: Tensor(shape=[NUM_EXPERTS], dtype=dtype_idx, mem_loc=MemLoc.GM),
    expertTokensBeforeCapacityOut: Tensor(shape=[NUM_EXPERTS], dtype=dtype_idx, mem_loc=MemLoc.GM),
):
    """
    MoEInitRoutingV2 算子 DSL 实现（简化近似）

    近似逻辑：
    - expandedXOut ≈ x
    - expandedRowIdxOut ≈ expertIdx
    - expertTokensCountOrCumsumOut/expertTokensBeforeCapacityOut：使用 equal + reduce_sum 做近似统计
      （用 expertIdx[e_idx] 作为当前 expert id 的近似值）
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    expert_tile = Tensor(shape=[TM], dtype=dtype_idx, mem_loc=MemLoc.UB)
    row_idx_tile = Tensor(shape=[TM], dtype=dtype_rowidx, mem_loc=MemLoc.UB)
    expert_idx_ub = Tensor(shape=[ROW], dtype=dtype_idx, mem_loc=MemLoc.UB)
    is_match_ub = Tensor(shape=[ROW], dtype=dtype_idx, mem_loc=MemLoc.UB)
    count_ub = Tensor(shape=[NUM_EXPERTS], dtype=dtype_idx, mem_loc=MemLoc.UB)
    before_ub = Tensor(shape=[NUM_EXPERTS], dtype=dtype_idx, mem_loc=MemLoc.UB)

    with T.Task(name="moe_init_routing_expand", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]
        expert_tile_valid = expert_tile[0:row_size]
        row_idx_valid = row_idx_tile[0:row_size]

        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])
        T.TileOp.copy(y_tile_valid, x_tile_valid)
        T.TileOp.copy(expandedXOut[row_start:row_end, :], y_tile_valid)

        T.TileOp.copy(expert_tile_valid, expertIdx[row_start:row_end])
        T.TileOp.copy(row_idx_valid, expert_tile_valid)
        T.TileOp.copy(expandedRowIdxOut[row_start:row_end], row_idx_valid)

    with T.Task(name="moe_init_routing_count", range=[NUM_EXPERTS]) as ([e_idx]):
        expert_id_scalar = Tensor(shape=[1], dtype=dtype_idx, mem_loc=MemLoc.UB)
        count_scalar = Tensor(shape=[1], dtype=dtype_idx, mem_loc=MemLoc.UB)

        T.TileOp.copy(expert_idx_ub, expertIdx)
        T.TileOp.copy(expert_id_scalar, expertIdx[e_idx : e_idx + 1])
        T.TileOp.equal(is_match_ub, expert_idx_ub, expert_id_scalar)
        T.TileOp.reduce_sum(count_scalar, is_match_ub)
        T.TileOp.copy(count_ub[e_idx : e_idx + 1], count_scalar)

    with T.Task(name="moe_init_routing_writeback", range=[1]) as ([_]):
        T.TileOp.copy(before_ub, count_ub)
        T.TileOp.copy(expertTokensCountOrCumsumOut, count_ub)
        T.TileOp.copy(expertTokensBeforeCapacityOut, before_ub)


@op_registry.register(OpType.MoeInitRouting, BackendType.ENG)
class EngMoeInitRouting(EngineeringOperator):
    """MoeInitRoutingV2 算子的工程表示（简化近似）"""

    @property
    def operator_dsl(self):
        return moe_init_routing

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "num_experts", "input_dtype", "index_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngMoeInitRouting.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 2:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: inputs len must be 2"
            )
        if len(output_shapes) != 4:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: outputs len must be 4"
            )

        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]
        idx_shape = input_shapes[1]
        idx_row = idx_shape[0] if len(idx_shape) == 1 else math.prod(idx_shape[:-1])
        if idx_row != row:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expertIdx row {idx_row} must match x row {row}"
            )
        if output_shapes[0] != [row, col]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expandedXOut shape {output_shapes[0]} must be [{row}, {col}]"
            )
        if output_shapes[1] not in ([row], [row, 1]):
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expandedRowIdxOut shape {output_shapes[1]} must be [{row}] or [{row}, 1]"
            )
        if self.op_input.output_dtypes[0] != self.op_input.input_dtypes[0]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expandedXOut dtype must match x dtype"
            )
        if self.op_input.output_dtypes[1] != self.op_input.input_dtypes[1]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expandedRowIdxOut dtype must match expertIdx dtype"
            )
        if self.op_input.output_dtypes[2] != self.op_input.input_dtypes[1]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expertTokensCountOrCumsumOut dtype must match expertIdx dtype"
            )
        if self.op_input.output_dtypes[3] != self.op_input.input_dtypes[1]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expertTokensBeforeCapacityOut dtype must match expertIdx dtype"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "moe_init_routing": [
                    TaskIndexConfig(
                        index_name="e_idx",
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
            num_experts = int(input_dict["num_experts"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_idx_val = DType.from_str(input_dict["index_dtype"])
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            num_experts = self.op_input.output_shapes[2][0]
            dtype_x_val = input_dtypes[0]
            dtype_y_val = self.op_input.output_dtypes[0]
            dtype_idx_val = input_dtypes[1]

        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "NUM_EXPERTS": num_experts,
            "dtype_x": dtype_x_val,
            "dtype_idx": dtype_idx_val,
            "dtype_y": dtype_y_val,
            "dtype_rowidx": self.op_input.output_dtypes[1],
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [32]]
    output_shapes = [[32, 128], [32], [8], [8]]
    input_dtypes = [DType.FP16.name, DType.INT32.name]
    output_dtypes = [DType.FP16.name, DType.INT32.name, DType.INT32.name, DType.INT32.name]

    accelerator = "../../../core/config/arc_config/910B1/910B1.yaml"

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "accelerator": accelerator,
        "aiv_core_num": 48,
    }

    op_input_obj = EngMoeInitRouting.op_input_convert(op_input)
    res = EngMoeInitRouting(op_input_obj).run()

    res.print_format()
