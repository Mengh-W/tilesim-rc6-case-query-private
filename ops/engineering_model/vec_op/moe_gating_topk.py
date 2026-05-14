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


def moe_gating_topk(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    MoEGatingTopK 算子 DSL 实现

    操作:
    - sigmoid(x) = 1 / (1 + exp(-x))
    - 近似 TopK：在 sigmoid 结果上叠加若干 max/min/mul 运算模拟计算量

    输入:
        x: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
    输出:
        y: [ROW, COL] 形状的输出张量，数据类型为 dtype_y，存储位置为 GM
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    neg_x = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    exp_neg_x = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    one_tensor = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    one_plus_exp = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    topk_tmp1 = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    topk_tmp2 = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)

    with T.Task(name="moe_gating_topk", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        neg_x_valid = neg_x[0:row_size, :]
        exp_neg_x_valid = exp_neg_x[0:row_size, :]
        one_tensor_valid = one_tensor[0:row_size, :]
        one_plus_exp_valid = one_plus_exp[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]

        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])

        T.TileOp.sub(neg_x_valid, one_tensor_valid, x_tile_valid)
        T.TileOp.exp(exp_neg_x_valid, neg_x_valid)
        T.TileOp.add(one_plus_exp_valid, exp_neg_x_valid, one_tensor_valid)
        T.TileOp.div(y_tile_valid, one_tensor_valid, one_plus_exp_valid)

        for _ in range(2):
            T.TileOp.mul(topk_tmp1, y_tile_valid, y_tile_valid)
            T.TileOp.max(topk_tmp2, topk_tmp1, y_tile_valid)
            T.TileOp.min(topk_tmp1, topk_tmp2, y_tile_valid)
            T.TileOp.mul(y_tile_valid, topk_tmp1, y_tile_valid)
        T.TileOp.copy(y[row_start:row_end, :], y_tile_valid)


@op_registry.register(OpType.MoeGatingTopK, BackendType.ENG)
class EngMoeGatingTopK(EngineeringOperator):
    """MoeGatingTopK 算子的工程表示"""

    @property
    def operator_dsl(self):
        return moe_gating_topk

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngMoeGatingTopK.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngMoeGatingTopK.op_name}]: inputs len must be 1"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngMoeGatingTopK.op_name}]: outputs len must be 1"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "moe_gating_topk": [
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
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x_val = input_dtypes[0]

        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": self.op_input.output_dtypes[0],
        }


if __name__ == "__main__":
    input_shapes = [[32, 128]]
    output_shapes = [[32, 128]]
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

    op_input_obj = EngMoeGatingTopK.op_input_convert(op_input)
    res = EngMoeGatingTopK(op_input_obj).run()

    res.print_format()
