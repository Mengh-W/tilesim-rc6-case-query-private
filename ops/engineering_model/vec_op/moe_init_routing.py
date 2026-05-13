# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

N, NUM_EXPERTS, dtype_x, dtype_y = T.define_symbol(4)


def moe_init_routing(
    expertIdx: Tensor(shape=[N], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[NUM_EXPERTS], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    MoEInitRouting 算子 DSL 实现

    功能: 统计每个expert处理的token数量
    输入: expertIdx [N] - 每个token分配的 expert ID
    输出: y [NUM_EXPERTS] - 每个expert处理的token数量
    """
    with T.Task(name="moe_init_routing", range=[NUM_EXPERTS]) as ([e_idx]):
        expertIdx_ub = Tensor(shape=[N], dtype=dtype_x, mem_loc=MemLoc.UB)
        T.TileOp.copy(expertIdx_ub, expertIdx)
        expert_id_scalar = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
        is_match_ub = Tensor(shape=[N], dtype=dtype_y, mem_loc=MemLoc.UB)
        count_ub = Tensor(shape=[1], dtype=dtype_y, mem_loc=MemLoc.UB)

        T.TileOp.copy(expert_id_scalar, expertIdx[e_idx : e_idx + 1])
        T.TileOp.equal(is_match_ub, expertIdx_ub, expert_id_scalar)
        T.TileOp.reduce_sum(count_ub, is_match_ub)
        T.TileOp.copy(y[e_idx : e_idx + 1], count_ub)


@op_registry.register(OpType.MoeInitRouting, BackendType.ENG)
class EngMoeInitRouting(EngineeringOperator):
    """MoeInitRouting 算子的工程表示"""

    @property
    def operator_dsl(self):
        return moe_init_routing

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"n", "num_experts", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngMoeInitRouting.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: inputs len must be 1"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: outputs len must be 1"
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
            n = int(input_dict["n"])
            num_experts = int(input_dict["num_experts"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            n = input_shapes[0][0]
            num_experts = self.op_input.output_shapes[0][0]
            dtype_x_val = input_dtypes[0]

        return {
            "N": n,
            "NUM_EXPERTS": num_experts,
            "dtype_x": dtype_x_val,
            "dtype_y": self.op_input.output_dtypes[0],
        }


if __name__ == "__main__":
    input_shapes = [[32]]
    output_shapes = [[8]]
    input_dtypes = [DType.INT32.name]
    output_dtypes = [DType.INT32.name]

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
