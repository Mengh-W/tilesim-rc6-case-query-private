# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from __future__ import annotations

from typing import Any

from core.common.entity import DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.hc_post.a2a3.dsl import hc_post_l0


@op_registry.register(OpType.HcPost, BackendType.ENG)
class EngHcPost(EngineeringOperator):
    """Engineering DSL model for the mhc_post per-stream kernel path."""

    operator_dsl = hc_post_l0

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"batch", "seq_len", "dim", "num_streams", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngHcPost.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) not in (2, 4):
            raise ValueError(f"[EngOp.{EngHcPost.op_name}]: inputs len must be 2 or 4")
        if len(output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngHcPost.op_name}]: outputs len must be 1")
        if len(input_shapes[0]) != 3:
            raise ValueError(f"[EngOp.{EngHcPost.op_name}]: branch_output must be [B, S, D]")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            batch = int(input_dict["batch"])
            seq_len = int(input_dict["seq_len"])
            dim = int(input_dict["dim"])
            num_streams = int(input_dict["num_streams"])
            input_dtype = DType.from_str(input_dict["input_dtype"])
            output_dtype = DType.from_str(input_dict.get("output_dtype", input_dict["input_dtype"]))
        else:
            input_shapes = self.op_input.input_shapes
            output_shapes = self.op_input.output_shapes
            batch, seq_len, dim = input_shapes[0]
            if len(output_shapes[0]) == 4:
                if output_shapes[0][1] == seq_len:
                    num_streams = output_shapes[0][2]
                else:
                    num_streams = output_shapes[0][1]
            elif len(input_shapes) >= 3 and len(input_shapes[2]) >= 1:
                num_streams = input_shapes[2][-1]
            else:
                raise ValueError(f"[EngOp.{EngHcPost.op_name}]: cannot infer num_streams")
            input_dtype = self.op_input.input_dtypes[0]
            output_dtype = self.op_input.output_dtypes[0]

        # Model the AscendC tile loop as one double-buffered streaming segment.
        tile_rows = seq_len

        return {
            "B": batch,
            "S": seq_len,
            "D": dim,
            "N": num_streams,
            "TM": tile_rows,
            "dtype_x": input_dtype,
            "dtype_y": output_dtype,
        }
