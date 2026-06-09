# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

B, S, D, N, TM = T.define_symbol(5)
dtype_x, dtype_y = T.define_symbol(2)


def mhc_post_l0(
    branch_output: Tensor(shape=[B, S, D], dtype=dtype_x, mem_loc=MemLoc.GM),
    res_unused: Tensor(shape=[B, S, N, D], dtype=dtype_x, mem_loc=MemLoc.GM),
    h_post: Tensor(shape=[N], dtype=DType.FP32, mem_loc=MemLoc.GM),
    comb_unused: Tensor(shape=[B, S, N, N], dtype=DType.FP32, mem_loc=MemLoc.GM),
    output: Tensor(shape=[B, N, S, D], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    row_tiles = T.ceil(S / TM)

    x_tile = Tensor(shape=[TM, D], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[TM, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_fp32 = Tensor(shape=[TM, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, D], dtype=dtype_y, mem_loc=MemLoc.UB)
    weight = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    with T.Task(name="hc_post_stream", range=[B, N, row_tiles]) as ([b, n, i]):
        T.TileOp.copy(weight, h_post[n:n + 1])

        row_start = i * TM
        row_end = T.min((i + 1) * TM, S)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        x_fp32_valid = x_fp32[0:row_size, :]
        y_fp32_valid = y_fp32[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]

        T.TileOp.copy(x_tile_valid, branch_output[b, row_start:row_end, :])
        T.TileOp.cast(x_fp32_valid, x_tile_valid)
        T.TileOp.muls(y_fp32_valid, x_fp32_valid, weight)
        T.TileOp.cast(y_tile_valid, y_fp32_valid)
        T.TileOp.copy(output[b, n, row_start:row_end, :], y_tile_valid)


@op_registry.register(OpType.HcPost, BackendType.ENG)
class EngHcPost(EngineeringOperator):
    """Engineering DSL model for the mhc_post per-stream kernel path."""

    @property
    def operator_dsl(self):
        return mhc_post_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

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

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=self.op_input.param.tuning_candidates or None,
            task_index_config={
                "hc_post_stream": [
                    TaskIndexConfig(
                        index_name="b",
                        seq_num=0,
                        split_core_stride=-1,
                        enable_swizzle=False,
                    ),
                    TaskIndexConfig(
                        index_name="n",
                        seq_num=1,
                        split_core_stride=1,
                        enable_swizzle=False,
                    ),
                ]
            },
        )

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

    def run(self):
        result = super().run()
        if result is None:
            return result

        shape = self._dynamic_shape_assign()
        active_blocks = max(1, min(shape["B"] * shape["N"], self.op_input.aiv_core_num))
        if active_blocks == 1:
            return result

        for attr in (
            "latency",
            "aiv_time",
            "aiv_vec_time",
            "aiv_mte2_time",
            "aiv_mte3_time",
            "aiv_cycles",
        ):
            setattr(result, attr, getattr(result, attr) / active_blocks)
        return result
