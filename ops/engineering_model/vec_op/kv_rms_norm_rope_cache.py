# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

ROW, COL, MAX_POS, TM = T.define_symbol(4)
dtype_x, dtype_gamma, dtype_y = T.define_symbol(3)


def kv_rms_norm_rope_cache(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    d_inv: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.GM),
    cos_table: Tensor(shape=[MAX_POS, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    sin_table: Tensor(shape=[MAX_POS, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    KV_RMSNormRoPECache 算子 DSL 实现

    操作:
    - RMSNorm：y = (x * gamma) / sqrt(reduce_sum(x^2) * d_inv + eps)
    - RoPE：将 cos_table 和 sin_table 应用于 x 的前 MAX_POS 行

    输入:
        x: [ROW, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        d_inv: [1] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        gamma: [COL] 形状的输入张量，数据类型为 dtype_gamma，存储位置为 GM
        cos_table: [MAX_POS, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
        sin_table: [MAX_POS, COL] 形状的输入张量，数据类型为 dtype_x，存储位置为 GM
    输出:
        y: [ROW, COL] 形状的输出张量，数据类型为 dtype_y，存储位置为 GM
    """
    row_tiles = T.ceil(ROW / TM)

    x_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    d_inv_tile = Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.UB)
    gamma_tile = Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.UB)
    cos_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    sin_tile = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_sq = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    sum_sq = Tensor(shape=[TM, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    mean_sq = Tensor(shape=[TM, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    sqrt_mean_sq = Tensor(shape=[TM, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    normalized = Tensor(shape=[TM, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_mul_cos = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    x_mul_sin = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)
    y_tile = Tensor(shape=[TM, COL], dtype=dtype_y, mem_loc=MemLoc.UB)

    with T.Task(name="kv_rms_norm_rope_cache", range=[row_tiles]) as ([i]):
        row_start = i * TM
        row_end = T.min((i + 1) * TM, ROW)
        row_size = row_end - row_start

        x_tile_valid = x_tile[0:row_size, :]
        x_sq_valid = x_sq[0:row_size, :]
        sum_sq_valid = sum_sq[0:row_size, :]
        mean_sq_valid = mean_sq[0:row_size, :]
        sqrt_mean_sq_valid = sqrt_mean_sq[0:row_size, :]
        normalized_valid = normalized[0:row_size, :]
        x_mul_cos_valid = x_mul_cos[0:row_size, :]
        x_mul_sin_valid = x_mul_sin[0:row_size, :]
        y_tile_valid = y_tile[0:row_size, :]

        T.TileOp.copy(x_tile_valid, x[row_start:row_end, :])
        T.TileOp.copy(d_inv_tile, d_inv)
        T.TileOp.copy(gamma_tile, gamma)

        T.TileOp.mul(x_sq_valid, x_tile_valid, x_tile_valid)
        T.TileOp.reduce_sum(sum_sq_valid, x_sq_valid, axis=-1)
        T.TileOp.mul(mean_sq_valid, sum_sq_valid, d_inv_tile)
        T.TileOp.sqrt(sqrt_mean_sq_valid, mean_sq_valid)
        T.TileOp.div(normalized_valid, x_tile_valid, sqrt_mean_sq_valid)

        cos_slice = cos_table[i * TM : T.min((i + 1) * TM, MAX_POS), :]
        sin_slice = sin_table[i * TM : T.min((i + 1) * TM, MAX_POS), :]
        T.TileOp.copy(cos_tile, cos_slice)
        T.TileOp.copy(sin_tile, sin_slice)

        T.TileOp.mul(x_mul_cos_valid, normalized_valid, cos_tile[0:row_size, :])
        T.TileOp.mul(x_mul_sin_valid, normalized_valid, sin_tile[0:row_size, :])
        T.TileOp.add(y_tile_valid, x_mul_cos_valid, x_mul_sin_valid)
        T.TileOp.mul(y[row_start:row_end, :], y_tile_valid)


@op_registry.register(OpType.KvRmsNormRopeCache, BackendType.ENG)
class EngKvRmsRopeCache(EngineeringOperator):
    """KV_RMSNormRoPECache 算子的工程表示"""

    @property
    def operator_dsl(self):
        return kv_rms_norm_rope_cache

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "max_pos", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngKvRmsRopeCache.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 5:
            raise ValueError(
                f"[EngOp.{EngKvRmsRopeCache.op_name}]: inputs len must be 5"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngKvRmsRopeCache.op_name}]: outputs len must be 1"
            )

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=None,
            task_index_config={
                "kv_rms_norm_rope_cache": [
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
            max_pos = int(input_dict["max_pos"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_gamma = DType.from_str(
                input_dict.get("gamma_dtype", input_dict["input_dtype"])
            )
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            max_pos = input_shapes[3][
                0
            ]  # Assuming max_pos is the last dimension of the second input shape
            dtype_x_val = input_dtypes[0]
            dtype_gamma = input_dtypes[2]
            dtype_y_val = self.op_input.output_dtypes[0]

        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "MAX_POS": max_pos,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_gamma": dtype_gamma,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [1], [128], [1024, 128], [1024, 128]]
    output_shapes = [[32, 128]]
    input_dtypes = [DType.FP16.name] * 5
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

    op_input_obj = EngKvRmsRopeCache.op_input_convert(op_input)
    res = EngKvRmsRopeCache(op_input_obj).run()

    res.print_format()
