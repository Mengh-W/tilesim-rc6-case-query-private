# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.config.arc_spec import load_arc_config
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

A, HC, D, UB_FACTOR_A, BLOCK_NUM_A, BLOCK_FACTOR_A, UB_LOOP = T.define_symbol(7)
dtype_x = T.define_symbol(1)[0]


def hc_pre_inv_rms_l0(
    x: Tensor(shape=[A, HC, D], dtype=dtype_x, mem_loc=MemLoc.GM),
    inv_rms_out: Tensor(shape=[A, 1], dtype=DType.FP32, mem_loc=MemLoc.GM),
):
    x_tile = Tensor(shape=[UB_FACTOR_A, HC, D], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[UB_FACTOR_A, HC, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    square = Tensor(shape=[UB_FACTOR_A, HC, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    reduce_hc = Tensor(shape=[UB_FACTOR_A, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    reduce = Tensor(shape=[UB_FACTOR_A, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    sqrt_val = Tensor(shape=[UB_FACTOR_A, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    with T.Task(name="hc_pre_inv_rms", range=[BLOCK_NUM_A, UB_LOOP]) as ([b, u]):
        block_start = b * BLOCK_FACTOR_A
        block_end = T.min((b + 1) * BLOCK_FACTOR_A, A)
        row_start = T.min(block_start + u * UB_FACTOR_A, block_end)
        row_end = T.min(row_start + UB_FACTOR_A, block_end)
        row_size = row_end - row_start

        x_valid = x_tile[0:row_size, :, :]
        x_fp32_valid = x_fp32[0:row_size, :, :]
        square_valid = square[0:row_size, :, :]
        reduce_hc_valid = reduce_hc[0:row_size, :]
        reduce_valid = reduce[0:row_size, :]
        sqrt_valid = sqrt_val[0:row_size, :]

        T.TileOp.copy(x_valid, x[row_start:row_end, :, :])
        T.TileOp.cast(x_fp32_valid, x_valid)
        T.TileOp.mul(square_valid, x_fp32_valid, x_fp32_valid)
        T.TileOp.reduce_sum(reduce_hc_valid, square_valid, axis=-1)
        T.TileOp.reduce_sum(reduce_valid, reduce_hc_valid, axis=-1)
        T.TileOp.mul(reduce_valid, reduce_valid, one)
        T.TileOp.add(reduce_valid, reduce_valid, one)
        T.TileOp.sqrt(sqrt_valid, reduce_valid)
        T.TileOp.div(reduce_valid, one, sqrt_valid)
        T.TileOp.copy(inv_rms_out[row_start:row_end, :], reduce_valid)


@op_registry.register(OpType.HcPreInvRms, BackendType.ENG)
class EngHcPreInvRms(EngineeringOperator):
    """Engineering DSL model for the AscendC HcPreInvRms full-load path."""

    @property
    def operator_dsl(self):
        return hc_pre_inv_rms_l0

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        if self.op_input.input_dict:
            return
        if len(self.op_input.input_shapes) != 1:
            raise ValueError(f"[EngOp.{EngHcPreInvRms.op_name}]: inputs len must be 1")
        if len(self.op_input.output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngHcPreInvRms.op_name}]: outputs len must be 1")
        if len(self.op_input.input_shapes[0]) not in (3, 4):
            raise ValueError(f"[EngOp.{EngHcPreInvRms.op_name}]: x must be 3D or 4D")

    def _set_optim_config(self) -> OptimConfig:
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=self.op_input.param.tuning_candidates or None,
            task_index_config={
                "hc_pre_inv_rms": [
                    TaskIndexConfig(index_name="b", seq_num=0, split_core_stride=-1, enable_swizzle=False),
                    TaskIndexConfig(index_name="u", seq_num=1, split_core_stride=1, enable_swizzle=False),
                ],
            },
        )

    @staticmethod
    def _ceil_div(num: int, den: int) -> int:
        return (num + den - 1) // den if den else num

    @staticmethod
    def _ceil_align(num: int, align: int) -> int:
        return EngHcPreInvRms._ceil_div(num, align) * align if align else num

    def _ub_size(self) -> int:
        _, ub_size = load_arc_config(self.op_input.accelerator).lookup_cache_size(MemLoc.UB)
        return int(ub_size)

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            a = int(self.op_input.input_dict["a"])
            hc = int(self.op_input.input_dict["hc"])
            d = int(self.op_input.input_dict["d"])
            input_dtype = DType.from_str(self.op_input.input_dict["input_dtype"])
        else:
            x_shape = self.op_input.input_shapes[0]
            if len(x_shape) == 4:
                a = math.prod(x_shape[:2])
                hc = x_shape[2]
                d = x_shape[3]
            else:
                a, hc, d = x_shape
            input_dtype = self.op_input.input_dtypes[0]

        core_num = max(1, self.op_input.aiv_core_num)
        input_size = input_dtype.size
        output_size = DType.FP32.size
        ub_size = self._ub_size()
        r = hc * d
        r_align_size = self._ceil_align(r * input_size, 32)
        if input_size == 2:
            ub_factor_a = ub_size // (4 * r_align_size + 2 * output_size + r // 16)
        else:
            ub_factor_a = ub_size // (2 * r_align_size + 2 * output_size + r // 16)
        ub_factor_a = max(1, ub_factor_a)

        block_factor_a = self._ceil_div(a, core_num)
        block_num_a = self._ceil_div(a, block_factor_a)
        if ub_factor_a > block_factor_a:
            ub_factor_a = block_factor_a
        ub_loop = self._ceil_div(block_factor_a, ub_factor_a)

        return {
            "A": a,
            "HC": hc,
            "D": d,
            "UB_FACTOR_A": ub_factor_a,
            "BLOCK_NUM_A": block_num_a,
            "BLOCK_FACTOR_A": block_factor_a,
            "UB_LOOP": ub_loop,
            "dtype_x": input_dtype,
        }
