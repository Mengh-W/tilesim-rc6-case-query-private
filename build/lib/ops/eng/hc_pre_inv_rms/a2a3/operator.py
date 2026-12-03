# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""HcPreInvRms 工程表示（迁移自 master vec_op/hc_pre_inv_rms.py）。

与 master 的差异：
- ``optim_type`` / ``_set_optim_config`` 已删除（dev_zzh 的 EngineeringOperator
  没有 optim/TaskIndexConfig 机制）。
- ``operator_dsl`` 从 @property 改为类属性，直接引用 ops/eng/hc_pre_inv_rms/a2a3/dsl.py
  的 ``hc_pre_inv_rms_l0``。
- master 的 run() 无自定义覆盖（dev_zzh 的 EngineeringOperator.run 是 @final），
  DSL 网格 (BLOCK_NUM_A, UB_LOOP) 直接枚举全部数据块，由 dev_zzh 调度器计算
  跨核并行 makespan。
"""
from __future__ import annotations

import math
from typing import Any

from core.common.entity import DType, MemLoc, OpType, BackendType
from core.common.op_registry import op_registry
from core.arch import load_arc_config
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.hc_pre_inv_rms.a2a3.dsl import hc_pre_inv_rms_l0


@op_registry.register(OpType.HcPreInvRms, BackendType.ENG)
class EngHcPreInvRms(EngineeringOperator):
    """Engineering DSL model for the AscendC HcPreInvRms full-load path."""

    operator_dsl = hc_pre_inv_rms_l0

    def _input_check(self):
        if self.op_input.input_dict:
            return
        if len(self.op_input.input_shapes) != 1:
            raise ValueError(f"[EngOp.{EngHcPreInvRms.op_name}]: inputs len must be 1")
        if len(self.op_input.output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngHcPreInvRms.op_name}]: outputs len must be 1")
        if len(self.op_input.input_shapes[0]) not in (3, 4):
            raise ValueError(f"[EngOp.{EngHcPreInvRms.op_name}]: x must be 3D or 4D")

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
