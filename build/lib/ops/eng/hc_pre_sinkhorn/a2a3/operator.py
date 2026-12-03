# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""HcPreSinkhorn 工程表示（迁移自 master vec_op/hc_pre_sinkhorn.py）。

与 master 的差异：
- ``optim_type`` / ``_set_optim_config`` 已删除（dev_zzh 无 optim/TaskIndexConfig 机制）。
- master 的 run() 自定义缩放（ROW_LOOP_SCALE x D_LOOP_SCALE 的 latency 乘子）与
  PIPE_V interval 补偿（``_PIPE_V_INTERVAL_DELTA`` / ``_pipe_v_interval_latency``）
  无法迁移：dev_zzh 的 EngineeringOperator.run 是 @final。因此 DSL 直接枚举
  全部 row / D-chunk 子任务（USED_CORE=BS、D_FACTOR=UB 适配块），由 dev_zzh
  调度器计算跨核 makespan，等价于 master 的 per-core 行跨度模型。
- ``hc_scale`` 参数在 DSL 中保留但从未读取（master 同样未使用）。
"""
from __future__ import annotations

from typing import Any

from core.common.entity import DType, MemLoc, OpType, BackendType
from core.common.op_registry import op_registry
from core.arch import load_arc_config
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.hc_pre_sinkhorn.a2a3.dsl import hc_pre_sinkhorn_l0


@op_registry.register(OpType.HcPreSinkhorn, BackendType.ENG)
class EngHcPreSinkhorn(EngineeringOperator):
    """Engineering DSL model for the AscendC HcPreSinkhorn perf path."""

    operator_dsl = hc_pre_sinkhorn_l0

    def _input_check(self):
        if self.op_input.input_dict:
            return
        if len(self.op_input.input_shapes) != 5:
            raise ValueError(f"[EngOp.{EngHcPreSinkhorn.op_name}]: inputs len must be 5")
        if len(self.op_input.output_shapes) != 3:
            raise ValueError(f"[EngOp.{EngHcPreSinkhorn.op_name}]: outputs len must be 3")
        if len(self.op_input.input_shapes[0]) not in (2, 3):
            raise ValueError(f"[EngOp.{EngHcPreSinkhorn.op_name}]: mixes must be 2D or 3D")

    @staticmethod
    def _ceil_div(num: int, den: int) -> int:
        return (num + den - 1) // den if den else num

    @staticmethod
    def _round_up(num: int, align: int) -> int:
        return EngHcPreSinkhorn._ceil_div(num, align) * align if align else num

    @staticmethod
    def _down_align(num: int, align: int) -> int:
        return (num // align) * align if align else num

    def _ub_size(self) -> int:
        _, ub_size = load_arc_config(self.op_input.accelerator).lookup_cache_size(MemLoc.UB)
        return int(ub_size)

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            bs = int(self.op_input.input_dict["bs"])
            hc = int(self.op_input.input_dict["hc"])
            d = int(self.op_input.input_dict["d"])
            hc_mix = (2 + hc) * hc
            input_dtype = DType.from_str(self.op_input.input_dict["input_dtype"])
            output_dtype = DType.from_str(self.op_input.input_dict.get("output_dtype", self.op_input.input_dict["input_dtype"]))
        else:
            mix_shape = self.op_input.input_shapes[0]
            if len(mix_shape) == 3:
                bs = mix_shape[0] * mix_shape[1]
                hc_mix = mix_shape[2]
            else:
                bs, hc_mix = mix_shape
            x_shape = self.op_input.input_shapes[4]
            hc = x_shape[-2]
            d = x_shape[-1]
            input_dtype = self.op_input.input_dtypes[4]
            output_dtype = self.op_input.output_dtypes[0]

        core_num = max(1, self.op_input.aiv_core_num)
        row_of_former_block = self._ceil_div(bs, core_num)
        used_core = min(self._ceil_div(bs, row_of_former_block), core_num)
        hc_align = self._round_up(hc, 32 // DType.FP32.size)
        ub_size = self._ub_size()
        double_buffer = 2

        row_factor_for_tiling = 1
        mix0 = row_factor_for_tiling * hc_align * DType.FP32.size * double_buffer
        mix1 = mix0
        mix2 = row_factor_for_tiling * hc * hc_align * DType.FP32.size * double_buffer
        rsqrt = self._round_up(row_factor_for_tiling, 32 // DType.FP32.size) * DType.FP32.size * double_buffer
        post = row_factor_for_tiling * hc_align * DType.FP32.size * double_buffer
        comb = row_factor_for_tiling * hc * hc_align * DType.FP32.size * double_buffer
        base_buf = (hc_align + hc_align + hc * hc_align) * DType.FP32.size
        row_brcb = self._round_up(row_factor_for_tiling, 8) * 32
        hc_brcb = self._round_up(row_factor_for_tiling * hc_align, 8) * 32
        reduce = row_factor_for_tiling * hc_align * DType.FP32.size
        used_without_d = mix0 + mix1 + mix2 + rsqrt + post + comb + base_buf + row_brcb + hc_brcb + reduce
        ub_remain = max(1, ub_size - used_without_d)
        base = 2
        while True:
            d_factor_source = self._ceil_div(d, base)
            x_size = row_factor_for_tiling * hc * self._round_up(d_factor_source, 16) * input_dtype.size * double_buffer
            y_size = row_factor_for_tiling * self._round_up(d_factor_source, 16) * output_dtype.size * double_buffer
            x_cast = row_factor_for_tiling * hc * self._round_up(d_factor_source, 8) * DType.FP32.size
            y_cast = row_factor_for_tiling * self._round_up(d_factor_source, 8) * DType.FP32.size
            if x_size + y_size + x_cast + y_cast <= ub_remain:
                break
            base += 1
            if base > d + 1:
                d_factor_source = 1
                break
        if d_factor_source > 32:
            d_factor_source = self._down_align(d_factor_source, 32)
        d_factor_source = max(1, d_factor_source)
        d_loop_source = self._ceil_div(d, d_factor_source)

        # dev_zzh: enumerate every row / D-chunk subtask (master's run() scaling
        # is not available, so the DSL grid itself must cover the full work).
        row_factor = 1
        used_core_full = bs
        row_loop = 1
        d_factor = d_factor_source
        d_loop = d_loop_source

        return {
            "BS": bs,
            "HC": hc,
            "HC_ALIGN": hc_align,
            "HC_MIX": hc_mix,
            "D": d,
            "ROW_FACTOR": row_factor,
            "USED_CORE": used_core_full,
            "ROW_LOOP": row_loop,
            "D_FACTOR": d_factor,
            "D_LOOP": d_loop,
            "dtype_x": input_dtype,
            "dtype_y": output_dtype,
        }
