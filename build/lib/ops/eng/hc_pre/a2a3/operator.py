# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""HcPre 复合工程表示（迁移自 master cv_fused_op/hc_pre.py）。

master 的 EngHcPre 通过自定义 run() 依次调用 EngHcPreInvRms 和
EngHcPreSinkhorn 两个组件并累加 latency，再追加 ``_source_pipeline_overhead``
（协议事件 * 1024 / clock_freq）。dev_zzh 的 EngineeringOperator.run 是
@final，无法覆盖，因此：
- 两阶段被内联进单个融合 DSL（ops/eng/hc_pre/a2a3/dsl.py 的 ``hc_pre``）：
  stage 1 的 inv 结果以 UB tile 形式在同一 row task 内喂给 stage 2
  （dev_zzh 引擎禁止无 pipe 的跨 task GM 共享，故不再用 GM 中间缓冲）；
- 源协议开销（``_source_pipeline_overhead``）在 dev_zzh 模型中不计费
  （无 post-run hook 可加 latency）。

``_dynamic_shape_assign`` 保留 master 的符号名（HC/D/HC_D/MIX_HC/HAS_GAMMA）；
行数符号用 ``BS`` 而非 master 的 ``T``——DSL 命名空间本身就叫 ``T``，
若 dynamic_shape 含 ``T`` 键会破坏表达式替换（``T.min`` -> ``128.min``）。
"""
from __future__ import annotations

import math
from typing import Any

from core.common.entity import DType, MemLoc, OpType, BackendType
from core.common.op_registry import op_registry
from core.arch import load_arc_config
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.hc_pre.a2a3.dsl import hc_pre


@op_registry.register(OpType.HcPre, BackendType.ENG)
class EngHcPre(EngineeringOperator):
    """Composite ENG model for the fused AscendC MhcPre kernel."""

    operator_dsl = hc_pre

    def _input_check(self):
        if len(self.op_input.input_shapes) not in (4, 5):
            raise ValueError(f"[EngOp.{EngHcPre.op_name}]: inputs len must be 4 or 5")
        if len(self.op_input.output_shapes) != 3:
            raise ValueError(f"[EngOp.{EngHcPre.op_name}]: outputs len must be 3")
        if len(self.op_input.input_shapes[0]) not in (3, 4):
            raise ValueError(f"[EngOp.{EngHcPre.op_name}]: x must be TND or BSND")

    @staticmethod
    def _ceil_div(num: int, den: int) -> int:
        return (num + den - 1) // den if den else num

    @staticmethod
    def _round_up(num: int, align: int) -> int:
        return EngHcPre._ceil_div(num, align) * align if align else num

    @staticmethod
    def _down_align(num: int, align: int) -> int:
        return (num // align) * align if align else num

    def _ub_size(self) -> int:
        _, ub_size = load_arc_config(self.op_input.accelerator).lookup_cache_size(MemLoc.UB)
        return int(ub_size)

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        x_shape = self.op_input.input_shapes[0]
        if len(x_shape) == 4:
            t = math.prod(x_shape[:2])
            hc = x_shape[2]
            d = x_shape[3]
        else:
            t, hc, d = x_shape
        mix_hc = self.op_input.input_shapes[1][0]
        input_dtype = self.op_input.input_dtypes[0]
        output_dtype = self.op_input.output_dtypes[0]
        has_gamma = len(self.op_input.input_shapes) == 5

        core_num = max(1, self.op_input.aiv_core_num)
        ub_size = self._ub_size()

        # ---- stage 2 (sinkhorn) tiling: same formulas as EngHcPreSinkhorn ----
        bs = t
        input_size = input_dtype.size
        output_size = output_dtype.size
        row_of_former_block = self._ceil_div(bs, core_num)
        hc_align = self._round_up(hc, 32 // DType.FP32.size)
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
            x_size = row_factor_for_tiling * hc * self._round_up(d_factor_source, 16) * input_size * double_buffer
            y_size = row_factor_for_tiling * self._round_up(d_factor_source, 16) * output_size * double_buffer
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

        return {
            "BS": t,
            "HC": hc,
            "D": d,
            "HC_D": hc * d,
            "MIX_HC": mix_hc,
            "HAS_GAMMA": has_gamma,
            "dtype_x": input_dtype,
            "dtype_y": output_dtype,
            # stage 2 (sinkhorn) tiling
            "HC_ALIGN": hc_align,
            "ROW_FACTOR": 1,
            "USED_CORE": bs,
            "ROW_LOOP": 1,
            "D_FACTOR": d_factor_source,
            "D_LOOP": d_loop_source,
        }
