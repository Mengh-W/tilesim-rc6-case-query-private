# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import BackendType, DType, OpType
from core.common import op_registry
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.engineering_model.vec_op.hc_pre_inv_rms import EngHcPreInvRms
from ops.engineering_model.vec_op.hc_pre_sinkhorn import EngHcPreSinkhorn
from core.config.arc_spec import load_arc_config


@op_registry.register(OpType.HcPre, BackendType.ENG)
class EngHcPre(EngineeringOperator):
    """Composite ENG model for the fused AscendC MhcPre kernel."""

    @property
    def operator_dsl(self):
        return None

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "t",
                "hc",
                "d",
                "hc_d",
                "mix_hc",
                "has_gamma",
                "input_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngHcPre.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        if len(self.op_input.input_shapes) not in (4, 5):
            raise ValueError(f"[EngOp.{EngHcPre.op_name}]: inputs len must be 4 or 5")
        if len(self.op_input.output_shapes) != 3:
            raise ValueError(f"[EngOp.{EngHcPre.op_name}]: outputs len must be 3")
        if len(self.op_input.input_shapes[0]) not in (3, 4):
            raise ValueError(f"[EngOp.{EngHcPre.op_name}]: x must be TND or BSND")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "T": int(input_dict["t"]),
                "HC": int(input_dict["hc"]),
                "D": int(input_dict["d"]),
                "HC_D": int(input_dict["hc_d"]),
                "MIX_HC": int(input_dict["mix_hc"]),
                "HAS_GAMMA": input_dict["has_gamma"],
            }

        x_shape = self.op_input.input_shapes[0]
        if len(x_shape) == 4:
            t = math.prod(x_shape[:2])
            hc = x_shape[2]
            d = x_shape[3]
        else:
            t, hc, d = x_shape
        mix_hc = self.op_input.input_shapes[1][0]
        return {
            "T": t,
            "HC": hc,
            "D": d,
            "HC_D": hc * d,
            "MIX_HC": mix_hc,
            "HAS_GAMMA": len(self.op_input.input_shapes) == 5,
        }

    def _component_input(
        self, input_shapes, output_shapes, input_dtypes, output_dtypes
    ) -> OperatorInput:
        tuning_candidates = (
            self.op_input.param.tuning_candidates if self.op_input.param else []
        )
        return OperatorInput(
            accelerator=self.op_input.accelerator,
            input_shapes=input_shapes,
            output_shapes=output_shapes,
            input_dtypes=input_dtypes,
            output_dtypes=output_dtypes,
            aic_core_num=self.op_input.aic_core_num,
            aiv_core_num=self.op_input.aiv_core_num,
            param=OperatorExtraParam(tuning_candidates=tuning_candidates),
        )

    def _source_pipeline_overhead(self, shape: dict[str, Any]) -> float:
        """Source-derived split-BS/split-ND scheduling overhead.

        The fused kernel has explicit V0->C, C->C, and C->V1 cross-core flag
        phases around per-chunk matmul. The DSL component models below cover
        the vector math, but they do not charge that source protocol.
        """
        t = shape["T"]
        hc_d = shape["HC_D"]
        core_num = max(1, self.op_input.aic_core_num)
        if t <= 512:
            t_block_num = math.ceil(t / 2)
            chunk_nd = math.ceil(hc_d / core_num)
            nd_block_num = math.ceil(hc_d / chunk_nd)
        else:
            chunk_t = math.ceil(math.ceil(t / core_num) / 32) * 32
            chunk_t = min(chunk_t, 128)
            t_block_num = math.ceil(t / chunk_t)
            nd_block_num = core_num
        protocol_events = t_block_num + nd_block_num + 3
        arc_config = load_arc_config(self.op_input.accelerator)
        return protocol_events * 1024 / arc_config.clock_freq

    def run(self):
        self._input_check()
        shape = self._dynamic_shape_assign()
        t = shape["T"]
        hc = shape["HC"]
        d = shape["D"]
        mix_hc = shape["MIX_HC"]
        input_dict = self.op_input.input_dict
        if input_dict:
            x_dtype = DType.from_str(input_dict["input_dtype"])
            out_dtype = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            x_dtype = self.op_input.input_dtypes[0]
            out_dtype = self.op_input.output_dtypes[0]

        inv_input = self._component_input(
            input_shapes=[[t, hc, d]],
            output_shapes=[[t, 1]],
            input_dtypes=[x_dtype],
            output_dtypes=[DType.FP32],
        )
        inv_result = EngHcPreInvRms(inv_input).run()

        sink_input = self._component_input(
            input_shapes=[[t, mix_hc], [t, 1], [3], [mix_hc], [t, hc, d]],
            output_shapes=[[t, d], [t, hc], [t, hc, hc]],
            input_dtypes=[DType.FP32, DType.FP32, DType.FP32, DType.FP32, x_dtype],
            output_dtypes=[out_dtype, DType.FP32, DType.FP32],
        )
        sink_result = EngHcPreSinkhorn(sink_input).run()

        inv_result.append_result(sink_result)
        overhead = self._source_pipeline_overhead(shape)
        inv_result.latency += overhead
        inv_result.aic_time += overhead
        inv_result.aic_cube_time += overhead
        inv_result.aic_cycles += int(
            overhead * load_arc_config(self.op_input.accelerator).clock_freq
        )
        inv_result.latency = max(
            inv_result.latency, inv_result.aic_time, inv_result.aiv_time
        )
        return inv_result
