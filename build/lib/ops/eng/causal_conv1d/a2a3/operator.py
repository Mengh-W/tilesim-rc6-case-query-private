# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.causal_conv1d.a2a3.dsl import causal_conv1d_l0



@op_registry.register(OpType.Conv2D, BackendType.ENG)
class EngCausalConv1d(EngineeringOperator):

    operator_dsl = causal_conv1d_l0


    def _input_check(self):
        if self.op_input.input_dict:
            required_dynamic_shape = {
                "b",
                "d_in",
                "d_out",
                "l",
                "kernel_size",
                "input_dtype",
                "output_dtype",
            }
            for key in required_dynamic_shape:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngCausalConv1d.op_name}]: input_dict must have key {key}"
                    )
        else:
            input_shapes = self.op_input.input_shapes
            output_shapes = self.op_input.output_shapes

            if len(input_shapes) != 2:
                raise ValueError(
                    f"[EngOp.{EngCausalConv1d.op_name}]: inputs len must be 2"
                )
            if len(output_shapes) != 1:
                raise ValueError(
                    f"[EngOp.{EngCausalConv1d.op_name}]: outputs len must be 1"
                )

            B, D_in, L = input_shapes[0]
            D_out, D_in_w, kernel_size = input_shapes[1]

            if D_in != D_in_w:
                raise ValueError(
                    f"[EngOp.{EngCausalConv1d.op_name}]: D_in of input and weight must be equal"
                )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            B = int(input_dict["b"])
            D_in = int(input_dict["d_in"])
            D_out = int(input_dict["d_out"])
            L = int(input_dict["l"])
            kernel_size = int(input_dict["kernel_size"])
            input_dtype_val = DType.from_str(input_dict["input_dtype"])
            output_dtype_val = DType.from_str(input_dict["output_dtype"])
            tb = int(input_dict.get("tb", max(1, B // 4)))
            tl = int(input_dict.get("tl", max(1, L // 4)))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            B, D_in, L = input_shapes[0]
            D_out, D_in_w, kernel_size = input_shapes[1]
            input_dtype_val = input_dtypes[0]
            output_dtype_val = self.op_input.output_dtypes[0]

            extra_param = getattr(self.op_input, "extra_param", {})
            if isinstance(extra_param, dict):
                candidate = extra_param.get("tuning_candidates", [{}])[0]
                tb = max(1, candidate.get("tb", max(1, B // 4)))
                tl = max(1, candidate.get("tl", max(1, L // 4)))
            else:
                tb, tl = max(1, B // 4), max(1, L // 4)

        dynamic_shape = {
            "B": B,
            "D_in": D_in,
            "D_out": D_out,
            "L": L,
            "kernel_size": kernel_size,
            "input_dtype": input_dtype_val,
            "output_dtype": output_dtype_val,
            "tb": tb,
            "tl": tl,
            "tm": 64,
            "tn": 32,
            "tk": 16,
        }

        return dynamic_shape


if __name__ == "__main__":
    input_shapes = [[4, 64, 256], [64, 64, 4]]
    output_shapes = [[4, 64, 256]]
    input_dtypes = [DType.FP16.name, DType.FP16.name]
    output_dtypes = [DType.FP16.name]
    conv_tuning = {
        "tb": 2,
        "tl": 64,
    }

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=24),
        "extra_param": {
            "tuning_candidates": [conv_tuning],
        },
    }

    op_input_obj = EngCausalConv1d.op_input_convert(op_input)
    res = EngCausalConv1d(op_input_obj).run()

    res.print_format()
