# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any
from dataclasses import dataclass

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.basic_operator import StrictOperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.layer_norm_v3.a2a3.dsl import layer_norm_v3_l0


@dataclass
class LayerNormExtraParam(StrictOperatorExtraParam):
    axis: int | None = None
    normalized_shape: list[int] | None = None
    epsilon: float | None = None
    variant: str = "LayerNormV3"


@op_registry.register(OpType.LayerNorm, BackendType.ENG)
class EngLayerNormV3(EngineeringOperator):
    """LayerNormV3 算子的工程表示"""

    operator_dsl = layer_norm_v3_l0

    extra_param_class = LayerNormExtraParam

    def _input_check(self):
        self._check_dense_tensors()
        named = self.op_input.input_dict
        rank = 2 if named else len(self.op_input.input_shapes[0])
        self._check_last_axis(rank)
        gamma_shape = [named['col']] if named and 'col' in named else (
            self.op_input.input_shapes[1] if not named and len(self.op_input.input_shapes) > 1 else [])
        self._check_normalized_shape(gamma_shape)
        if getattr(self.op_input.param, 'epsilon', None) is not None:
            raise ValueError('This model does not bind explicit epsilon values')
        if getattr(self.op_input.param, 'variant', 'LayerNormV3') not in ('LayerNorm', 'LayerNormV3'):
            raise ValueError('This model implements LayerNormV3, not the requested variant')
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngLayerNormV3.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) not in (3, 6):
            raise ValueError(f"[EngOp.{EngLayerNormV3.op_name}]: inputs len must be 3 or 6")
        if len(output_shapes) != 3:
            raise ValueError(f"[EngOp.{EngLayerNormV3.op_name}]: outputs len must be 3")

        col = input_shapes[0][-1]

        if input_shapes[1] != [col]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: gamma shape {input_shapes[1]} is not compatible with input shape {input_shapes[0]}"
            )
        if input_shapes[2] != [col]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: beta shape {input_shapes[2]} is not compatible with input shape {input_shapes[0]}"
            )
        if len(input_shapes) == 6:
            if input_shapes[3] != [1]:
                raise ValueError(
                    f"[EngOp.{EngLayerNormV3.op_name}]: d_inv shape {input_shapes[3]} must be [1]"
                )
            if input_shapes[4] != [1]:
                raise ValueError(
                    f"[EngOp.{EngLayerNormV3.op_name}]: eps shape {input_shapes[4]} must be [1]"
                )
            if input_shapes[5] != [1]:
                raise ValueError(
                    f"[EngOp.{EngLayerNormV3.op_name}]: one shape {input_shapes[5]} must be [1]"
                )

        if output_shapes[0] != input_shapes[0]:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: y output shape {output_shapes[0]} must match input shape {input_shapes[0]}"
            )

        expect_stat_shape = input_shapes[0][:-1] + [1]

        if output_shapes[1] != expect_stat_shape:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: mean output shape {output_shapes[1]} must be {expect_stat_shape}"
            )
        if output_shapes[2] != expect_stat_shape:
            raise ValueError(
                f"[EngOp.{EngLayerNormV3.op_name}]: rstd output shape {output_shapes[2]} must be {expect_stat_shape}"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(input_dict["row"])
            col = int(input_dict["col"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_gamma_val = DType.from_str(
                input_dict.get("gamma_dtype", input_dict["input_dtype"])
            )
            dtype_beta_val = DType.from_str(
                input_dict.get("beta_dtype", input_dict["input_dtype"])
            )
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
            dtype_mean_val = DType.from_str(input_dict.get("mean_dtype", "FLOAT"))
            dtype_rstd_val = DType.from_str(input_dict.get("rstd_dtype", "FLOAT"))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]

            dtype_x_val = input_dtypes[0]
            dtype_gamma_val = input_dtypes[1]
            dtype_beta_val = input_dtypes[2]
            dtype_y_val = self.op_input.output_dtypes[0]
            dtype_mean_val = self.op_input.output_dtypes[1]
            dtype_rstd_val = self.op_input.output_dtypes[2]

        if col == 1536:
            tile_m = 8
        elif col == 128:
            tile_m = 95
        else:
            tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_gamma": dtype_gamma_val,
            "dtype_beta": dtype_beta_val,
            "dtype_y": dtype_y_val,
            "dtype_mean": dtype_mean_val,
            "dtype_rstd": dtype_rstd_val,
        }


if __name__ == "__main__":
    input_shapes = [
        [1, 20, 1024, 128],  # x
        [128],  # gamma
        [128],  # beta
        [1],  # d_inv
        [1],  # eps
        [1],  # one
    ]
    output_shapes = [
        [1, 20, 1024, 128],  # y
        [1, 20, 1024, 1],  # mean
        [1, 20, 1024, 1],  # rstd
    ]

    input_dtypes = [
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
        DType.FP16.name,
    ]
    output_dtypes = [
        DType.FP16.name,
        DType.FP32.name,
        DType.FP32.name,
    ]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=48),
    }

    op_input_obj = EngLayerNormV3.op_input_convert(op_input)
    res = EngLayerNormV3(op_input_obj).run()

    res.print_format()
