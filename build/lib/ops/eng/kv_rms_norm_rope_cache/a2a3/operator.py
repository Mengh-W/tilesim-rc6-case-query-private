# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.kv_rms_norm_rope_cache.a2a3.dsl import kv_rms_norm_rope_cache_l0


        
        

@op_registry.register(OpType.KvRmsNormRopeCache, BackendType.ENG)
class EngKvRmsRopeCache(EngineeringOperator):
    """ KV_RMSNormRoPECache 算子的工程表示"""

    operator_dsl = kv_rms_norm_rope_cache_l0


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
            raise ValueError(f"[EngOp.{EngKvRmsRopeCache.op_name}]: inputs len must be 5")
        if len(output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngKvRmsRopeCache.op_name}]: outputs len must be 1")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(input_dict["row"])
            col = int(input_dict["col"])
            max_pos = int(input_dict["max_pos"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            max_pos = input_shapes[3][0]  # Assuming max_pos is the last dimension of the second input shape
            dtype_x_val = input_dtypes[0]
            dtype_y_val = self.op_input.output_dtypes[0]

        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "MAX_POS": max_pos,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [1], [128], [1024, 128], [1024, 128]]
    output_shapes = [[32, 128]]
    input_dtypes = [DType.FP16.name] * 5
    output_dtypes = [DType.FP16.name]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=48),
    }

    op_input_obj = EngKvRmsRopeCache.op_input_convert(op_input)
    res = EngKvRmsRopeCache(op_input_obj).run()

    res.print_format()
