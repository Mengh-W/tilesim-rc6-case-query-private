# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any
from dataclasses import dataclass

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType
from core.pipeline.basic_operator import StrictOperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.matmul_l0.input_normalization import normalize_matmul_input
from ops.eng.matmul_l0.a2a3.tiling import MatMulTilingPredictor
from ops.eng.matmul_l0.a2a3.dsl import matmul_l0



@dataclass
class MatMulExtraParam(StrictOperatorExtraParam):
    transpose_x1: bool = False
    transpose_x2: bool = False
    has_bias: bool = False


class EngMatmulL0(EngineeringOperator):
    operator_dsl = matmul_l0

    extra_param_class = MatMulExtraParam

    @classmethod
    def op_input_convert(cls, op_input):
        return super().op_input_convert(normalize_matmul_input(op_input))

    def _input_check(self):
        self._check_dense_tensors()
        param = self.op_input.param
        flags = tuple(getattr(param, name, False) for name in ('transpose_x1', 'transpose_x2', 'has_bias'))
        if any(type(flag) is not bool for flag in flags):
            raise ValueError('MatMul transpose and bias flags must be bool')
        if flags[2]:
            raise ValueError('A2/A3 MatMul does not support bias')
        if self.op_input.input_dict:
            required_dynamic_shape = {'m', 'k', 'n', 'input_dtype', 'output_dtype'}
            for key in required_dynamic_shape:
                if key not in self.op_input.input_dict:
                    raise ValueError(f"[EngOp.{EngMatmulL0.op_name}]: input_dict must have key {key}")
        else:
            input_shapes = self.op_input.input_shapes
            output_shapes = self.op_input.output_shapes

            if len(input_shapes) != 2:
                raise ValueError(f"[EngOp.{EngMatmulL0.op_name}]: inputs len must be 2")
            if len(output_shapes) != 1:
                raise ValueError(f"[EngOp.{EngMatmulL0.op_name}]: outputs len must be 1")
            if any(len(shape) != 2 for shape in input_shapes + output_shapes):
                raise ValueError('MatMul requires rank-2 tensors')
            a = input_shapes[0][::-1] if flags[0] else input_shapes[0]
            b = input_shapes[1][::-1] if flags[1] else input_shapes[1]
            if output_shapes[0] != [a[0], b[1]]:
                raise ValueError('MatMul output shape must match M and N')
            if self.op_input.input_dtypes[0] != self.op_input.input_dtypes[1]:
                raise ValueError('MatMul mixed input dtypes are not supported')
            if a[1] != b[0]:
                raise ValueError(f"[EngOp.{EngMatmulL0.op_name}]: K must be equal")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        trans_a = getattr(self.op_input.param, 'transpose_x1', False)
        trans_b = getattr(self.op_input.param, 'transpose_x2', False)
        if input_dict:
            m = input_dict['m']
            k = input_dict['k']
            n = input_dict['n']
            input_dtype = DType.from_str(input_dict['input_dtype'])
            output_dtype = DType.from_str(input_dict['output_dtype'])
        else:
            input_shapes = self.op_input.input_shapes
            m = input_shapes[0][1 if trans_a else 0]
            k = input_shapes[0][0 if trans_a else 1]
            n = input_shapes[1][0 if trans_b else 1]
            input_dtype = self.op_input.input_dtypes[0]
            output_dtype = self.op_input.output_dtypes[0]
        tiling = self._matmul_tiling(m, n, k, input_dtype)
        dynamic_shape = {
            "M": m,
            "K": k,
            "N": n,
            "input_dtype": input_dtype,
            "output_dtype": output_dtype,
            **tiling,
            "TRANS_A": trans_a, "TRANS_B": trans_b,
            "AR": k if trans_a else m, "AC": m if trans_a else k,
            "BR": n if trans_b else k, "BC": k if trans_b else n,
            "ATR": tiling['tk0'] if trans_a else tiling['tm'],
            "ATC": tiling['tm'] if trans_a else tiling['tk0'],
            "BTR": tiling['tn'] if trans_b else tiling['tk0'],
            "BTC": tiling['tk0'] if trans_b else tiling['tn'],
        }

        return dynamic_shape

    def _matmul_tiling(self, m: int, n: int, k: int, dtype: DType) -> dict[str, int]:
        input_dict = self.op_input.input_dict or {}
        explicit = {
            key: int(input_dict[key])
            for key in ("tm", "tn", "tk1", "tk0")
            if key in input_dict
        }
        if len(explicit) == 4:
            return explicit

        candidates = self.op_input.param.tuning_candidates if self.op_input.param else []
        candidate = candidates[0] if candidates else None
        if candidate:
            normalized = {str(key).lower(): value for key, value in candidate.items()}
            explicit.update({
                key: int(normalized[key])
                for key in ("tm", "tn", "tk1", "tk0")
                if key in normalized
            })
            if len(explicit) == 4:
                return explicit

        _, predicted = MatMulTilingPredictor(
            chip=self.op_input.hardware.config.spec_name
        ).predict_tiling(
            m,
            n,
            k,
            dtype,
            getattr(self.op_input.param, 'transpose_x1', False),
            getattr(self.op_input.param, 'transpose_x2', False),
        )
        tiling = {key: int(predicted[key]) for key in ("tm", "tn", "tk1", "tk0")}
        tiling.update(explicit)
        return tiling


if __name__ == "__main__":
    input_shapes = [[2048, 512], [512, 1024]]
    output_shapes = [[2048, 1024]]
    input_dtypes = [DType.FP16.name, DType.FP16.name]
    output_dtypes = [DType.FP32.name]
    target = BuiltinHardwareTarget(ArchName.N910B1, aic_core_num=24)

    m = input_shapes[0][0]
    k = input_shapes[0][1]
    n = input_shapes[1][1]
    dtype = DType.from_str(input_dtypes[0])
    predictor = MatMulTilingPredictor(chip=target.arch.value)

    # 预测tiling策略
    strategy_name, candidate_tuning = predictor.predict_tiling(m, n, k, dtype, False, False)

    op_input = {
        'input_shapes': input_shapes,
        'output_shapes': output_shapes,
        'input_dtypes': input_dtypes,
        'output_dtypes': output_dtypes,
        'target': target,
        "extra_param": {
            "tuning_candidates": [candidate_tuning],
        }
    }

    op_input_obj = EngMatmulL0.op_input_convert(op_input)
    res = EngMatmulL0(op_input_obj).run()

    res.print_format()
