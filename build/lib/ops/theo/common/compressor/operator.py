# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from dataclasses import dataclass
from typing import Any
from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.common.backend_config import ResolvedBackend, FitParamKey
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import compressor

@dataclass
class CompressorExtraParam(OperatorExtraParam):
    # 压缩率
    compress_ratio: int = None
    # 是否overlap ： 1/2
    coff: int = None
    # head_dim
    head_dim: int = None
    # 位置编码dim
    rope_dim: int = None
    # 当前decode的长度
    cur_seq_len: int = None

def _parse_shape_zhanlu_format(op_input: OperatorInput) -> dict:
    extra_param: CompressorExtraParam = op_input.param
    r = extra_param.compress_ratio
    coff = extra_param.coff
    d = extra_param.head_dim
    dr = extra_param.rope_dim
    cur_seq_len = extra_param.cur_seq_len
    b, s, h = op_input.input_shapes[0]
    sc = (cur_seq_len + 1) // r
    should_comp = (cur_seq_len + 1) % r == 0

    dynamic_shape = {
        'S': s * b,
        'H': h,
        'COFF_D': coff * d,
        'CUTOFF': sc * r,
        'COFF_R': coff * r,
        'D': d,
        'R': r,
        'HALF_DR': dr // 2,
        'DR': dr,
        'SC': sc,
        'should_compress': should_comp,
        'is_prefill': s > 1
    }
    return dynamic_shape

def _parse_shape_prof_format(op_input: OperatorInput) -> dict:
    input_x, w_kv, w_gate, kv_state, score_state = op_input.input_shapes[:5]
    if len(op_input.output_shapes) == 3:
        comp_kv, _, _ = op_input.output_shapes
    else:
        comp_kv = None
    if len(input_x) == 2:
        s = 1
        b, h = input_x
    else:
        b, s, h = input_x

    coff_d, _ = w_kv
    mbs, coff_r, _ = kv_state

    extra_param: CompressorExtraParam = op_input.param

    if extra_param.coff is not None:
        r = 4 if extra_param.coff == 2 else 128
        coff = extra_param.coff
    elif extra_param.compress_ratio is not None:
        r = extra_param.compress_ratio
        coff = 2 if r == 4 else 1
    else:
        raise ValueError('compressor param must contain coff or cmp_ratio')
    d = int(coff_d / coff)
    sc = coff_r
    dr = 64

    should_comp = comp_kv is None or len(comp_kv) == 0

    dynamic_shape = {
        'S': s * b,
        'H': h,
        'COFF_D': coff_d,
        'CUTOFF': sc * r,
        'COFF_R': coff_r,
        'D': d,
        'R': r,
        'HALF_DR': dr // 2,
        'DR': dr,
        'SC': sc,
        'should_compress': should_comp,
        'is_prefill': s > 1
    }
    return dynamic_shape

@op_registry.register(OpType.Compressor, BackendType.THEO)
class TheoCompressor(TheoreticalOperator):
    operator_dsl = compressor
    extra_param_class = CompressorExtraParam

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape_format = self.op_input.layout_format
        if shape_format == 'prof':
            dynamic_shape = _parse_shape_prof_format(self.op_input)
        else:
            dynamic_shape = _parse_shape_zhanlu_format(self.op_input)
        return dynamic_shape

    def _adjust_coeff(self, backend_config: ResolvedBackend):
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 0.06
        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 1

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 0
