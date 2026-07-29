# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

TOK, HC, D, MIX_HC, HC_D, HC_HC = T.define_symbol(6)
x_dtype, param_dtype, y_dtype, aux_dtype = T.define_symbol(4)


def hc_pre(x: Tensor(shape=[TOK, HC, D], dtype=x_dtype, mem_loc=MemLoc.GM),
           hc_fn: Tensor(shape=[MIX_HC, HC_D], dtype=param_dtype, mem_loc=MemLoc.GM),
           hc_scale_: Tensor(shape=[3], dtype=param_dtype, mem_loc=MemLoc.GM),
           hc_base_: Tensor(shape=[MIX_HC], dtype=param_dtype, mem_loc=MemLoc.GM),
           y_out: Tensor(shape=[TOK, D], dtype=y_dtype, mem_loc=MemLoc.GM),
           post_out: Tensor(shape=[TOK, HC], dtype=aux_dtype, mem_loc=MemLoc.GM),
           comb_out: Tensor(shape=[TOK, HC, HC], dtype=aux_dtype, mem_loc=MemLoc.GM),
           ):
    """HcPre fused theoretical tensor-flow model."""
    x_2d = Tensor(shape=[TOK, HC_D], dtype=x_dtype, mem_loc=MemLoc.UB)
    x_fp32 = Tensor(shape=[TOK, HC_D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_workspace = Tensor(shape=[TOK, HC_D], dtype=DType.FP32, mem_loc=MemLoc.GM)
    x_rms_reduce = Tensor(shape=[TOK, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    scalar = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rms_res = Tensor(shape=[TOK, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rms_res_broadcast = Tensor(shape=[TOK, MIX_HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    mm_res = Tensor(shape=[TOK, MIX_HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    hc_scale_hc = Tensor(shape=[3, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    hc_base_ub = Tensor(shape=[MIX_HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rms_res_slice_0 = Tensor(shape=[TOK, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rms_res_slice_1 = Tensor(shape=[TOK, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    rms_res_slice_2 = Tensor(shape=[TOK, HC_HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    hc_scale_hc_slice_0 = Tensor(shape=[1, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    hc_scale_hc_slice_1 = Tensor(shape=[1, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    hc_scale_hc_slice_2 = Tensor(shape=[1, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    hc_base_slice_0 = Tensor(shape=[1, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    hc_base_slice_1 = Tensor(shape=[1, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    hc_base_slice_2 = Tensor(shape=[TOK, HC_HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    pre = Tensor(shape=[TOK, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    post = Tensor(shape=[TOK, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_reduce = Tensor(shape=[TOK, D], dtype=DType.FP32, mem_loc=MemLoc.UB)
    x_reduce_out = Tensor(shape=[TOK, D], dtype=y_dtype, mem_loc=MemLoc.UB)
    comb = Tensor(shape=[TOK, HC_HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    comb_reshape = Tensor(shape=[TOK, HC, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)
    comb_reduce_row = Tensor(shape=[TOK, HC, 1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    comb_reduce_col = Tensor(shape=[TOK, 1, HC], dtype=DType.FP32, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(x_2d, x)
    T.TensorOp.cast(x_fp32, x_2d)
    T.TensorOp.store(x_fp32)
    T.TensorOp.null_op(x_fp32, x_workspace)
    T.TensorOp.null_op(hc_base_ub, hc_base_)

    T.TensorOp.mul(x_fp32, x_fp32, x_fp32)
    T.TensorOp.reduce_sum(x_rms_reduce, x_fp32, config={
        'reduce_axis': -1, 'keepdim': True
    })
    T.TensorOp.muls(x_rms_reduce, x_rms_reduce, scalar)
    T.TensorOp.adds(x_rms_reduce, x_rms_reduce, scalar)
    T.TensorOp.sqrt(rms_res, x_rms_reduce)

    T.TensorOp.gemm(mm_res, x_fp32, hc_fn)
    T.TensorOp.div(rms_res_broadcast, mm_res, rms_res)
    T.TensorOp.broadcast(hc_scale_hc, hc_scale_)

    T.TensorOp.mul(pre, rms_res_slice_0, hc_scale_hc_slice_0)
    T.TensorOp.add(pre, pre, hc_base_slice_0)
    T.TensorOp.muls(pre, pre, scalar)
    T.TensorOp.exp(pre, pre)
    T.TensorOp.div(pre, pre, pre)
    T.TensorOp.adds(pre, pre, scalar)
    T.TensorOp.mul(x_fp32, pre, x_fp32)
    T.TensorOp.reduce_sum(x_reduce, x_fp32, config={
        'reduce_axis': -2
    })
    T.TensorOp.cast(x_reduce_out, x_reduce)
    T.TensorOp.store(x_reduce_out)

    T.TensorOp.mul(post, rms_res_slice_1, hc_scale_hc_slice_1)
    T.TensorOp.add(post, post, hc_base_slice_1)
    T.TensorOp.muls(post, post, scalar)
    T.TensorOp.exp(post, post)
    T.TensorOp.div(post, post, post)
    T.TensorOp.muls(post, post, scalar)
    T.TensorOp.store(post)

    T.TensorOp.broadcast(hc_scale_hc, hc_scale_)
    T.TensorOp.mul(comb, rms_res_slice_2, hc_scale_hc_slice_2)
    T.TensorOp.add(comb, comb, hc_base_slice_2)
    T.TensorOp.null_op(comb_reshape, comb)
    T.TensorOp.reduce_max(comb_reduce_row, comb_reshape, config={
        'reduce_axis': -1, 'keepdim': True
    })
    T.TensorOp.sub(comb_reshape, comb_reshape, comb_reduce_row)
    T.TensorOp.exp(comb_reshape, comb_reshape)
    for _ in range(20):
        T.TensorOp.reduce_sum(comb_reduce_row, comb_reshape, config={
            'reduce_axis': -1, 'keepdim': True
        })
        T.TensorOp.adds(comb_reduce_row, comb_reduce_row, scalar)
        T.TensorOp.div(comb_reshape, comb_reshape, comb_reduce_row)
        T.TensorOp.reduce_sum(comb_reduce_col, comb_reshape, config={
            'reduce_axis': -2, 'keepdim': True
        })
        T.TensorOp.adds(comb_reduce_col, comb_reduce_col, scalar)
        T.TensorOp.div(comb_reshape, comb_reshape, comb_reduce_col)
    T.TensorOp.store(comb_reshape)


@op_registry.register(OpType.HcPre, BackendType.THEO)
class TheoHcPre(TheoreticalOperator):
    operator_dsl = hc_pre

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['input_dtype']
            missing = [key for key in required_keys if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: inputs dict missing keys: {missing}")
            self._parse_input_dict(input_dict)
            return
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 4:
            raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: inputs len must be 4")
        if len(output_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: outputs len must be 3")
        if len(input_shapes[0]) not in (3, 4):
            raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: x rank must be 3 or 4")
        tok, hc, d = self._parse_x_shape(input_shapes[0])
        if output_shapes[0] != [tok, d]:
            raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: y output shape must be [TOK, D]")
        if output_shapes[1] != [tok, hc]:
            raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: post output shape must be [TOK, HC]")
        if output_shapes[2] != [tok, hc, hc]:
            raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: comb output shape must be [TOK, HC, HC]")
        if input_shapes[1] != [(2 + hc) * hc, hc * d]:
            raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: hc_fn shape must be [(2 + HC) * HC, HC * D]")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            return self._parse_input_dict(input_dict)
        shape_tok, shape_hc, shape_d = self._parse_x_shape(self.op_input.input_shapes[0])
        return {
            'TOK': shape_tok,
            'HC': shape_hc,
            'D': shape_d,
            'MIX_HC': (2 + shape_hc) * shape_hc,
            'HC_D': shape_hc * shape_d,
            'HC_HC': shape_hc * shape_hc,
            'x_dtype': self.op_input.input_dtypes[0],
            'param_dtype': self.op_input.input_dtypes[1],
            'y_dtype': self.op_input.output_dtypes[0],
            'aux_dtype': self.op_input.output_dtypes[1],
        }

    def _parse_x_shape(self, x_shape: list[int]) -> tuple[int, int, int]:
        layout = self.op_input.layout_format
        if isinstance(layout, dict) and layout.get('input', {}).get('x') == ['b', 's', 'm', 'd']:
            return x_shape[0] * x_shape[1], x_shape[2], x_shape[3]
        if len(x_shape) == 4:
            return x_shape[0] * x_shape[1], x_shape[2], x_shape[3]
        return x_shape[0], x_shape[1], x_shape[2]

    @staticmethod
    def _dict_int(input_dict: dict, *keys, default=None) -> int:
        for key in keys:
            if key in input_dict:
                return int(input_dict[key])
        if default is not None:
            return int(default)
        raise ValueError(f"[TheoOp.{TheoHcPre.op_name}]: inputs dict missing one of keys: {keys}")

    def _parse_input_dict(self, input_dict: dict) -> dict[str, Any]:
        tok = self._dict_int(input_dict, 'tok', 't', 'seq', 'tokens')
        hc = self._dict_int(input_dict, 'hc', 'n')
        d = self._dict_int(input_dict, 'd', 'hidden_dim')
        return {
            'TOK': tok,
            'HC': hc,
            'D': d,
            'MIX_HC': (2 + hc) * hc,
            'HC_D': self._dict_int(input_dict, 'hc_d', default=hc * d),
            'HC_HC': hc * hc,
            'x_dtype': DType.from_str(input_dict['input_dtype']),
            'param_dtype': DType.from_str(input_dict.get('param_dtype', 'FLOAT32')),
            'y_dtype': DType.from_str(input_dict.get('output_dtype', input_dict['input_dtype'])),
            'aux_dtype': DType.from_str(input_dict.get('aux_dtype', 'FLOAT32')),
        }
