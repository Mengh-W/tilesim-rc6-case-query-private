# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import theo_addmm

@op_registry.register(OpType.AddMM, BackendType.THEO)
class TheoAddMm(TheoreticalOperator):
    operator_dsl = theo_addmm

    def _input_check(self):
        """3个输入分别为self、mat1、mat2。计算公式：βself + α(mat1@mat2)"""
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError("[TheoOp.addMm]: inputs len must be 3")

        ma_size, ka_size = input_shapes[1]
        kb_size, nb_size = input_shapes[2]
        mc_size, nc_size = output_shapes[0]

        if ka_size != kb_size:
            nb_size, kb_size = input_shapes[2]

        if ma_size != mc_size:
            raise ValueError("[TheoOp.addMm]: m dim do not match")
        if ka_size != kb_size:
            raise ValueError("[TheoOp.addMm]: k dim do not match")
        if nb_size != nc_size:
            raise ValueError("[TheoOp.addMm]: n dim do not match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        ma_size, ka_size = input_shapes[1]
        kb_size, nb_size = input_shapes[2]

        # B矩阵没有转置
        if ka_size != kb_size and nb_size == ka_size:
            nb_size, kb_size = input_shapes[2]

        dynamic_shape = {
            'm': ma_size,
            'k': ka_size,
            'n': nb_size,
            'd_type': self.op_input.input_dtypes[0]
        }
        return dynamic_shape
