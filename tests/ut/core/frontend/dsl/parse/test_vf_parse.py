# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import ast

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.dsl.parse.ir_builder_by_dsl import IrBuilder


def test_vf_begin_end_parse_to_opcodes():
    dsl_code = """
def vf_demo(src: Tensor(shape=[16], dtype=fp16, mem_loc=UB),
            dst: Tensor(shape=[16], dtype=fp16, mem_loc=UB)):
    T.TileOp.vf_begin(config={"vf_id": "seg0", "unroll": 2})
    T.TileOp.add(dst, src, src)
    T.TileOp.vf_end()
"""

    tree = ast.parse(dsl_code)
    builder = IrBuilder()
    ir = builder.build(tree, {"fp16": DType.FP16, "UB": MemLoc.UB})

    ops = ir.ops
    codes = []
    for lg in ops:
        if hasattr(lg, "return_body_ops"):
            for op in lg.return_body_ops():
                codes.append(op.op_code)

    assert TileOpCode.VF_BEGIN in codes
    assert TileOpCode.VF_END in codes
