# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import ast

from core.backend.backend_entity.backend_logistic import VFEntity, OpEntity, ForEntity
from core.backend.backend_entity.ir_to_entity import backend_entity_build
from core.common.entity import DType, MemLoc
from core.frontend.dsl.parse.ir_builder_by_dsl import IrBuilder


def _collect_vf_entities(body):
    vf_entities = []
    for lg in body:
        if isinstance(lg, VFEntity):
            vf_entities.append(lg)
        elif hasattr(lg, "body") and isinstance(getattr(lg, "body"), list):
            vf_entities.extend(_collect_vf_entities(lg.body))
        elif hasattr(lg, "if_body"):
            vf_entities.extend(_collect_vf_entities(lg.if_body))
            else_body = getattr(lg, "else_body", None)
            if else_body:
                vf_entities.extend(_collect_vf_entities(else_body))
    return vf_entities


def test_vf_entity_keeps_for_entity_without_precomputing_loop_count():
    dsl_code = """
def vf_loop_demo(src: Tensor(shape=[16], dtype=fp16, mem_loc=UB),
                 dst: Tensor(shape=[16], dtype=fp16, mem_loc=UB)):
    with T.Task(name="task0", range=[1]) as ([t]):
        for i in range(4):
            T.TileOp.vf_begin(config={"vf_id": "seg0", "unroll": 2})
            T.TileOp.add(dst, src, src)
            T.TileOp.vf_end()
"""

    tree = ast.parse(dsl_code)
    builder = IrBuilder()
    ir = builder.build(tree, {"fp16": DType.FP16, "UB": MemLoc.UB})
    backend = backend_entity_build(ir, {"fp16": DType.FP16, "UB": MemLoc.UB})

    task = backend.task_dict["task0"]
    vf_entities = _collect_vf_entities(task.body)
    assert len(vf_entities) == 1
    assert len(vf_entities[0].body) == 1
    assert isinstance(vf_entities[0].body[0], OpEntity)


def test_vf_entity_supports_for_inside_vf_with_multiple_vec_ops():
    dsl_code = """
def vf_body_with_inner_for(src: Tensor(shape=[16], dtype=fp16, mem_loc=UB),
                           dst: Tensor(shape=[16], dtype=fp16, mem_loc=UB)):
    with T.Task(name="task0", range=[1]) as ([t]):
        T.TileOp.vf_begin(config={"vf_id": "seg_inner_for", "unroll": 2})
        for j in range(2):
            T.TileOp.add(dst, src, src)
        T.TileOp.mul(dst, dst, src)
        T.TileOp.vf_end()
"""

    tree = ast.parse(dsl_code)
    builder = IrBuilder()
    ir = builder.build(tree, {"fp16": DType.FP16, "UB": MemLoc.UB})
    backend = backend_entity_build(ir, {"fp16": DType.FP16, "UB": MemLoc.UB})

    task = backend.task_dict["task0"]
    vf_entities = _collect_vf_entities(task.body)
    assert len(vf_entities) == 1
    # VF body should keep structured for + sibling vec op before runtime expansion.
    assert len(vf_entities[0].body) == 2
    assert isinstance(vf_entities[0].body[0], ForEntity)
    assert isinstance(vf_entities[0].body[1], OpEntity)
