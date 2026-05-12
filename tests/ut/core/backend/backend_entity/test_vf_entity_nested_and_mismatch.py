# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import ast

import pytest

from core.backend.backend_entity.backend_logistic import VFEntity
from core.backend.backend_entity.ir_to_entity import backend_entity_build
from core.common.entity import DType, MemLoc
from core.frontend.dsl.parse.ir_builder_by_dsl import IrBuilder


def _build_backend(dsl_code: str, extra_ctx: dict | None = None):
    tree = ast.parse(dsl_code)
    builder = IrBuilder()
    base_ctx = {"fp16": DType.FP16, "UB": MemLoc.UB}
    if extra_ctx:
        base_ctx.update(extra_ctx)
    ir = builder.build(tree, base_ctx)
    return backend_entity_build(ir, base_ctx)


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


def test_vf_entity_is_collected_into_backend_op_list():
    dsl_code = """
def vf_seg(src: Tensor(shape=[16], dtype=fp16, mem_loc=UB),
           dst: Tensor(shape=[16], dtype=fp16, mem_loc=UB)):
    with T.Task(name="task0", range=[1]) as ([t]):
        T.TileOp.vf_begin(config={"vf_id": "seg0"})
        T.TileOp.add(dst, src, src)
        T.TileOp.vf_end()
    """

    backend = _build_backend(dsl_code)
    task = backend.task_dict["task0"]
    vf_entities = _collect_vf_entities(task.body)
    assert len(vf_entities) == 1
    assert len(vf_entities[0].body) == 1


def test_vf_begin_without_end_raises():
    dsl_code = """
def vf_mismatch(src: Tensor(shape=[16], dtype=fp16, mem_loc=UB),
                dst: Tensor(shape=[16], dtype=fp16, mem_loc=UB)):
    with T.Task(name="task0", range=[1]) as ([t]):
        T.TileOp.vf_begin(config={"vf_id": "seg0"})
        T.TileOp.add(dst, src, src)
"""

    with pytest.raises(ValueError, match="VF_BEGIN is not closed by VF_END"):
        _build_backend(dsl_code)


def test_vf_end_without_begin_raises():
    dsl_code = """
def vf_end_only(src: Tensor(shape=[16], dtype=fp16, mem_loc=UB),
                dst: Tensor(shape=[16], dtype=fp16, mem_loc=UB)):
    with T.Task(name="task0", range=[1]) as ([t]):
        T.TileOp.vf_end()
        T.TileOp.add(dst, src, src)
"""

    with pytest.raises(ValueError, match="VF_END appears without matching VF_BEGIN"):
        _build_backend(dsl_code)


def test_nested_vf_begin_raises():
    dsl_code = """
def vf_nested(src: Tensor(shape=[16], dtype=fp16, mem_loc=UB),
              dst: Tensor(shape=[16], dtype=fp16, mem_loc=UB)):
    with T.Task(name="task0", range=[1]) as ([t]):
        T.TileOp.vf_begin(config={"vf_id": "seg0"})
        T.TileOp.vf_begin(config={"vf_id": "seg1"})
        T.TileOp.add(dst, src, src)
        T.TileOp.vf_end()
        T.TileOp.vf_end()
"""

    with pytest.raises(ValueError, match="Nested VF_BEGIN"):
        _build_backend(dsl_code)


def test_nested_vf_begin_inside_for_raises():
    dsl_code = """
def vf_nested_in_for(src: Tensor(shape=[16], dtype=fp16, mem_loc=UB),
                     dst: Tensor(shape=[16], dtype=fp16, mem_loc=UB)):
    with T.Task(name="task0", range=[1]) as ([t]):
        T.TileOp.vf_begin(config={"vf_id": "outer"})
        for i in range(2):
            T.TileOp.vf_begin(config={"vf_id": "inner"})
            T.TileOp.add(dst, src, src)
            T.TileOp.vf_end()
        T.TileOp.vf_end()
"""
    with pytest.raises(ValueError, match="Nested VF_BEGIN"):
        _build_backend(dsl_code)
