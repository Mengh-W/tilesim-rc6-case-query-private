"""Explicit VF memory barriers survive DSL, backend and VFSim conversion."""
import pytest

from tilesim import T
from core.backend.evaluation.duration_provider import _bind_vf_segment
from core.backend.vf_costmodel.entity import VfLoopEntity, VfMembarEntity, VfSegmentEntity
from core.backend.vf_costmodel.vf_program import (
    vf_ir_to_vfsim_program, vf_segment_to_entity,
)
from core.common.entity import VfMembarType
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.vf.vf_ir import VfMembarOp


@T.prim_func
def _kernel():
    with T.task("vec", grid=(1,), core_type="AIV"):
        buf = T.alloc.ub((64,), "float32")
        reg = T.alloc.reg((64,), "float32")
        with T.vf(has_barrier=False):
            T.vinst.vsts(buf, reg)
            T.membar("VST_VLD")
            for i in T.serial(2):
                T.vinst.vlds(reg, buf)
                T.membar(barrier="VLD_VST")
                T.vinst.vsts(buf, reg)


def test_membar_retains_order_and_type_through_the_full_conversion():
    task = dsl_to_mir(_kernel).funcs[0].body[0]
    op = next(n for n in task.body if getattr(n, "op", None) == "ts.vf")
    segment = _bind_vf_segment(op.attrs["_vf_root"], {"i": 0})
    assert isinstance(segment.body[1], VfMembarOp)
    entity = vf_segment_to_entity(segment)
    assert entity.body[1].barrier is VfMembarType.VST_VLD
    assert entity.body[2].body[1].barrier is VfMembarType.VLD_VST

    program = vf_ir_to_vfsim_program(entity)
    assert program.config["has_barrier"] is False
    assert program.body[0].op == "VSTS"
    assert program.body[1].barrier == "VST_VLD"
    loop = program.body[2]
    assert loop.count == 2
    assert loop.body[0].op == "VLDS"
    assert loop.body[1].barrier == "VLD_VST"
    assert loop.body[2].op == "VSTS"
    assert set(entity.values) == {"buf", "reg"}


@pytest.mark.parametrize("barrier", list(VfMembarType))
def test_barrier_only_loop_is_not_filtered_as_empty(barrier):
    segment = VfSegmentEntity(body=[VfLoopEntity(count=2, body=[VfMembarEntity(barrier)])])
    assert vf_ir_to_vfsim_program(segment).body[0].body[0].barrier == barrier.value


@pytest.mark.parametrize("node_type", [VfMembarEntity, VfMembarOp])
def test_membar_requires_an_explicit_enum(node_type):
    with pytest.raises(TypeError, match="VfMembarType"):
        node_type("unsupported")


@T.prim_func
def _invalid_type():
    with T.task("vec", grid=(1,), core_type="AIV"):
        with T.vf():
            T.membar("invalid")


@T.prim_func
def _invalid_arguments():
    with T.task("vec", grid=(1,), core_type="AIV"):
        with T.vf():
            T.membar("VST_VLD", barrier="VLD_VST")


@pytest.mark.parametrize("kernel", [_invalid_type, _invalid_arguments])
def test_invalid_dsl_barrier_is_rejected(kernel):
    with pytest.raises(ValueError):
        dsl_to_mir(kernel)
