"""The DSL supplies scalar operands before the VFSim interface boundary."""
import pytest
from tilesim import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.vf_costmodel.vf_program import vf_segment_to_entity, vf_ir_to_vfsim_program
from vfsimulator import program_to_canonical, StorageKind


@T.prim_func
def _scalar_kernel():
    with T.task('vec', grid=(1,), core_type='AIV'):
        reg = T.alloc.reg((64,), 'float32')
        with T.vf():
            T.vinst.vdup(reg, scalar=1.0)
            T.vinst.vmuls(reg, reg, scalar=-0.5)
            T.vinst.vadds(reg, reg, scalar=0.000001)


def test_scalar_values_are_typed_inputs_and_not_tensor_effects():
    task = dsl_to_mir(_scalar_kernel).funcs[0].body[0]
    op = next(n for n in task.body if getattr(n, 'op', None) == 'ts.vf')
    assert op.effects == []
    entity = vf_segment_to_entity(op.attrs['_vf_root'])
    assert entity.body[0].src == ['1.0']
    assert entity.body[1].src == ['reg', '-0.5']
    program = vf_ir_to_vfsim_program(entity)
    assert program.values['-0.5'].storage is StorageKind.SCALAR
    canonical = program_to_canonical(program)
    assert len(canonical.context[0].inputs) == 1
    assert len(canonical.context[1].inputs) == 2


@T.prim_func
def _missing_scalar():
    with T.task('vec', grid=(1,), core_type='AIV'):
        reg = T.alloc.reg((64,), 'float32')
        with T.vf():
            T.vinst.vmuls(reg, reg)


def test_missing_scalar_is_rejected_at_input_layer():
    with pytest.raises(ValueError, match='explicit scalar'):
        dsl_to_mir(_missing_scalar)


def test_cce_scalar_is_forwarded_and_missing_scalar_rejected(monkeypatch):
    from core.arch.loader import load_arc_config
    from core.backend.tile_op_costmodel.entity import CceInst, TileOpLatency
    from core.common.vinst import VInst
    from core.common.entity import DType
    import core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel as cce
    seen = []
    def predict(segment, *args):
        seen.append(segment)
        program_to_canonical(vf_ir_to_vfsim_program(segment))
        return TileOpLatency(cycles=1, latency=0, unit_latency={})
    monkeypatch.setattr(cce, 'predict_vf_latency', predict)
    config = load_arc_config('950PR_9599')
    cce._a5_vf_cycles(config, CceInst(VInst.VMULS, DType.FP32, args={'scalar': 0.5}), 1)
    assert seen[0].body[0].body[0].attrs == {'scalar': 0.5}
    with pytest.raises(ValueError, match='requires scalar'):
        cce._a5_vf_cycles(config, CceInst(VInst.VMULS, DType.FP32), 1)


@T.prim_func
def _views():
    with T.task('vec', grid=(1,), core_type='AIV'):
        buf = T.alloc.ub((8, 16), 'float32')
        reg = T.alloc.reg((4,), 'float32')
        with T.vf():
            T.vinst.vlds(reg, buf[1:3, 2:6])
            T.vinst.vlds(reg, buf[4:6, 2:6])


def test_distinct_views_keep_source_names_and_allocation_row_stride():
    from core.backend.evaluation.duration_provider import _bind_vf_segment
    task = dsl_to_mir(_views).funcs[0].body[0]
    op = next(n for n in task.body if getattr(n, 'op', None) == 'ts.vf')
    entity = vf_segment_to_entity(_bind_vf_segment(op.attrs['_vf_root'], {'unused': 0}))
    assert entity.body[0].src == ['buf[1:3, 2:6]']
    assert entity.body[1].src == ['buf[4:6, 2:6]']
    canonical = program_to_canonical(vf_ir_to_vfsim_program(entity))
    assert [n.inputs[0].memory_access.offset.constant for n in canonical.context] == [18, 66]
    assert len(canonical.storage_objects) == 1


@T.prim_func
def _loop_view():
    with T.task('vec', grid=(1,), core_type='AIV'):
        buf = T.alloc.ub((8, 16), 'float32')
        reg = T.alloc.reg((4,), 'float32')
        with T.vf():
            for row in T.serial(2):
                T.vinst.vlds(reg, buf[row:row + 1, 2:6])


def test_vf_local_index_survives_outer_environment_binding():
    from core.backend.evaluation.duration_provider import _bind_vf_segment
    task = dsl_to_mir(_loop_view).funcs[0].body[0]
    op = next(n for n in task.body if getattr(n, 'op', None) == 'ts.vf')
    entity = vf_segment_to_entity(_bind_vf_segment(op.attrs['_vf_root'], {'row': 7}))
    canonical = program_to_canonical(vf_ir_to_vfsim_program(entity))
    access = canonical.context[0].body[0].inputs[0].memory_access
    assert access.offset.constant == 2
    assert access.offset.terms[0].variable_id == 'row'
    assert access.offset.terms[0].coefficient == 16
