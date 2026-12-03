"""Exercise DSL syntax through the real VFSim Catalog, not a prediction stub."""
import pytest
from tilesim import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.backend.vf_costmodel.vf_program import vf_segment_to_entity, vf_ir_to_vfsim_program
from vfsimulator import program_to_canonical, predict_from_program, StorageKind

KIND = T.define_symbol(1)


def test_strided_pipe_view_reaches_vfsim_with_slot_relative_addresses(tmp_path):
    @T.prim_func
    def kernel():
        p = T.QueuePipe(shape=(4, 128), dtype="float32", mem_loc="UB")
        with T.task("vf", grid=(1,)) as i:
            p.pop(i)
            view = p.view(shape=(4, 128), dtype="float16", strides=(192, 1))
            rows = view[1:4, :]
            reg = T.alloc.reg((128,), "float16")
            with T.vf():
                for row in T.serial(2):
                    T.vinst.vlds(reg, rows[row:row + 1, 0:128])
                    T.vinst.vsts(rows[row:row + 1, 64:128], reg)

    task = dsl_to_mir(kernel).funcs[0].body[0]
    program = vf_ir_to_vfsim_program(task.body[-1].attrs["_vf_root"])
    load, store = program_to_canonical(program).context[0].body
    read, write = load.inputs[0].memory_access, store.outputs[0].memory_access
    assert (read.offset.constant, write.offset.constant) == (192, 256)
    for access in (read, write):
        term, = access.offset.terms
        assert (term.variable_id, term.coefficient) == ("row", 192)
    assert predict_from_program(program, out_dir=tmp_path, dump_results=False)["cycles"] > 0


@T.prim_func
def constexpr_cast():
    with T.task('vec', grid=(1,), core_type='AIV'):
        source = T.alloc.ub((64,), 'int64')
        output = T.alloc.ub((64,), 'int32')
        wide = T.alloc.reg((32,), 'int64')
        narrow = T.alloc.reg((64,), 'int32')
        with T.vf():
            if KIND == 1:
                T.vinst.vlds(wide, source)
                T.vinst.vcvt_s64_to_s32(narrow, wide)
            else:
                T.vinst.vdup(narrow, scalar=0)
            T.vinst.vsts(output, narrow)


@pytest.mark.parametrize('kind,expected', [(1, ['VLDS', 'VCVT_S64_TO_S32', 'VSTS']),
                                           (0, ['VDUP', 'VSTS'])])
def test_constexpr_selects_only_reachable_instructions(kind, expected, tmp_path):
    task = dsl_to_mir(constexpr_cast, {'KIND': kind}).funcs[0].body[0]
    vf = next(n for n in task.body if getattr(n, 'op', None) == 'ts.vf')
    entity = vf_segment_to_entity(vf.attrs['_vf_root'])
    assert [node.name for node in entity.body] == expected
    program = vf_ir_to_vfsim_program(entity)
    assert predict_from_program(program, out_dir=tmp_path, dump_results=False)['cycles'] > 0


@T.prim_func
def runtime_conditional():
    with T.task('vec', grid=(2,), core_type='AIV') as core:
        reg = T.alloc.reg((64,), 'float32')
        with T.vf():
            if core == 0:
                T.vinst.vdup(reg, scalar=1.0)


def test_runtime_conditional_does_not_silently_select_a_vf_branch():
    with pytest.raises(NotImplementedError, match='must resolve at lowering time'):
        dsl_to_mir(runtime_conditional)


@T.prim_func
def masked_cast():
    with T.task('vec', grid=(1,), core_type='AIV'):
        src = T.alloc.ub((128,), 'float16')
        out = T.alloc.ub((128,), 'float32')
        half = T.alloc.reg((128,), 'float16')
        reg = T.alloc.reg((64,), 'float32')
        mask = T.alloc.reg((64,), dtype='bool', storage='PredicateRegister')
        count = T.scalar(127, dtype='uint32')
        with T.vf():
            for i in T.serial(2):
                T.vinst.plt((mask, count), count, form='b32')
                T.vinst.vlds(half, src[i * 64:i * 64 + 64], catalog_mode='UNPK_B16')
                T.vinst.vcvt_f16_to_f32(reg, half, mask)
                T.vinst.vmuls(reg, reg, predicate=mask, scalar=0.5)
                T.vinst.vsts(out[i * 64:i * 64 + 64], reg, mask)


def test_multi_result_scalar_and_predicate_reach_vfsim(tmp_path):
    task = dsl_to_mir(masked_cast).funcs[0].body[0]
    vf = next(n for n in task.body if getattr(n, 'op', None) == 'ts.vf')
    entity = vf_segment_to_entity(vf.attrs['_vf_root'])
    program = vf_ir_to_vfsim_program(entity)
    assert program.body[0].body[0].dst == ['mask', 'count']
    assert program.values['count'].storage is StorageKind.SCALAR
    assert program.values['mask'].storage is StorageKind.PREDICATE_REGISTER
    canonical = program_to_canonical(program)
    plt, load, cast, muls, store = canonical.context[0].body
    assert len(plt.outputs) == 2
    assert canonical.values[plt.outputs[1].value_id].storage is StorageKind.SCALAR
    assert cast.inputs[-1].value_id == plt.outputs[0].value_id
    assert muls.inputs[-1].value_id == plt.outputs[0].value_id
    assert store.inputs[-1].value_id == plt.outputs[0].value_id
    assert predict_from_program(program, out_dir=tmp_path, dump_results=False)['cycles'] > 0


@T.prim_func
def untyped_predicate():
    with T.task('vec', grid=(1,), core_type='AIV'):
        reg = T.alloc.reg((64,), 'float32')
        mask = T.alloc.reg((64,), 'bool')
        with T.vf():
            T.vinst.vmuls(reg, reg, scalar=1.0, predicate=mask)


def test_ordinary_boolean_register_cannot_silently_become_predicate():
    with pytest.raises(ValueError, match='PredicateRegister'):
        dsl_to_mir(untyped_predicate)


@T.prim_func
def scalar_declaration_in_loop():
    with T.task('vec', grid=(1,), core_type='AIV'):
        mask = T.alloc.reg((64,), dtype='bool', storage='PredicateRegister')
        with T.vf():
            for i in T.serial(2):
                count = T.scalar(127, dtype='uint32')
                T.vinst.plt((mask, count), count, form='b32')


def test_scalar_declaration_preserves_dependencies_without_initialization():
    task = dsl_to_mir(scalar_declaration_in_loop).funcs[0].body[0]
    vf = next(n for n in task.body if getattr(n, 'op', None) == 'ts.vf')
    root = vf.attrs['_vf_root']
    # The source expression stays frontend-only. There is no per-iteration
    # assignment/reset instruction; callers cannot rely on numerical init.
    assert len(root.body) == 1
    assert len(root.body[0].body) == 1
    assert root.body[0].body[0].src[0].attrs['expr'] == 127
    program = vf_ir_to_vfsim_program(vf_segment_to_entity(root))
    assert not program.params
    assert program.values['count'].storage is StorageKind.SCALAR
    assert program.values['count'].dtype == 'uint32'
    instruction = program.body[0].body[0]
    assert instruction.op == 'PLT'
    assert instruction.src == ['count']
    assert instruction.dst == ['mask', 'count']
    canonical = program_to_canonical(program)
    assert len(canonical.context[0].body) == 1
