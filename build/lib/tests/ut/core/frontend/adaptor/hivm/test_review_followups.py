"""PR review regressions through the HiVM simulation entry point."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder
from core.frontend.ir.mir.verifier import verify_module
from core.pipeline.hivm.hivm_to_eng_sim import hivm_to_eng_sim
from core.pipeline.mir_to_eng import mir_module_to_eng_sim
from tests.ut.core.frontend.adaptor.hivm.test_hivm_vector_ops import backend, mem, module, ops


def test_range_defaults_offset_and_prices_work():
    text = module(f'hivm.hir.varange strides[%c1] outs(%c : {mem(dtype="i32")})', dict(c=mem(dtype='i32')))
    mir = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    node = next(n for n in ops(mir.funcs[0].body) if n.op == 'ts.range')
    assert node.attrs['start'] == 0 and node.attrs['step'] == 1
    assert hivm_to_eng_sim(text, backend(), param=SimpleNamespace()).aiv_vec_time > 0


def test_multidimensional_range_is_not_a_fake_ssa():
    text = module(f'hivm.hir.varange offset[%c0] strides[%c1, %c3] outs(%c : {mem("4x4", "i32")})', dict(c=mem('4x4', 'i32')))
    with pytest.raises(NotImplementedError, match='multiple strides'):
        hivm_to_eng_sim(text, backend(), param=SimpleNamespace())


def test_transpose_actual_branch_status_is_enforced():
    text = module(f'hivm.hir.vtranspose ins(%a : {mem("16x16")}) outs(%c : {mem("16x16")}) permutation = [1, 0]', dict(a=mem('16x16'), c=mem('16x16')))
    result = hivm_to_eng_sim(text, backend(), param=SimpleNamespace())
    assert result.tuning_result['diagnostics']['costmodel']['non_real_status_count'] > 0
    strict = replace(backend(), eval_config=replace(backend().eval_config, strict_costmodel_status=True, copy_overlap=False))
    with pytest.raises(RuntimeError, match='Non-real costmodel status'):
        hivm_to_eng_sim(text, strict, param=SimpleNamespace())


def control_text(roundtrips, offset, stride):
    lines = ['%view = memref.reinterpret_cast %control to offset: [' + str(offset) + '], sizes: [2], strides: [' + str(stride) + '] : memref<4xi32, #hivm.address_space<gm>> to memref<2xi32, #hivm.address_space<gm>>']
    source = '%view'
    for i in range(roundtrips):
        lines += [f'%base{i}, %off{i}, %size{i}, %stride{i} = memref.extract_strided_metadata {source} : memref<2xi32, #hivm.address_space<gm>> -> memref<i32, #hivm.address_space<gm>>, index, index, index',
                  f'%view{i} = memref.reinterpret_cast %base{i} to offset: [%off{i}], sizes: [%size{i}], strides: [%stride{i}] : memref<i32, #hivm.address_space<gm>> to memref<2xi32, #hivm.address_space<gm>>']
        source = f'%view{i}'
    return '''module {
func.func @test(%control: memref<4xi32, #hivm.address_space<gm>>, %src: memref<8xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%dst = hivm.hir.pointer_cast(%c0) : memref<8xf32, #hivm.address_space<ub>>
''' + '\n'.join(lines) + f'''
%n = memref.load {source}[%c1] : memref<2xi32, #hivm.address_space<gm>>
scf.for %i = %c0 to %n step %c1 {{
hivm.hir.load ins(%src : memref<8xf32, #hivm.address_space<gm>>) outs(%dst : memref<8xf32, #hivm.address_space<ub>>)
}}
return
}}
}}'''


@pytest.mark.parametrize('roundtrips', [0, 1, 2])
@pytest.mark.parametrize('offset,stride,expected', [(0, 1, 2), (1, 2, 4)])
def test_control_data_metadata_roundtrip(roundtrips, offset, stride, expected):
    result = hivm_to_eng_sim(control_text(roundtrips, offset, stride), backend(),
                             param=SimpleNamespace(tensor_data={'%control': [9, 2, 7, 4]}))
    assert result.data_transfer['GM_2_UB'] == expected * 32
    assert result.tuning_result['event_summary']['op_counts']['copy'] == expected


def indexed_text(index_shape='16', index_dtype='i32'):
    f, i = mem(), mem(index_shape, index_dtype)
    text = module(f'''hivm.hir.load ins(%gvalues : memref<16xf32, #hivm.address_space<gm>>) outs(%a : {f})
hivm.hir.load ins(%gindices : memref<{index_shape}x{index_dtype}, #hivm.address_space<gm>>) outs(%b : {i})
hivm.hir.vreduce <max_with_index_left> ins(%a : {f}) indices(%b : {i}) outs(%v, %idx : {mem('1')}, {mem('1', 'i32')}) reduce_dims = [0]''', dict(a=f, b=i, v=mem('1'), idx=mem('1', 'i32')))
    text = text.replace('@vectors()', f'@vectors(%gvalues: memref<16xf32, #hivm.address_space<gm>>, %gindices: memref<{index_shape}x{index_dtype}, #hivm.address_space<gm>>)')
    # Independent UB addresses make the missing indices RAW edge observable.
    text = text.replace('%b = hivm.hir.pointer_cast(%c0)', '%b = hivm.hir.pointer_cast(%c128)').replace('%c1 =', '%c128 = arith.constant 128 : index\n%c1 =')
    return text


def test_indexed_reduce_preserves_input_and_waits_for_both_loads(monkeypatch):
    original = MirCostModelDurationProvider._predict_with_selection
    observed = []

    def record(self, tile_op, event):
        if tile_op.opcode == TileOpCode.REDUCE_MAX_WITH_INDEX:
            observed.append(tile_op)
        return original(self, tile_op, event)

    monkeypatch.setattr(MirCostModelDurationProvider, '_predict_with_selection', record)
    text = indexed_text()
    mir = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    verify_module(mir)
    node = next(n for n in ops(mir.funcs[0].body) if n.op == 'ts.reduce_max_with_index')
    assert len(node.inputs) == 2 and node.inputs[1].name == '%b'
    assert len([e for e in node.effects if e.reads]) == 2
    result = hivm_to_eng_sim(text, backend(), param=SimpleNamespace())
    copies = [e for e in result.trace if e['op'] == 'copy']
    reduce = next(e for e in result.trace if e['op'] == 'reduce_max_with_index')
    assert reduce['start'] >= max(e['end'] for e in copies)
    assert {e['event_id'] for e in copies} <= {
        p['event_id'] for p in reduce['predecessors'] if p['kind'] == 'raw'}
    assert observed and len(observed[0].i_operand) == 2


@pytest.mark.parametrize('shape,dtype', [('8', 'i32'), ('16', 'f32'), ('16', 'i64')])
def test_indexed_reduce_rejects_invalid_labels(shape, dtype):
    with pytest.raises(ValueError, match='indices.*(shape|dtype)'):
        hivm_to_eng_sim(indexed_text(shape, dtype), backend(), param=SimpleNamespace())


def test_legacy_transpose_keeps_strict_behavior():
    text = module(f'hivm.hir.vtranspose ins(%a : {mem("16x16")}) outs(%c : {mem("16x16")}) permutation = [1, 0]', dict(a=mem('16x16'), c=mem('16x16')))
    strict = replace(backend(), eval_config=replace(backend().eval_config, strict_costmodel_status=True, copy_overlap=False))
    mir = HIVMToIrBuilder(text, SimpleNamespace(), strict).parse_mir()
    node = next(n for n in ops(mir.funcs[0].body) if n.op == 'ts.transpose')
    node.attrs['permutation'] = None
    result = mir_module_to_eng_sim(mir, strict)
    assert result.tuning_result['diagnostics']['costmodel']['non_real_status_count'] == 0


def test_indexed_reduce_arity_is_verified_in_shared_mir():
    mir = HIVMToIrBuilder(indexed_text(), SimpleNamespace(), backend()).parse_mir()
    node = next(n for n in ops(mir.funcs[0].body) if n.op == 'ts.reduce_max_with_index')
    node.inputs.append(node.inputs[0])
    with pytest.raises(ValueError, match='input count mismatch'):
        verify_module(mir)
