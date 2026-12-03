"""Regression coverage for source SSA bindings, strided metadata and empty copies."""
from types import SimpleNamespace

import pytest

from api.operator_api.op_latency_predict import op_latency_predict

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.entity import DType, MemLoc
from core.frontend.adaptor.hivm import gm_address, local_address
from core.frontend.adaptor.hivm.hivm_parser import _scope_vector_function_lines
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder
from core.frontend.adaptor.mir_utils import TensorRef
from core.frontend.ir.mir.verifier import verify_module
from core.pipeline.hivm.hivm_to_eng_sim import hivm_to_eng_sim


def backend():
    return resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))


def operations(nodes):
    for node in nodes:
        if hasattr(node, 'op'):
            yield node
        for field in ('body', 'then_body', 'else_body'):
            yield from operations(getattr(node, field, []))


BOUND = """module {
 func.func @test(%src: memref<8xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %p = hivm.hir.pointer_cast(%c0) : memref<1xi32, #hivm.address_space<ub>>
 %dst = hivm.hir.pointer_cast(%c0) : memref<8xf32, #hivm.address_space<ub>>
 scf.for %i = %c0 to %c1 step %c1 {
   %50 = memref.load %p[%c0] : memref<1xi32, #hivm.address_space<ub>>
   %yes = arith.cmpi eq, %50, %c1 : i32
   scf.if %yes {
     hivm.hir.load ins(%src : memref<8xf32, #hivm.address_space<gm>>) outs(%dst : memref<8xf32, #hivm.address_space<ub>>)
   }
 }
 return
 }
}"""


@pytest.mark.parametrize('name', ['50', '%50'])
@pytest.mark.parametrize('value', [0, 1])
def test_original_nested_ssa_binding_reaches_execution(name, value):
    param = SimpleNamespace(input_dict={name: value})
    result = hivm_to_eng_sim(BOUND, backend(), param=param)
    assert result.data_transfer.get('GM_2_UB', 0) == value * 32
    assert param.input_dict == {name: value}


def test_bindings_survive_multiple_entry_functions():
    text = BOUND.replace('\n return\n }\n}', '\n return\n }\n')
    second = BOUND.split(' func.func', 1)[1].rsplit('}', 1)[0]
    text += ' func.func' + second.replace('@test', '@second') + '\n}'
    result = hivm_to_eng_sim(text, backend(), param=SimpleNamespace(input_dict={'%50': 1}))
    assert result.data_transfer['GM_2_UB'] == 64


@pytest.mark.parametrize('location', [MemLoc.UB, MemLoc.GM])
@pytest.mark.parametrize('grouped', [False, True])
def test_metadata_roundtrip_preserves_offset_strides_and_allocation(location, grouped):
    b = HIVMToIrBuilder('', SimpleNamespace(), backend())
    tensor = TensorRef('%source', ['n', 3], DType.FP32, location)
    if location == MemLoc.UB:
        tensor.physical_address = {'hivm_local_view': {
            'root': 'bank', 'byte_offset': 20, 'shape': ['n', 3], 'strides': [32, 4]}}
    else:
        tensor.physical_address = {'gm_allocation': 'allocation', 'gm_parameter': '%arg0',
                                  'gm_byte_offset': 20, 'byte_strides': [32, 4]}
    b.tensor_registry['%source'] = tensor
    names = ['%base', '%off', '%size0', '%size1', '%stride0', '%stride1']
    lhs = ', '.join(names)
    if grouped:
        lhs = '%meta:6'
        names = [f'%meta#{i}' for i in range(6)]
    b._parse_assignment(lhs + ' = memref.extract_strided_metadata %source : memref<?x3xf32> -> memref<f32>, index, index, index, index, index')
    assert b._parse_bound(names[1]) == 5
    assert b._parse_bound(names[2]) == 'n'
    assert b._parse_bound(names[4]) == 8
    space = 'ub' if location == MemLoc.UB else 'gm'
    b._handle_memref_reinterpret_cast('%restored',
        f'memref.reinterpret_cast {names[0]} to offset: [{names[1]}], sizes: [{names[2]}, {names[3]}], strides: [{names[4]}, {names[5]}] : memref<f32, #hivm.address_space<{space}>> to memref<?x3xf32, #hivm.address_space<{space}>>')
    restored = b.tensor_registry['%restored']
    assert restored.shape == ['n', 3]
    if location == MemLoc.UB:
        assert local_address.descriptor(restored) == local_address.descriptor(tensor)
    else:
        assert gm_address.descriptor(restored) == gm_address.descriptor(tensor)


def test_metadata_grouped_results_are_scoped_without_merging_projections():
    lines = ['scf.for %i = %c0 to %c1 step %c1 {',
             '%base, %off, %sizes:2, %strides:2 = memref.extract_strided_metadata %v : memref<2x3xf32> -> memref<f32>, index, index, index, index, index',
             '%x = arith.addi %sizes#0, %sizes#1 : index', '}']
    scoped = _scope_vector_function_lines(lines)
    assert '%sizes__region1:2' in scoped[1]
    assert '%sizes__region1#0, %sizes__region1#1' in scoped[2]


@pytest.mark.parametrize('size,expected', [('0', 0), ('4', 1), ('%n', 1), ('-1', 1)])
def test_only_proven_empty_copy_removed_and_sync_kept(size, expected):
    text = """module {
 func.func @test() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>} {
 %c0 = arith.constant 0 : index
 %src = hivm.hir.pointer_cast(%c0) : memref<8xf32, #hivm.address_space<ub>>
 %dst = hivm.hir.pointer_cast(%c0) : memref<8xf32, #hivm.address_space<ub>>
 %a = memref.subview %src[0] [SIZE] [1] : memref<8xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
 %b = memref.subview %dst[0] [SIZE] [1] : memref<8xf32, #hivm.address_space<ub>> to memref<?xf32, strided<[1]>, #hivm.address_space<ub>>
 hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
 hivm.hir.copy ins(%a : memref<?xf32, #hivm.address_space<ub>>) outs(%b : memref<?xf32, #hivm.address_space<ub>>)
 hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
 return
 }
}""".replace('SIZE', size)
    module = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    ops = list(operations(module.funcs[0].body))
    assert sum(op.op == 'ts.copy' for op in ops) == expected
    assert [op.op for op in ops if op.op in ('ts.set_flag', 'ts.wait_flag')] == ['ts.set_flag', 'ts.wait_flag']
    if size in ('0', '4'):
        verify_module(module)


def test_selected_local_metadata_preserves_both_allocation_roots():
    b = HIVMToIrBuilder('', SimpleNamespace(), backend())
    source = TensorRef('%source', [2], DType.FP32, MemLoc.UB)
    source.physical_address = {'hivm_local_view': {'selection': ('which',
        {'root': 'a', 'byte_offset': 8, 'shape': [2], 'strides': [4]},
        {'root': 'b', 'byte_offset': 16, 'shape': [2], 'strides': [8]})}}
    b.tensor_registry['%source'] = source
    b._parse_assignment('%base, %off, %size, %stride = memref.extract_strided_metadata %source : memref<2xf32> -> memref<f32>, index, index, index')
    base = local_address.descriptor(b.tensor_registry['%base'])
    assert base['selection'][1]['root'] == 'a'
    assert base['selection'][2]['root'] == 'b'
    assert base['selection'][1]['byte_offset'] == base['selection'][2]['byte_offset'] == 0
    assert b._parse_bound('%size') == 2


def test_metadata_result_count_is_checked():
    b = HIVMToIrBuilder('', SimpleNamespace(), backend())
    b.tensor_registry['%source'] = TensorRef('%source', [4], DType.FP32, MemLoc.UB)
    with pytest.raises(ValueError, match='result count'):
        b._parse_assignment('%base, %offset = memref.extract_strided_metadata %source : memref<4xf32> -> memref<f32>, index')


def test_public_api_keeps_source_ssa_case(tmp_path):
    source = tmp_path / 'case_sensitive.hivm.mlir'
    source.write_text(BOUND.replace('%50', '%LoadedValue'))
    result = op_latency_predict({
        'op_name': 'HIVM', 'backend_type': 'eng',
        'input_dict': {'%LoadedValue': 1},
        'target': {'type': 'builtin', 'arch': '910B1'},
        'extra_param': {'hivm_path': str(source)},
    })
    assert 'error' not in result, result
    assert result['tiling_info']['event_summary']['op_counts']['copy'] == 1
