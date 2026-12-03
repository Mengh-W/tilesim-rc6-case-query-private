from core.frontend.adaptor.hivm.vf_lowering import _hivm_vf_formal_memory
"""Rank-only UB views preserve buffer selection and VF byte origins."""
from core.common.entity import DType, MemLoc
from core.frontend.adaptor.mir_utils import TensorRef, tensor_to_region
from core.frontend.adaptor.hivm.vf_memory import vector_memory_effects
from tests.ut.core.frontend.adaptor.hivm.test_hivm_shape_semantics import builder
import pytest


@pytest.mark.parametrize('offset', [0, 4, 'bank * 4'])
def test_collapse_expand_preserves_bank_and_formal_address(offset):
    b = builder()
    source = TensorRef('bank', [4, 2048], DType.FP16, MemLoc.UB, offsets=[offset, 0])
    b.tensor_registry['%src'] = source
    b._handle_memref_reshape('%flat', 'memref.collapse_shape %src [[0, 1]] : memref<4x2048xf16, #hivm.address_space<ub>> into memref<8192xf16, #hivm.address_space<ub>>')
    b._handle_memref_reshape('%expanded', 'memref.expand_shape %flat [[0, 1]] output_shape [4, 2048] : memref<8192xf16, #hivm.address_space<ub>> into memref<4x2048xf16, #hivm.address_space<ub>>')
    for name in ('%flat', '%expanded'):
        tensor = b.tensor_registry[name]
        region = tensor_to_region(tensor)
        assert region.base == 'bank'
        assert region.attrs['hivm_dependency_view'] == {'offsets': (offset, 0), 'sizes': (4, 2048)}
        address = _hivm_vf_formal_memory(tensor, {})
        assert address == _hivm_vf_formal_memory(source, {})
    assert tensor_to_region(b.tensor_registry['%flat']).sizes == (8192,)


POST_STORE = '''
%zero = llvm.mlir.constant(0 : i32) : i32
%one = llvm.mlir.constant(1 : i32) : i32
%count = llvm.mlir.constant(4 : i32) : i32
%undef = llvm.mlir.undef : !llvm.ptr<6>
%result:2 = scf.for %i = %zero to %count step %one iter_args(%align = %init, %ptr = %undef) -> (vector<32xi8>, !llvm.ptr<6>) : i32 {
 %v = "hivm_regbaseintrins.intr.hivm.vldsx1"(%input) : (!llvm.ptr<6>) -> vector<64xf32>
 %post = "hivm_regbaseintrins.intr.hivm.vstus.post.f32"(%v, %output, %one, %align) : (vector<64xf32>, !llvm.ptr<6>, i32, vector<32xi8>) -> !llvm.struct<(vector<32xi8>, ptr<6>)>
 %a = llvm.extractvalue %post[0] : !llvm.struct<(vector<32xi8>, ptr<6>)>
 %p = llvm.extractvalue %post[1] : !llvm.struct<(vector<32xi8>, ptr<6>)>
 scf.yield %a, %p : vector<32xi8>, !llvm.ptr<6>
}
"hivm_regbaseintrins.intr.hivm.vstas"(%result#0, %result#1, %zero, %zero) : (vector<32xi8>, !llvm.ptr<6>, i32, i32) -> ()
'''


def test_post_store_loop_result_points_to_output():
    assert vector_memory_effects(POST_STORE.splitlines(), ['%input', '%output']) == {'%input': ['read'], '%output': ['write']}


@pytest.mark.parametrize('change', ['zero_trip', 'unknown_trip', 'first_iteration_read'])
def test_unknown_pointer_cannot_be_hidden_by_loop_store(change):
    source = POST_STORE
    if change == 'zero_trip':
        source = source.replace('constant(4', 'constant(0')
    elif change == 'unknown_trip':
        source = source.replace('to %count', 'to %unknown')
    else:
        source = source.replace('vldsx1"(%input)', 'vldsx1"(%ptr)')
    assert vector_memory_effects(source.splitlines(), ['%input', '%output']) is None


def test_partial_zero_origin_subview_retains_whole_selected_bank():
    b = builder()
    b.tensor_registry['%src'] = TensorRef('bank', [8192], DType.FP16, MemLoc.UB, offsets=[8192])
    b._handle_memref_reshape('%expanded', 'memref.expand_shape %src [[0, 1]] output_shape [4, 2048] : memref<8192xf16, #hivm.address_space<ub>> into memref<4x2048xf16, #hivm.address_space<ub>>')
    b._handle_memref_subview('%partial', 'memref.subview %expanded[0, 0] [2, 1024] [1, 1] : memref<4x2048xf16, #hivm.address_space<ub>> to memref<2x1024xf16, #hivm.address_space<ub>>')
    region = tensor_to_region(b.tensor_registry['%partial'])
    assert region.sizes == (2, 1024)
    assert region.attrs['hivm_dependency_view'] == {'offsets': (8192,), 'sizes': (8192,)}
    from core.backend.evaluation.evaluator import EventEvaluator
    previous = tensor_to_region(TensorRef('bank', [8192], DType.FP16, MemLoc.UB, offsets=[0]))
    reused = tensor_to_region(b.tensor_registry['%src'])
    assert not EventEvaluator._may_overlap_same_storage(region, previous)
    assert EventEvaluator._may_overlap_same_storage(region, reused)


def test_cast_after_reshape_retains_bank():
    b = builder()
    b.tensor_registry['%src'] = TensorRef('bank', [4, 2048], DType.FP16, MemLoc.UB, offsets=[4, 0])
    b._handle_memref_reshape('%flat', 'memref.collapse_shape %src [[0, 1]] : memref<4x2048xf16, #hivm.address_space<ub>> into memref<8192xf16, #hivm.address_space<ub>>')
    b._handle_memref_cast('%cast', 'memref.cast %flat : memref<8192xf16, #hivm.address_space<ub>> to memref<?xf16, #hivm.address_space<ub>>')
    region = tensor_to_region(b.tensor_registry['%cast'])
    assert region.attrs['hivm_dependency_view'] == {'offsets': (4, 0), 'sizes': (4, 2048)}
    assert _hivm_vf_formal_memory(b.tensor_registry['%cast'], {})['byte_offset'] == 16384


@pytest.mark.parametrize('offset,stride', [('unknown', 1), (1, 2)])
def test_nonzero_or_strided_subview_does_not_claim_disjointness(offset, stride):
    b = builder()
    b.tensor_registry['%src'] = TensorRef('bank', [8192], DType.FP16, MemLoc.UB, offsets=[8192])
    b._handle_memref_reshape('%expanded', 'memref.expand_shape %src [[0, 1]] output_shape [4, 2048] : memref<8192xf16, #hivm.address_space<ub>> into memref<4x2048xf16, #hivm.address_space<ub>>')
    b._handle_memref_subview('%partial', f'memref.subview %expanded[{offset}, 0] [1, 1024] [{stride}, 1] : memref<4x2048xf16, #hivm.address_space<ub>> to memref<1x1024xf16, #hivm.address_space<ub>>')
    from core.backend.evaluation.evaluator import EventEvaluator
    assert EventEvaluator._may_overlap_same_storage(tensor_to_region(b.tensor_registry['%partial']), tensor_to_region(b.tensor_registry['%src']))


@pytest.mark.parametrize("shape,strides,result", [
    ([1, 17], [20480, 2], 2),
    ([4, 1], [16, 3], 16),
    ([4, 1, 8], [16, 999, 2], 2),
    ([1, 1], [123, 7], 7),
])
def test_local_collapse_ignores_only_unit_dimensions(shape, strides, result):
    from core.frontend.adaptor.hivm.local_address import reshape
    view = dict(root='ub', byte_offset=32, shape=shape, strides=strides)
    collapsed = reshape(view, [list(range(len(shape)))], [__import__('math').prod(shape)], True)
    assert collapsed['strides'] == [result]
    assert collapsed['byte_offset'] == 32


def test_local_collapse_rejects_noncontiguous_nonunit_dimensions():
    from core.frontend.adaptor.hivm.local_address import reshape
    with pytest.raises(ValueError, match='Cannot prove contiguous'):
        reshape(dict(root='ub', byte_offset=0, shape=[2, 8], strides=[32, 2]), [[0, 1]], [16], True)
