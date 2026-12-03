# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Structured HiVM vectors reach MIR and performance evaluation."""
from types import SimpleNamespace

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.entity import DType
from core.frontend.adaptor.hivm.hivm_to_ir import HIVMToIrBuilder
from core.frontend.adaptor.hivm import local_address
from core.frontend.ir.mir.verifier import verify_module
from core.pipeline.hivm.hivm_to_eng_sim import hivm_to_eng_sim


def backend():
    return resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1)))


def mem(shape='16', dtype='f32'):
    return f'memref<{shape}x{dtype}, #hivm.address_space<ub>>'


def module(instruction, tensors):
    declarations = '\n'.join(f'%{name} = hivm.hir.pointer_cast(%c0) : {typ}' for name, typ in tensors.items())
    return f'''module {{
func.func @vectors() attributes {{hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>}} {{
%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c3 = arith.constant 3 : i32
{declarations}
{instruction}
return
}}
}}'''


def ops(nodes):
    for node in nodes:
        if hasattr(node, 'op'):
            yield node
        for field in ('body', 'then_body', 'else_body'):
            yield from ops(getattr(node, field, []))


F, I, B = mem(), mem(dtype='i32'), mem(dtype='i1')
CASES = [
    ('vand', f'hivm.hir.vand ins(%a, %b : {B}, {B}) outs(%c : {B})', dict(a=B,b=B,c=B), 'bitwise_and'),
    ('vor', f'hivm.hir.vor ins(%a, %b : {B}, {B}) outs(%c : {B})', dict(a=B,b=B,c=B), 'bitwise_or'),
    ('vnot', f'hivm.hir.vnot ins(%a : {B}) outs(%c : {B})', dict(a=B,c=B), 'bitwise_not'),
    ('vcmp', f'hivm.hir.vcmp ins(%a, %b : {I}, {I}) outs(%c : {B})', dict(a=I,b=I,c=B), 'equal'),
    ('vsel', f'hivm.hir.vsel ins(%a, %b, %c3 : {B}, {I}, i32) outs(%c : {I})', dict(a=B,b=I,c=I), 'select'),
    ('varange', f'hivm.hir.varange offset[%c3] strides[%c1] outs(%c : {I})', dict(c=I), 'range'),
    ('vgather', f'hivm.hir.vgather ins(%a : {F}) indices(%b : {I}) outs(%c : {F})', dict(a=F,b=I,c=F), 'gather'),
    ('vtranspose', f'hivm.hir.vtranspose ins(%a : {mem("4x8")}) outs(%c : {mem("8x4")}) permutation = [1, 0]', dict(a=mem('4x8'),c=mem('8x4')), 'transpose'),
    ('vdeinterleave', f'hivm.hir.vdeinterleave ins(%a : {mem("4x8")}) outs(%c : {mem("4x4")}) index_mode = <CHANNEL_1>', dict(a=mem('4x8'),c=mem('4x4')), 'deinterleave'),
    ('vreduce', f'hivm.hir.vreduce <max_with_index_left> ins(%a : {F}) outs(%c, %idx : {mem("1")}, {mem("1", "i32")}) reduce_dims = [0]', dict(a=F,c=mem('1'),idx=mem('1','i32')), 'reduce_max_with_index'),
]


@pytest.mark.parametrize('name,instruction,tensors,expected', CASES, ids=[x[0] for x in CASES])
def test_vector_mir_and_simulation(name, instruction, tensors, expected):
    text = module(instruction, tensors)
    mir = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    verify_module(mir)
    nodes = list(ops(mir.funcs[0].body))
    target = next(n for n in nodes if n.op == 'ts.' + expected)
    assert target.loc.line == text.splitlines().index(instruction) + 1
    assert target.effects
    if name == 'vgather':
        assert len(target.inputs) == 2
        assert target.inputs[1].name == '%b'
    if name == 'vreduce':
        assert len(target.outputs) == 2
        assert target.attrs['tie_break'] == 'left'
    if name == 'varange':
        assert target.attrs['start'] == 3
    if name == 'vsel':
        assert target.attrs['condition_explicit']
        assert any(n.op == 'ts.vec_dup' for n in nodes)
    result = hivm_to_eng_sim(text, backend(), param=SimpleNamespace())
    assert result.latency > 0


@pytest.mark.parametrize('mode,expected', [('eq','equal'), ('ne','not_equal'), ('lt','less'), ('le','less_equal'), ('gt','greater'), ('ge','greater_equal')])
def test_compare_mode(mode, expected):
    text = module(f'hivm.hir.vcmp ins(%a, %b : {F}, {F}) outs(%c : {B}) compare_mode = <{mode}>', dict(a=F,b=F,c=B))
    mir = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    assert any(n.op == 'ts.'+expected for n in ops(mir.funcs[0].body))


def test_bitcast_alias_no_compute():
    text = module(f'%bits = hivm.hir.bitcast %a : {F} -> {I}\nhivm.hir.vand ins(%bits, %b : {I}, {I}) outs(%c : {I})', dict(a=F,b=I,c=I))
    builder = HIVMToIrBuilder(text, SimpleNamespace(), backend())
    nodes = builder.parse_nodes()
    # Function state is restored after parsing: inspect operands on the node.
    operation = nodes[0].body[-1]
    alias = operation.inputs[0]
    assert alias.dtype == DType.INT32
    assert alias.raw_tensor.name == '%a'
    assert local_address.descriptor(alias) == local_address.descriptor(alias.raw_tensor)
    mir = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    verify_module(mir)
    assert [n.op for n in ops(mir.funcs[0].body)] == ['ts.bitwise_and']


def test_all_deinterleave_channels():
    text = module(f'hivm.hir.vdeinterleave ins(%a : {mem("4x8")}) outs(%b, %c : {mem("4x4")}, {mem("4x4")})', dict(a=mem('4x8'),b=mem('4x4'),c=mem('4x4')))
    mir = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    verify_module(mir)
    assert [n.attrs['channel'] for n in ops(mir.funcs[0].body)] == [0, 1]


@pytest.mark.parametrize('instruction,tensors,message', [
    (f'%bits = hivm.hir.bitcast %a : {F} -> {mem(dtype="f16")}', dict(a=F), 'equal shape'),
    (f'hivm.hir.vcmp ins(%a, %b : {F}, {F}) outs(%c : {B}) compare_mode = <unknown>', dict(a=F,b=F,c=B), 'compare mode'),
    (f'hivm.hir.vgather ins(%a : {F}) outs(%c : {F})', dict(a=F,c=F), 'requires indices'),
    (f'hivm.hir.vtranspose ins(%a : {mem("4x8")}) outs(%c : {mem("8x4")}) permutation = [0, 0]', dict(a=mem('4x8'),c=mem('8x4')), 'permutation'),
    (f'hivm.hir.vdeinterleave ins(%a : {mem("4x8")}) outs(%c : {mem("4x4")}) index_mode = <CHANNEL_2>', dict(a=mem('4x8'),c=mem('4x4')), 'channel'),
])
def test_invalid_vector_semantics_rejected(instruction, tensors, message):
    with pytest.raises(ValueError, match=message):
        HIVMToIrBuilder(module(instruction, tensors), SimpleNamespace(), backend()).parse_mir()


def test_predicate_dtype_and_nested_multi_op_lowering():
    instruction = f'hivm.hir.vsel ins(%a, %b, %c3 : {B}, {I}, i32) outs(%c : {I})'
    text = module('scf.for %i = %c0 to %c1 step %c1 {\n' + instruction + '\n}', dict(a=B,b=I,c=I))
    mir = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    verify_module(mir)
    target = next(n for n in ops(mir.funcs[0].body) if n.op == 'ts.select')
    assert target.inputs[0].attrs['dtype'] == DType.BOOL
    assert hivm_to_eng_sim(text, backend(), param=SimpleNamespace()).latency > 0


def test_gather_scratch_dependency_is_not_an_extra_data_input():
    text = module(f'hivm.hir.vgather ins(%a : {F}) indices(%b : {I}) outs(%c : {F}) temp_buffer(%tmp : {I})', dict(a=F,b=I,c=F,tmp=I))
    mir = HIVMToIrBuilder(text, SimpleNamespace(), backend()).parse_mir()
    verify_module(mir)
    node = next(n for n in ops(mir.funcs[0].body) if n.op == 'ts.gather')
    assert len(node.inputs) == 2
    assert any(e.reads and e.writes and e.region.base == '%tmp' for e in node.effects)
    assert hivm_to_eng_sim(text, backend(), param=SimpleNamespace()).latency > 0
