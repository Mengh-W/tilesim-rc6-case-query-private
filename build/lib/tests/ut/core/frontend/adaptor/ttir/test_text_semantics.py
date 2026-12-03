from pathlib import Path

import pytest
from core.frontend.adaptor.ttir.semantics import contiguous_address, UnsupportedTTIR
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir
from core.backend.tile_op_costmodel.triton.contracts import validate_module
from core.common.backend_config import BackendConfig, CostModelSelection, CostModelSuite, resolve_backend
from core.arch import ArchName, BuiltinHardwareTarget
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam


def extract(text, *, bindings=None, grid=None):
    backend=resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579),
        costmodel=CostModelSelection(suite=CostModelSuite.TRITON)))
    module=build_mir_from_ttir(text,TTIRExtraParam(bindings=bindings or {}, grid=grid),backend)
    validate_module(module)
    return module.funcs[0]


def test_program_axis_custom_printer_and_uniform_base():
    from core.frontend.adaptor.ttir.source_parser import _source_attributes
    assert _source_attributes('tt.get_program_id', 'tt.get_program_id x : i32', ['i32'])['axis'] == 0
    assert _source_attributes('tt.get_num_programs', 'tt.get_num_programs z : i32', ['i32'])['axis'] == 2
    p=dict(op='argument',name='x');r=dict(op='range',start=0,end=64)
    uniform=dict(op='mul',args=[dict(op='tt.get_program_id',axis=0),dict(op='constant',value=64)])
    assert contiguous_address(dict(op='addptr',args=[dict(op='addptr',args=[p,uniform]),r]))
    assert contiguous_address(dict(op='addptr',args=[p,dict(op='add',args=[uniform,r])]))
    assert not contiguous_address(dict(op='addptr',args=[p,dict(op='mul',args=[r,dict(op='constant',value=2)])]))
    assert not contiguous_address(dict(op='addptr',args=[p,dict(op='add',args=[r,r])]))
    assert not contiguous_address(dict(op='addptr',args=[dict(op='addptr',args=[p,dict(op='constant',value={'dense':'[1, 2]'})]),r]))


TTIR='''module {
  tt.func public @spatial(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
    %one = arith.constant 1 : i32
    %size = arith.constant 64 : i32
    %scale = arith.constant dense<5.000000e-01> : tensor<64xf32>
    %pid = tt.get_program_id x : i32
    %grid = tt.get_num_programs x : i32
    %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    scf.for %i = %pid to %one step %grid : i32 {
      %row = arith.muli %i, %size : i32
      %xp = tt.addptr %x, %row : !tt.ptr<f32>, i32
      %xps = tt.splat %xp : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %p = tt.addptr %xps, %range : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %a = tt.load %p : tensor<64x!tt.ptr<f32>>
      %b = arith.mulf %a, %scale : tensor<64xf32>
      %yp = tt.splat %y : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %q = tt.addptr %yp, %range : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      tt.store %q, %b : tensor<64x!tt.ptr<f32>>
    }
    tt.return
  }
}'''


def test_text_implicit_yield_and_explicit_single_instance():
    with pytest.raises(ValueError):
        extract(TTIR)
    bindings = {'program_id.x': 0, 'num_programs.x': 1}
    for source in (TTIR, TTIR.replace('@spatial','@other').replace('%pid','%renamed')):
        ops = extract(source, bindings=bindings).body[0].body
        assert [op.op for op in ops] == ['ts.copy', 'ts.muls', 'ts.copy']
        assert ops[1].attrs['scalar'] == .5
    with pytest.raises(ValueError,match='smaller'):
        extract(TTIR,bindings={'program_id.x':1,'num_programs.x':1})


EXTERNAL_TTIR = TTIR.replace('%b = arith.mulf %a, %scale : tensor<64xf32>',
    '%b = tt.extern_elementwise %a {libname = "", libpath = "", pure = true, symbol = "__hmf_tanhf"} '
    ': (tensor<64xf32>) -> tensor<64xf32>')


def test_external_intrinsic_lowers_to_the_same_tanh():
    bindings = {'program_id.x': 0, 'num_programs.x': 1}
    direct = EXTERNAL_TTIR.replace(
        'tt.extern_elementwise %a {libname = "", libpath = "", pure = true, symbol = "__hmf_tanhf"} '
        ': (tensor<64xf32>) -> tensor<64xf32>', 'math.tanh %a : tensor<64xf32>')
    ext_ops, direct_ops = (extract(text, bindings=bindings).body[0].body for text in (EXTERNAL_TTIR, direct))
    assert [op.op for op in ext_ops] == [op.op for op in direct_ops] == ['ts.copy', 'ts.tanh', 'ts.copy']
    assert ext_ops[1].attrs == direct_ops[1].attrs


@pytest.mark.parametrize('before,after', [
    ('__hmf_tanhf', 'unknown_function'), ('libname = ""', 'libname = "custom"'),
    ('libpath = ""', 'libpath = "custom.bc"'), ('pure = true', 'pure = false'),
    ('pure = true', 'note = "pure = true", pure = false'),
    ('pure = true, ', ''), ('f32', 'f16'),
])
def test_external_intrinsic_does_not_guess_library_or_type(before, after):
    with pytest.raises(ValueError, match='External unary intrinsic'):
        extract(EXTERNAL_TTIR.replace(before, after), bindings={'program_id.x': 0, 'num_programs.x': 1})


@pytest.mark.parametrize('before,after', [
    ('tt.extern_elementwise %a {', 'tt.extern_elementwise %a, %a {'),
    ('-> tensor<64xf32>', '-> tensor<32xf32>'),
])
def test_external_intrinsic_requires_matching_unary_signature(before, after):
    with pytest.raises(ValueError, match='matching input/output type'):
        extract(EXTERNAL_TTIR.replace(before, after), bindings={'program_id.x': 0, 'num_programs.x': 1})


def test_compiled_rsqrt_example_specializes_each_row():
    root = Path(__file__).resolve().parents[6]
    demo = root / 'examples/api/operator_api/ttir_examples/add_rmsnorm_bias'
    source = demo / 'results/add_rmsnorm_bias_kernel_rsqrt/kernel.ttir'
    func = extract(source.read_text(encoding='utf-8'), bindings={'batch_size': 4}, grid=[4, 1, 1])
    assert func.name == 'add_rmsnorm_bias_kernel'
    programs = func.body[0].body
    assert len(programs) == 4
    for program in programs:
        operations = [op.op for op in program.then_body]
        assert operations.count('ts.reduce_sum') == operations.count('ts.rsqrt') == 1


def test_interleaved_loads_only_allow_disjoint_regions():
    # Store [offset, offset+64), then reload [0,64) from the same allocation.
    text = '''module { tt.func public @reload(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
      %r = tt.make_range {start=0 : i32, end=64 : i32} : tensor<64xi32>
      %p = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %q = tt.addptr %p, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %a = tt.load %q : tensor<64x!tt.ptr<f32>>
      %offset = arith.constant OFFSET : i32
      %dst = tt.addptr %x, %offset : !tt.ptr<f32>, i32
      %ds = tt.splat %dst : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %dp = tt.addptr %ds, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      tt.store %dp, %a : tensor<64x!tt.ptr<f32>>
      %b = tt.load %q : tensor<64x!tt.ptr<f32>>
      tt.return
    }}'''
    extract(text.replace('OFFSET', '64'))
    for offset in (0, 32):
        with pytest.raises(ValueError, match='overlaps a preceding store'):
            extract(text.replace('OFFSET', str(offset)))


@pytest.mark.parametrize('operation,side,opcode', [
    ('sub', 'left', 'ts.rsubs'), ('sub', 'right', 'ts.subs'),
    ('div', 'left', 'ts.divs'), ('div', 'right', 'ts.divs'),
])
def test_scalar_arithmetic_preserves_operation_and_order(operation, side, opcode):
    text = '''module { tt.func public @scalar(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
      %r = tt.make_range {start=0 : i32, end=64 : i32} : tensor<64xi32>
      %p = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %q = tt.addptr %p, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %a = tt.load %q : tensor<64x!tt.ptr<f32>>
      %c = arith.constant dense<3.0> : tensor<64xf32>
      %b = arith.OPf LHS, RHS : tensor<64xf32>
      %o = tt.splat %y : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %dst = tt.addptr %o, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      tt.store %dst, %b : tensor<64x!tt.ptr<f32>>
      tt.return
    }}'''.replace('OP', operation).replace('LHS', '%c' if side == 'left' else '%a').replace('RHS', '%a' if side == 'left' else '%c')
    op = extract(text).body[0].body[1]
    assert op.op == opcode
    assert op.attrs['scalar'] == 3.0
    assert op.attrs['scalar_side'] == side
