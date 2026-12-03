import pytest

from core.frontend.adaptor.ttir.parser import extract_arith_operations_as_tensor_data
from core.frontend.adaptor.ttir.structure import get_loop_layout
from core.frontend.adaptor.ttir.tensor_parser import parse_shape_from_string


@pytest.mark.parametrize('dtype', ['i1','i8','i16','i32','i64','index','bf16','f32'])
def test_scalar_source_types(dtype):
    assert parse_shape_from_string(dtype) == ([1], dtype)


@pytest.mark.parametrize('region', ['reduce','scan'])
def test_integer_region_arguments_are_scoped(region):
    result = 'i32' if region=='reduce' else 'tensor<16xi32>'
    text = '''module { tt.func public @region(%x: tensor<16xi32>) {
      %sum = "tt.REGION"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: i32, %b: i32):
        %s = arith.addi %a, %b : i32
        tt.REGION.return %s : i32
      }) : (tensor<16xi32>) -> RESULT
      tt.return
    }}'''.replace('REGION',region).replace('RESULT',result)
    events = extract_arith_operations_as_tensor_data(text, context={})
    op = events[0].attrs['ttir']
    assert op['results'][0]['type'] == result
    assert op['regions'][0][0]['operations'][0]['operands'][0]['id'] == '%sum/%a'


def test_multiline_entry_preserves_original_operation_positions():
    text = '''module {
    tt.func public @test(%a: tensor<4xf32>,
                         %b: tensor<4xf32>) {
        %sum = arith.addf %a, %b : tensor<4xf32>
        tt.return
    }
    }'''
    event, = extract_arith_operations_as_tensor_data(text, context={})
    assert event.source_line == event.attrs['ttir']['location']['canonical_line'] == 4


def test_result_bearing_branch_preserves_result_and_else_scope():
    text = '''module { tt.func public @branch(%c: i1, %a: i32) {
      %result = scf.if %c -> (i32) {
        scf.yield %a : i32
      } else {
        scf.yield %a : i32
      }
      tt.return
    }}'''
    context={}
    extract_arith_operations_as_tensor_data(text, context=context)
    branch=next(c for c in context['controls'] if c['kind']=='branch')
    assert branch['results'][0]['type']=='i32'
    assert branch['then_end'] < branch['else_line'] < branch['end_line']


def test_adjacent_loops_are_siblings_and_nested_children_are_immediate():
    text = '''module {
    tt.func public @loops() {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      scf.for %i = %c0 to %c1 step %c1 {
        scf.for %j = %c0 to %c1 step %c1 {
          scf.for %k = %c0 to %c1 step %c1 {
          }
        }
      }
      scf.for %i = %c0 to %c1 step %c1 {
      }
      tt.return
    }
    }'''
    layout = get_loop_layout(text, 64)
    loops = sorted(layout['all_loops'].values(), key=lambda x:x['start_line'])
    assert len(layout['top_level_loops']) == 2
    assert [r['depth'] for r in loops] == [1,2,3,1]
    assert loops[0]['child'] == [loops[1]['start_line']]
    assert loops[1]['child'] == [loops[2]['start_line']]
    assert loops[3]['parent'] == []


@pytest.mark.parametrize('expression', [
    '(0 * (((n + 15) // 16) // 56)) + min(0, ((n + 15) // 16))',
    '(a + b) // 1 * 3', '(0 + (a + b)) * 3', '(a) + min(b, 3)',
])
def test_loop_formula_simplification_preserves_nested_parentheses(expression):
    import ast
    from core.frontend.adaptor.ttir.loop_analyzer import MLIRLoopAnalyzerWithLambda
    analyzer = object.__new__(MLIRLoopAnalyzerWithLambda)
    simplified = analyzer.simplify_formula(expression)
    ast.parse(simplified, mode='eval')
    for n in (1, 31, 1024):
        values = {'a':n,'b':7,'n':n,'min':min}
        assert eval(simplified, {'__builtins__':{}}, values) == eval(expression, {'__builtins__':{}}, values)
