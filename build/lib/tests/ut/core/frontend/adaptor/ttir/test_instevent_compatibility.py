"""Check legacy event consumers and MIR placement alongside source attributes."""
import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.theoretical_costmodel.basic_stage_roofline.basic_cost_api import InstEvent, TensorData
from core.backend.tile_op_costmodel.triton.contracts import validate_module
from core.common.backend_config import BackendConfig, CostModelSelection, CostModelSuite, resolve_backend
from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.mir_utils import TaskNode
from core.frontend.adaptor.ttir import ttir_to_ir
from core.frontend.adaptor.ttir.parser import extract_arith_operations_as_tensor_data


def backend(target=ArchName.N910B1, suite=CostModelSuite.TRITON):
    return resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(target), costmodel=CostModelSelection(suite=suite)))


def test_legacy_event_constructor_and_optional_attributes():
    value = TensorData('%x', [128], 'FP32', 'UB', 'unknown')
    a = InstEvent(1, [value], [value], 'VADD', 'arith.addf', [0])
    b = InstEvent(2, [value], [value])
    a.attrs['scalar'] = 2.0
    assert b.attrs == {}
    assert a.event_depend_id == [0]
    assert a.input_tensors[0] is value


@pytest.mark.parametrize('source,destination', [('UB', 'L1'), ('L0C', 'UB')])
@pytest.mark.parametrize('target,bridge', [(ArchName.N910B1, True), (ArchName.N950PR_9579, False)])
def test_cross_core_transfer_still_uses_the_original_placement_rules(source, destination, target, bridge):
    builder = ttir_to_ir.TTIRToIrBuilder('', None, backend(target))
    task = TaskNode('placement')
    a = TensorData('%value', [16, 16], 'FP32', source, 'unknown')
    b = TensorData('%value', [16, 16], 'FP32', destination, 'unknown')
    builder._parse_tensors([a], task)
    builder._parse_tensors([b], task)
    expected = [(source, 'L2'), ('L2', destination)] if bridge else [(source, destination)]
    assert [(op.inputs[0].mem_loc.name, op.outputs[0].mem_loc.name) for op in task.body] == expected
    assert all(op.op_code == TileOpCode.COPY for op in task.body)
    builder._parse_tensors([b], task)
    assert len(task.body) == len(expected)


def test_mir_conversion_consumes_event_attributes_without_reparsing(monkeypatch):
    text = '''module {
      tt.func public @scaled(%x: tensor<64xf32>) {
        %scale = arith.constant dense<0.5> : tensor<64xf32>
        %out = arith.mulf %x, %scale : tensor<64xf32>
        tt.return
      }
    }'''
    calls = []
    def extract(source, **kwargs):
        calls.append(source)
        events = extract_arith_operations_as_tensor_data(source, **kwargs)
        constant = next(e for e in events if e.attrs['ttir']['name'] == 'arith.constant')
        constant.attrs['ttir']['attributes']['constant'] = .25
        return events
    monkeypatch.setattr(ttir_to_ir, 'extract_arith_operations_as_tensor_data', extract)
    module = ttir_to_ir.build_mir_from_ttir(text, None, backend())
    assert calls == [text]
    op, = module.funcs[0].body[0].body
    assert op.op == 'ts.muls'
    assert op.attrs['scalar'] == .25


def test_legacy_dot_projection_and_l0c_to_ub_transfer_survive():
    text = '''module {
      tt.func public @matmul_bias(%a: tensor<16x32xf16>, %b: tensor<32x16xf16>) {
        %zero = arith.constant dense<0.0> : tensor<16x16xf32>
        %bias = arith.constant dense<1.0> : tensor<16x16xf32>
        %dot = tt.dot %a, %b, %zero : tensor<16x32xf16> * tensor<32x16xf16> -> tensor<16x16xf32>
        %result = arith.addf %dot, %bias : tensor<16x16xf32>
        tt.return
      }
    }'''
    module = ttir_to_ir.build_mir_from_ttir(text, None, backend())
    ops = module.funcs[0].body[0].body
    gemm = next(op for op in ops if op.op == 'ts.gemm')
    assert [v.attrs['mem_loc'] for v in gemm.inputs] == [MemLoc.L1, MemLoc.L1]
    assert gemm.outputs[0].attrs['mem_loc'] == MemLoc.L0C
    copies = [op for op in ops if op.op == 'ts.copy']
    assert [(op.inputs[0].attrs['mem_loc'], op.outputs[0].attrs['mem_loc']) for op in copies] == [
        (MemLoc.L0C, MemLoc.L2), (MemLoc.L2, MemLoc.UB)]
    assert module.attrs['ttir_context']['diagnostics']


def test_dot_loads_keep_direct_gm_to_l1_and_store_keeps_l0c():
    text = '''module {
      tt.func public @matmul(%x: tensor<16x32x!tt.ptr<f16>>, %y: tensor<32x16x!tt.ptr<f16>>, %z: tensor<16x16x!tt.ptr<f32>>) {
        %zero = arith.constant dense<0.0> : tensor<16x16xf32>
        %a = tt.load %x : tensor<16x32x!tt.ptr<f16>>
        %b = tt.load %y : tensor<32x16x!tt.ptr<f16>>
        %dot = tt.dot %a, %b, %zero : tensor<16x32xf16> * tensor<32x16xf16> -> tensor<16x16xf32>
        tt.store %z, %dot : tensor<16x16x!tt.ptr<f32>>
        tt.return
      }
    }'''
    module = ttir_to_ir.build_mir_from_ttir(text, None, backend())
    ops = module.funcs[0].body[0].body
    assert [op.op for op in ops] == ['ts.copy', 'ts.copy', 'ts.gemm', 'ts.copy']
    assert [op.outputs[0].attrs['mem_loc'] for op in ops[:2]] == [MemLoc.L1, MemLoc.L1]
    assert [op.outputs[0].name for op in ops[:2]] == [value.name for value in ops[2].inputs]
    assert ops[-1].inputs[0].attrs['mem_loc'] == MemLoc.L0C
    assert ops[-1].outputs[0].attrs['mem_loc'] == MemLoc.GM


def test_legacy_and_enriched_extraction_keep_the_same_tensor_projection():
    text = '''module {
      tt.func public @add(%x: tensor<64x!tt.ptr<f32>>) {
        %a = tt.load %x : tensor<64x!tt.ptr<f32>>
        %b = arith.addf %a, %a : tensor<64xf32>
        tt.store %x, %b : tensor<64x!tt.ptr<f32>>
        tt.return
      }
    }'''
    legacy = [e for e in extract_arith_operations_as_tensor_data(text) if e.raw_inst_name != 'unknown']
    enriched = extract_arith_operations_as_tensor_data(text, context={})
    assert len(legacy) == len(enriched) == 3
    for before, after in zip(legacy, enriched):
        assert before.input_tensors == after.input_tensors
        assert before.output_tensors == after.output_tensors
        assert before.inst_name == after.inst_name
        assert before.raw_inst_name == after.raw_inst_name
        assert before.attrs == {}
        assert after.attrs['ttir']['name'] in ('tt.load', 'arith.addf', 'tt.store')


def test_unrepresented_source_type_keeps_legacy_projection_but_blocks_calibration():
    text = '''module {
      tt.func public @opaque_load(%x: !tt.ptr<i32>) {
        %v = tt.load %x : !tt.ptr<100xi32>
        tt.return
      }
    }'''
    module = ttir_to_ir.build_mir_from_ttir(text, None, backend())
    assert any(op.op == 'ts.copy' for op in module.funcs[0].body[0].body)
    assert module.attrs['ttir_context']['diagnostics'][0]['code'] == 'unrepresented_source_types'
    with pytest.raises(ValueError, match='unrepresented_source_types'):
        validate_module(module)


def test_loop_tuple_dependencies_follow_the_requested_lowering():
    text = '''module {
      tt.func public @feedback(%a: tensor<64xf32>, %b: tensor<64xf32>) {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %two = arith.constant 2 : index
        %pair:2 = scf.for %i = %zero to %two step %one iter_args(%x = %a, %y = %b) -> (tensor<64xf32>, tensor<64xf32>) {
          %next = arith.addf %x, %y : tensor<64xf32>
          scf.yield %next, %y : tensor<64xf32>, tensor<64xf32>
        }
        %out = arith.mulf %pair#0, %pair#1 : tensor<64xf32>
        tt.return
      }
    }'''
    context = {}
    events = extract_arith_operations_as_tensor_data(text, context=context)
    operands = events[-1].attrs['ttir']['operands']
    assert [v['id'] for v in operands] == ['%pair#0', '%pair#1']
    result = ttir_to_ir.build_mir_from_ttir(text, None, backend())
    assert any(d['code'] == 'loop_carried_value' for d in result.attrs['ttir_context']['diagnostics'])
    loop, multiply = result.funcs[0].body[0].body
    add, = loop.body
    assert [v.name for v in multiply.inputs] == [add.outputs[0].name, add.inputs[1].name]

    legacy = ttir_to_ir.build_mir_from_ttir(text, None, backend(suite=CostModelSuite.PLAIN))
    loop, multiply = legacy.funcs[0].body[0].body[-2:]
    group, = loop.body[-1].outputs
    assert group.name == '%pair'
    assert [v.name for v in multiply.inputs] == [group.name, group.name]
