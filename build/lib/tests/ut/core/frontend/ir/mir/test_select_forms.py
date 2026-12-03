# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.arch.loader import load_arc_config
from core.common.backend_config import BackendConfig, resolve_backend
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.frontend.adaptor.mir_utils import OpNode, TaskNode, TensorRef, adaptor_nodes_to_mir
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir
from core.frontend.dsl.builders import MirOpBuilder
from core.frontend.ir.mir.core import MirOp, Value
from core.frontend.ir.mir.effects import EffectKind, TensorRegion
from core.frontend.ir.mir.verifier import VerificationError, verify_module, verify_op
from core.frontend.adaptor.ttir.operation_parser import _parse_tensor_select


@pytest.mark.parametrize('count', [2, 3])
def test_select_adaptor_and_dsl_keep_all_dependencies(count):
    inputs = [TensorRef(f'in{i}', [128], DType.FP32, MemLoc.UB) for i in range(count)]
    if count == 3:
        inputs[0].dtype = DType.BOOL
    output = TensorRef('out', [128], DType.FP32, MemLoc.UB)
    module = adaptor_nodes_to_mir('test', [TaskNode(name='test', body=[
        OpNode(op_code=TileOpCode.SELECT, inputs=inputs, outputs=[output]),
    ])])
    verify_module(module)
    op = module.funcs[0].body[0].body[0]
    builder = MirOpBuilder(lambda v: TensorRegion(v.name, (0,), (128,), MemLoc.UB, DType.FP32))
    dsl = builder.build('ts.select', [Value(t.name) for t in inputs], [Value('out')], {}, None)
    verify_op(dsl)
    for node in (op, dsl):
        assert [e.region.base for e in node.effects] == [t.name for t in inputs] + ['out']
        assert [e.kind for e in node.effects] == [EffectKind.READ] * count + [EffectKind.WRITE]
        assert node.attrs['condition_explicit'] == (count == 3)


@pytest.mark.parametrize('count', [0, 1, 4])
def test_select_rejects_other_input_counts(count):
    with pytest.raises(VerificationError, match='input count mismatch'):
        verify_op(MirOp('ts.select', inputs=[Value(str(i)) for i in range(count)], outputs=[Value('out')]))


def test_select_still_requires_one_output():
    with pytest.raises(VerificationError, match='output count mismatch'):
        verify_op(MirOp('ts.select', inputs=[Value('mask'), Value('a'), Value('b')]))


@pytest.mark.parametrize('dtype', [DType.FP16, DType.FP32])
@pytest.mark.parametrize('arch', ['910B1', '950PR_9579'])
def test_plain_ternary_uses_result_geometry_and_preserves_binary(dtype, arch):
    context = TileOpContext(load_arc_config(arch), 1, False, False)
    tensor = lambda name, dt, n: TileEntity(name, dt, MemLoc.UB, [n])
    src = tensor('src', dtype, 512)
    out = tensor('out', dtype, 512)
    binary = TileOpEntity('binary', TileOpCode.SELECT, [src, src], [out], context)
    # Scalar condition and a broadcast-sized candidate must not shrink the work.
    ternary = TileOpEntity('ternary', TileOpCode.SELECT,
                          [tensor('condition', DType.BOOL, 1), tensor('small', dtype, 1), src],
                          [out], context, attrs={'condition_explicit': True})
    old = tile_op_dispatch_cce(binary, TileOpType.PLAIN)
    new = tile_op_dispatch_cce(ternary, TileOpType.PLAIN)
    assert new.latency == old.latency
    assert new.cycles == old.cycles


@pytest.mark.parametrize('condition_type', ['i1', 'tensor<128xi1>'])
@pytest.mark.parametrize('same', [False, True])
def test_ttir_select_preserves_order_duplicate_operands_and_output_type(condition_type, same):
    no = '%a' if same else '%b'
    line = f'%result = arith.select %mask, %a, {no} : {condition_type}, tensor<128xf32>'
    event = _parse_tensor_select(line, 0)
    assert [t.name for t in event.input_tensors] == ['%mask', '%a', no]
    assert event.input_tensors[0].d_type == 'BOOL'
    assert event.input_tensors[0].shape == ([1] if condition_type == 'i1' else [128])
    assert event.output_tensors[0].shape == [128]
    assert event.output_tensors[0].d_type == 'FP32'
    text = f'''module {{
      tt.func public @select_test(%mask: {condition_type}, %a: tensor<128xf32>, %b: tensor<128xf32>) {{
        {line}
        tt.return
      }}
    }}'''
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
    module = build_mir_from_ttir(text, None, backend)
    verify_module(module)
    op = next(op for op in module.funcs[0].body[0].body if op.op == 'ts.select')
    assert len(op.inputs) == 3
    assert [v.name for v in op.inputs] == ['%mask', '%a', no]
    assert op.outputs[0].attrs['shape'] == [128]
    assert len(op.effects) == 4


def test_explicit_boolean_condition_not_misread_as_packed_ascend_mask():
    context = TileOpContext(load_arc_config('950PR_9579'), 1, False, False)
    tensor = lambda name, dt: TileEntity(name, dt, MemLoc.UB, [128])
    op = TileOpEntity('ternary', TileOpCode.SELECT,
                      [tensor('mask', DType.BOOL), tensor('a', DType.FP32), tensor('b', DType.FP32)],
                      [tensor('out', DType.FP32)], context, attrs={'condition_explicit': True})
    with pytest.raises(NotImplementedError, match='packed-mask lowering'):
        tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
