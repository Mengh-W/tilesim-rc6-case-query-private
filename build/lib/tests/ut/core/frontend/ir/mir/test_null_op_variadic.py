# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""NULL_OP is a zero-cost dependency node, including fan-in and fan-out."""
import pytest

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.mir_utils import OpNode, TaskNode, TensorRef, VarRef, adaptor_nodes_to_mir
from core.frontend.dsl.builders import MirOpBuilder
from core.frontend.ir.mir.core import MirOp, Value
from core.frontend.ir.mir.effects import EffectKind, TensorRegion
from core.frontend.ir.mir.verifier import VerificationError, verify_module, verify_op
from core.backend.tile_op_costmodel.plain_ops.vec_op import plain_empty


@pytest.mark.parametrize('inputs,outputs', [(0, 0), (0, 3), (3, 0), (1, 1), (4, 3)])
def test_adaptor_null_op_keeps_every_tensor_effect(inputs, outputs):
    src = [TensorRef(f'in{i}', [16], DType.FP16, MemLoc.UB) for i in range(inputs)]
    dst = [TensorRef(f'out{i}', [16], DType.FP16, MemLoc.UB) for i in range(outputs)]
    module = adaptor_nodes_to_mir('test', [TaskNode(name='test', body=[
        OpNode(op_code=TileOpCode.NULL_OP, inputs=src, outputs=dst),
    ])])
    verify_module(module)
    op = module.funcs[0].body[0].body[0]
    assert [effect.region.base for effect in op.effects] == [t.name for t in src + dst]
    assert [effect.kind for effect in op.effects] == [EffectKind.READ] * inputs + [EffectKind.WRITE] * outputs


def test_scalar_placeholder_operand_has_no_memory_effect():
    dst = TensorRef('out', [16], DType.FP16, MemLoc.UB)
    module = adaptor_nodes_to_mir('test', [TaskNode(name='test', body=[
        OpNode(op_code=TileOpCode.NULL_OP, inputs=[VarRef('index', 0)], outputs=[dst]),
    ])])
    verify_module(module)
    assert len(module.funcs[0].body[0].body[0].effects) == 1


@pytest.mark.parametrize('inputs,outputs', [(0, 0), (0, 2), (2, 0), (3, 2)])
def test_dsl_null_op_keeps_every_tensor_effect(inputs, outputs):
    builder = MirOpBuilder(lambda value: TensorRegion(value.name, (0,), (16,), MemLoc.UB, DType.FP16))
    op = builder.build('ts.null_op', [Value(f'in{i}') for i in range(inputs)],
                       [Value(f'out{i}') for i in range(outputs)], {}, None)
    verify_op(op)
    assert [e.region.base for e in op.effects] == [v.name for v in op.inputs + op.outputs]
    assert [e.kind for e in op.effects] == [EffectKind.READ] * inputs + [EffectKind.WRITE] * outputs


def test_other_ops_still_require_fixed_arity():
    with pytest.raises(VerificationError, match='input count mismatch'):
        verify_op(MirOp('ts.add', inputs=[Value('a')], outputs=[Value('out')]))
    with pytest.raises(VerificationError, match='output count mismatch'):
        verify_op(MirOp('ts.add', inputs=[Value('a'), Value('b')], outputs=[]))


def test_null_op_cost_stays_zero():
    result = plain_empty(None)
    assert result.latency == 0
    assert result.cycles == 0
    assert result.unit_latency == {}
