"""ENG input-contract integration tests; no hardware accuracy claim."""
from itertools import product

import pytest

import tilesim as ts
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.common.entity import OpType, BackendType
from core.common.op_registry import init_registry, op_registry


def operator(name, inputs, outputs, *, dtypes=None, output_dtypes=None, extra_param=None):
    init_registry()
    cls = op_registry.get_handler(OpType.from_str(name), BackendType.ENG)
    return cls(cls.op_input_convert(dict(
        target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1),
        input_shapes=inputs, output_shapes=outputs,
        input_dtypes=dtypes or ['FLOAT16'] * len(inputs),
        output_dtypes=output_dtypes or ['FLOAT16'] * len(outputs),
        extra_param=extra_param or {},
    )))


def walk(nodes):
    for node in nodes:
        yield node
        for name in ('body', 'then_body', 'else_body'):
            yield from walk(getattr(node, name, []))


@pytest.mark.parametrize('ta,tb', list(product((False, True), repeat=2)))
def test_matmul_transpose_shapes_and_events(ta, tb):
    op = operator('MatMul', [[48,32] if ta else [32,48], [64,48] if tb else [48,64]],
                  [[32,64]], extra_param={'transpose_a':ta,'transpose_b':tb})
    op._input_check()
    shape = op._dynamic_shape_assign()
    assert (shape['M'],shape['K'],shape['N']) == (32,48,64)
    result = ts.predict_operator(op, output_options=ts.OutputOptions(retain_trace=True))
    assert result.latency > 0
    module = dsl_to_mir(op.operator_dsl, shape)
    gemms = [n for n in walk(module.funcs[0].body) if getattr(n,'op',None) in ('ts.gemm', 'ts.mmad')]
    assert gemms
    assert all(g.attrs['transpose_a'] == ta and g.attrs['transpose_b'] == tb for g in gemms)


def test_rms_epsilon_attribute_named_and_tensor():
    base = operator('RmsNorm', [[2,128],[128]], [[2,128],[2,1]], output_dtypes=['FLOAT16','FLOAT32'])
    baseline = ts.predict_operator(base).latency
    for value in (0., 1e-6, 1e-3):
        op = operator('RmsNorm', [[2,128],[128]], [[2,128],[2,1]],
                      output_dtypes=['FLOAT16','FLOAT32'],extra_param={'epsilon':value})
        assert ts.predict_operator(op).latency == baseline
    for shape in ([1], []):
        op = operator('RmsNorm', [[2,128],[128],shape], [[2,128],[2,1]],
                      dtypes=['FLOAT16','FLOAT16','FLOAT32'], output_dtypes=['FLOAT16','FLOAT32'])
        assert ts.predict_operator(op).latency > 0
        assert op._dynamic_shape_assign()['dtype_eps'].name == 'FP32'


def test_moe_optional_bias_adds_real_work():
    plain = operator('MoeGatingTopK', [[2,128]], [[2,128]])
    biased = operator('MoeGatingTopK', [[2,128],[128]], [[2,128]], dtypes=['FLOAT16','FLOAT32'])
    plain_result = ts.predict_operator(plain)
    bias_result = ts.predict_operator(biased)
    assert bias_result.latency > plain_result.latency
    module = dsl_to_mir(biased.operator_dsl, biased._dynamic_shape_assign())
    assert any(getattr(n,'op',None) == 'ts.copy' and any(e.region.base == 'bias' for e in n.effects)
               for n in walk(module.funcs[0].body))
    with pytest.raises(ValueError,match='bias'):
        operator('MoeGatingTopK', [[2,128],[64]], [[2,128]])._input_check()


def test_native_transpose_alias_conflict_and_named_parameters():
    with pytest.raises(ValueError, match='Conflicting'):
        operator('MatMul', [[32,48],[48,64]], [[32,64]],
                 extra_param={'transpose_a':True,'transpose_x1':False})
    base = operator('MatMul', [[48,32],[64,48]], [[32,64]],
                    extra_param={'transpose_a':True,'transpose_b':True})
    cls = type(base)
    payload = dict(target=base.op_input.target, input_dict=dict(
        m=32,k=48,n=64,input_dtype='FLOAT16',output_dtype='FLOAT16',
        transpose_a=True,transpose_b=True))
    named = cls(cls.op_input_convert(payload))
    named._input_check()
    assert named._dynamic_shape_assign() == base._dynamic_shape_assign()
    assert payload['input_dict']['transpose_a'] is True
    rms = operator('RmsNorm', [[2,128],[128]], [[2,128],[2,1]])
    cls = type(rms)
    named_rms = cls(cls.op_input_convert(dict(target=rms.op_input.target,
        input_dict=dict(row=2,col=128,input_dtype='FLOAT16',epsilon=1e-5))))
    named_rms._input_check()
    assert named_rms.op_input.param.epsilon == 1e-5
    for value in (True, -1, float('inf'), float('nan')):
        with pytest.raises(ValueError,match='epsilon'):
            operator('RmsNorm', [[2,128],[128]], [[2,128],[2,1]],
                     extra_param={'epsilon':value})._input_check()
