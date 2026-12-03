"""Model validation uses native input APIs without a platform adapter."""
import unittest
from copy import deepcopy

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import OpType, BackendType
from core.common.op_registry import init_registry, op_registry


def operator(name, inputs, outputs, *, dtypes=None, output_dtypes=None, layout='ND',
             arch=ArchName.N910B1, extra_param=None):
    init_registry()
    cls = op_registry.get_handler(OpType.from_str(name), BackendType.ENG)
    payload = dict(target=BuiltinHardwareTarget(arch), input_shapes=inputs,
                   output_shapes=outputs, input_dtypes=dtypes or ['FLOAT16'] * len(inputs),
                   output_dtypes=output_dtypes or ['FLOAT16'] * len(outputs),
                   layout_format=layout)
    if extra_param is not None:
        payload['extra_param'] = extra_param
    return cls(cls.op_input_convert(payload))


class NativeInputTests(unittest.TestCase):
    def test_norm_native_shapes_match_legacy_dynamic_parameters(self):
        for name, inputs, outputs in (
            ('RmsNorm', [[2, 3, 128], [128]], [[2, 3, 128], [2, 3, 1]]),
            ('LayerNorm', [[2, 3, 128], [128], [128]],
             [[2, 3, 128], [2, 3, 1], [2, 3, 1]]),
        ):
            with self.subTest(name=name):
                before = deepcopy(inputs)
                native = operator(name, inputs, outputs)
                legacy = operator(name, inputs + [[1], [1], [1]], outputs)
                native._input_check()
                legacy._input_check()
                self.assertEqual(native._dynamic_shape_assign(), legacy._dynamic_shape_assign())
                self.assertEqual(inputs, before)

    def test_native_shapes_reject_invalid_model_inputs(self):
        cases = [
            ('Add', [[2, 4]] * 2, [[1]], {}),
            ('Add', [[2, 4]] * 2, [[2, 4]], {'dtypes': ['FLOAT16', 'FLOAT32']}),
            ('Mul', [[2, 4]] * 2, [[2, 4]], {'dtypes': ['FLOAT16', 'FLOAT32']}),
            ('Concat', [[2, 3, 4], [3, 2, 4]], [[2, 3, 8]], {}),
            ('Concat', [[2, 4]] * 2, [[2, 8]], {'output_dtypes': ['FLOAT32']}),
            ('MatMul', [[2, 4], [4, 8]], [[2, 7]], {}),
            ('MatMul', [[2], [4, 8]], [[2, 8]], {}),
            ('MatMul', [[2, 4], [4, 8]], [[2, 8]], {'dtypes': ['FLOAT16', 'FLOAT32']}),
            ('RmsNorm', [[2, 4], [2]], [[2, 4], [2, 1]], {}),
            ('RmsNorm', [[2, 4], [4]], [[2, 4]], {}),
            ('LayerNorm', [[2, 4], [4], [2]], [[2, 4], [2, 1], [2, 1]], {}),
            ('Abs', [[]], [[]], {}),
            ('Softmax', [[2, 0]], [[2, 0]], {}),
            ('Add', [[2, 4]] * 2, [[2, 4]], {'layout': 'NZ'}),
        ]
        for name, ins, outs, kwargs in cases:
            with self.subTest(name=name, ins=ins, kwargs=kwargs), self.assertRaises(ValueError):
                operator(name, ins, outs, **kwargs)._input_check()

    def test_a5_native_epsilon_must_be_finite(self):
        for value in (float('nan'), float('inf'), -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                operator('RmsNorm', [[2, 4, 128], [4, 128]], [[2, 4, 128], [2, 1, 1]],
                         output_dtypes=['FLOAT16', 'FLOAT32'], arch=ArchName.N950PR_9579,
                         extra_param={'epsilon': value})._input_check()

    def test_legacy_named_input_remains_supported(self):
        init_registry()
        cls = op_registry.get_handler(OpType.RmsNorm, BackendType.ENG)
        instance = cls(cls.op_input_convert(dict(target=BuiltinHardwareTarget(ArchName.N910B1),
                       input_dict=dict(row=6, col=128, input_dtype='FLOAT16'))))
        instance._input_check()
        self.assertEqual(instance._dynamic_shape_assign()['ROW'], 6)

    def test_native_parameters_reject_unsupported_semantics(self):
        cases = [
            ('Add', [[2, 4]] * 2, [[2, 4]], {'alpha': 2}),
            ('Add', [[2, 4]] * 2, [[2, 4]], {'alpha': True}),
            ('Softmax', [[2, 4]], [[2, 4]], {'axis': 0}),
            ('Softmax', [[2, 4]], [[2, 4]], {'axis': True}),
            ('Concat', [[2, 4]] * 2, [[2, 8]], {'axis': 2}),
            ('MatMul', [[2, 4], [4, 8]], [[2, 8]], {'transpose_x1': True}),
            ('MatMul', [[2, 4], [4, 8]], [[2, 8]], {'transpose_x2': 'false'}),
            ('MatMul', [[2, 4], [4, 8]], [[2, 8]], {'has_bias': True}),
            ('RmsNorm', [[2, 4], [4]], [[2, 4], [2, 1]], {'epsilon': -1}),
            ('RmsNorm', [[2, 4], [4]], [[2, 4], [2, 1]], {'normalized_shape': [3]}),
            ('LayerNorm', [[2, 4], [4], [4]], [[2, 4], [2, 1], [2, 1]],
             {'variant': 'LayerNormV4'}),
            ('LayerNorm', [[2, 4], [4], [4]], [[2, 4], [2, 1], [2, 1]],
             {'epsilon': 1e-5}),
        ]
        for name, ins, outs, params in cases:
            with self.subTest(name=name, params=params), self.assertRaises(ValueError):
                operator(name, ins, outs, extra_param=params)._input_check()

    def test_supported_parameters_preserve_dynamic_parameters(self):
        cases = [
            ('Add', [[2, 128]] * 2, [[2, 128]], {'alpha': 1}),
            ('Softmax', [[2, 128]], [[2, 128]], {'axis': 1}),
            ('Concat', [[2, 128]] * 2, [[2, 256]], {'axis': -1}),
            ('MatMul', [[2, 16], [16, 8]], [[2, 8]],
             {'transpose_x1': False, 'transpose_x2': False, 'has_bias': False}),
            ('RmsNorm', [[2, 128], [128]], [[2, 128], [2, 1]],
             {'axis': -1, 'normalized_shape': [128]}),
            ('LayerNorm', [[2, 128], [128], [128]], [[2, 128], [2, 1], [2, 1]],
             {'axis': 1, 'normalized_shape': [128], 'variant': 'LayerNormV3'}),
        ]
        for name, ins, outs, params in cases:
            with self.subTest(name=name):
                explicit = operator(name, ins, outs, extra_param=params)
                default = operator(name, ins, outs)
                explicit._input_check()
                self.assertEqual(explicit._dynamic_shape_assign(), default._dynamic_shape_assign())

    def test_unknown_native_parameter_is_not_silently_discarded(self):
        with self.assertRaisesRegex(ValueError, 'unknown extra_param'):
            operator('Add', [[2, 4]] * 2, [[2, 4]], extra_param={'alhpa': 2})

    def test_named_input_parameters_are_bound_and_validated(self):
        init_registry()
        cls = op_registry.get_handler(OpType.RmsNorm, BackendType.ENG)
        payload = dict(target=BuiltinHardwareTarget(ArchName.N910B1),
                       input_dict=dict(row=6, col=128, input_dtype='FLOAT16', axis=-1))
        before = deepcopy(payload['input_dict'])
        result = cls.op_input_convert(payload)
        self.assertEqual(result.param.axis, -1)
        self.assertEqual(payload['input_dict'], before)
        cls(result)._input_check()
        with self.assertRaisesRegex(ValueError, 'Conflicting axis'):
            cls.op_input_convert(dict(payload, extra_param={'axis': 0}))
        for params in ({'axis': 0}, {'epsilon': -1}, {'normalized_shape': [3]}):
            data = dict(payload['input_dict'], **params)
            with self.subTest(params=params), self.assertRaises(ValueError):
                cls(cls.op_input_convert(dict(payload, input_dict=data)))._input_check()

    def test_a5_epsilon_is_bound_for_named_and_shape_inputs(self):
        params = {'epsilon': 1e-5, 'normalized_shape': [4, 128]}
        direct = operator('RmsNorm', [[2, 4, 128], [4, 128]], [[2, 4, 128], [2, 1, 1]],
                          output_dtypes=['FLOAT16', 'FLOAT32'], arch=ArchName.N950PR_9579,
                          extra_param=params)
        direct._input_check()
        self.assertEqual(direct._dynamic_shape_assign()['EPSILON'], 1e-5)
        cls = op_registry.get_handler(OpType.RmsNorm, BackendType.ENG)
        payload = dict(target=BuiltinHardwareTarget(ArchName.N950PR_9579),
                       input_dict=dict(input_shape=[2, 4, 128], gamma_shape=[4, 128],
                                       input_dtype='FLOAT16', gamma_dtype='FLOAT16'),
                       extra_param=params)
        named = cls(cls.op_input_convert(payload))
        named._input_check()
        self.assertEqual(named._dynamic_shape_assign()['EPSILON'], 1e-5)
        for value in (True, '1e-5'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bad = dict(payload, extra_param={'epsilon': value})
                cls(cls.op_input_convert(bad))._input_check()
        with self.assertRaisesRegex(ValueError, 'rank-1 gamma'):
            cls(cls.op_input_convert(dict(payload, extra_param=dict(params, axis=-1))))._input_check()

    def test_a5_matmul_parameters_and_legacy_named_defaults(self):
        init_registry()
        cls = op_registry.get_handler(OpType.MatMul, BackendType.ENG)
        payload = dict(target=BuiltinHardwareTarget(ArchName.N950PR_9579),
                       input_dict=dict(shapes=[[16, 32], [64, 32]], input_dtype='BF16'))
        instance = cls(cls.op_input_convert(payload))
        instance._input_check()
        self.assertTrue(instance.op_input.param.transpose_x2)
        for params in ({'transpose_x2': 'true'}, {'transpose_x2': False}, {'has_bias': True}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                cls(cls.op_input_convert(dict(payload, extra_param=params)))._input_check()
