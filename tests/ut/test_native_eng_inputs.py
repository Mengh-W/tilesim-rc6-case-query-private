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
