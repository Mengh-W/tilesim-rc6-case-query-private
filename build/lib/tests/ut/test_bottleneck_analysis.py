"""Registry/wire protocol tests; synthetic analyzers exist only in this test."""
import unittest

from core.pipeline.basic_operator import MirAnalysisInput, OperatorResult

from tilesim.bottleneck_analysis import BottleneckAnalyzerRegistry, BottleneckContext


class BottleneckAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.registry = BottleneckAnalyzerRegistry()
        self.context = BottleneckContext(prediction=object(), input_type='ttir', source_path='model.ttir')

    def test_empty_registry_and_explicit_unsupported_type(self):
        self.assertEqual(self.registry.analyze(self.context)['status'], 'no_analyzers')
        report = self.registry.analyze(self.context, {'bottleneck_types': ['load_balance']})
        self.assertEqual(report['status'], 'unsupported')
        self.assertEqual(report['unsupported_types'], ['load_balance'])
        self.assertEqual(report['findings'], [])

    def test_selection_all_options_locations_and_partial_support(self):
        calls = []
        def fake(context, options):
            calls.append((context, options.copy()))
            options['mutated'] = True
            return [dict(bottleneck_type='test_only', suggestion='Test suggestion; no real optimization.',
                         locations=[dict(source_type='ttir', file='model.ttir', line=2, end_line=4)])]
        self.registry.register('test_only', fake)
        self.registry.register('empty', lambda context, options: [])
        request = {'bottleneck_types': [], 'options': {'future': 1}}
        report = self.registry.analyze(self.context, request)
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(report['analyzed_types'], ['test_only', 'empty'])
        self.assertEqual(report['findings'][0]['locations'][0]['line'], 2)
        self.assertEqual(request['options'], {'future': 1})
        report = self.registry.analyze(self.context, {'bottleneck_types': ['empty']})
        self.assertEqual(report['findings'], [])
        self.assertEqual(len(calls), 1)
        report = self.registry.analyze(self.context, {'bottleneck_types': ['test_only', 'missing']})
        self.assertEqual(report['status'], 'partial')

    def test_optional_locations_and_malformed_output(self):
        self.registry.register('test_only', lambda c, o: [dict(bottleneck_type='test_only', suggestion='test')])
        self.assertEqual(self.registry.analyze(self.context)['findings'][0]['locations'], [])
        other = BottleneckAnalyzerRegistry()
        other.register('broken', lambda c, o: [dict(bottleneck_type='wrong', suggestion='test')])
        with self.assertRaises(ValueError):
            other.analyze(self.context)

    def test_invalid_request_and_duplicate_registration(self):
        for request in ({'bottleneck_types':'a'}, {'bottleneck_types':['']},
                        {'bottleneck_types':['a','a']}, {'options':[]}, {'options':{'x':float('nan')}},
                        {'unknown':1}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.registry.analyze(self.context, request)
        self.registry.register('x', lambda c,o: [])
        with self.assertRaises(ValueError):
            self.registry.register('x', lambda c,o: [])


def test_multistage_inputs_keep_separate_bindings():
    first = MirAnalysisInput(object(), object(), {'n': 4})
    second = MirAnalysisInput(object(), object(), {'n': 8})
    result = OperatorResult(mir_inputs=[first])
    result.append_result(OperatorResult(mir_inputs=[second]))
    assert result.mir_inputs == [first, second]
    assert result.mir_inputs[0].symbols != result.mir_inputs[1].symbols
