"""Compare public THEO outputs against an independently supplied frozen release.

Run with --original-model-dir pointing to the original RC6 release's model/.
This tests numerical inference with the same feature ledger, not source-derived
instruction counts, training-data reproduction, or measured hardware accuracy.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from api.operator_api.op_latency_predict import op_latency_predict
from ops.theo.common.computer_comm_fuse_model.operator_base import (
    SOURCE_RELEASE_MODEL_SHA256, SOURCE_RELEASE_RUNTIME_SHA256,
)
from ops.theo.common.computer_comm_fuse_model.case_feature_adapter import (
    build_computer_comm_fuse_model_case_features,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-model-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    runtime = args.original_model_dir / 'rc6_model.py'
    model_file = args.original_model_dir / 'rc6_fitted_model.json'
    for path, expected in ((runtime, SOURCE_RELEASE_RUNTIME_SHA256), (model_file, SOURCE_RELEASE_MODEL_SHA256)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, f'Original release hash mismatch: {path}'
    spec = importlib.util.spec_from_file_location('independent_frozen_rc6', runtime)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.RC6Model.load(model_file)
    records = []
    for path in sorted((Path.cwd() / 'examples/computer_comm_fuse_model').glob('*.json')):
        case = json.loads(path.read_text(encoding='utf-8'))
        operator = 'dispatch' if 'dispatch' in path.name else 'combine'
        family = case['family']
        meta, rows, _ = build_computer_comm_fuse_model_case_features(case, operator=operator, family=family, hardware_aiv_core_num=64)
        expected = original.predict_case(meta, rows)
        request = dict(op_name=f'MoeDistribute{operator.title()}{family}', backend_type='theo',
                       target=dict(type='builtin', arch='950DT_9582'),
                       input_dict=dict(computer_comm_fuse_model=dict(case=case, include_feature_ledger=True)),
                       extra_param=dict(computer_comm_fuse_model_latency_target='critical', computer_comm_fuse_model_hardware_calibration=False))
        actual = op_latency_predict(request)
        assert 'error' not in actual, actual.get('error')
        info = actual['tiling_info']['computer_comm_fuse_model']
        assert info['generated_feature_rows'] == rows
        for target, values in expected['stage1'].items():
            for pipe, value in values.items():
                records.append(dict(case=path.name, metric=f'stage1.{target}.{pipe}', original=value, tilesim=info['stage1_us'][target][pipe]))
        for target, value in expected['e2e'].items():
            records.append(dict(case=path.name, metric=f'e2e.{target}', original=value, tilesim=info['e2e_us'][target]))
    max_diff = max(abs(r['original'] - r['tilesim']) for r in records)
    assert max_diff == 0.0, f'Non-identical outputs: max_diff={max_diff}'
    summary = dict(status='PASS', cases=len({r['case'] for r in records}), scalar_outputs=len(records), max_absolute_error_us=max_diff,
                   hardware_calibration=False, scope='same frozen feature ledger, original independent runtime; not NPU accuracy')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**summary, 'records': records}, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
