"""Offline repeatable API/RC6 parity for the supplied synthetic Case examples.

This verifies preserved formula-level inference, not original 278-case or
native instruction parity.  No hardware, network or vfsimulator is required.
"""
import argparse
import json
from pathlib import Path

from api.operator_api.op_latency_predict import op_latency_predict
from ops.theo.common.computer_comm_fuse_model.case_feature_adapter import (
    build_computer_comm_fuse_model_case_features,
)
from ops.theo.common.computer_comm_fuse_model.operator_base import load_computer_comm_fuse_model


def run(root: Path):
    records = []
    for path in sorted((root / 'examples/computer_comm_fuse_model').glob('*.json')):
        case = json.loads(path.read_text(encoding='utf-8'))
        family = case['family']
        operator = 'dispatch' if 'dispatch' in path.name else 'combine'
        op_name = f'MoeDistribute{operator.title()}{family}'
        metadata, rows, _ = build_computer_comm_fuse_model_case_features(
            case, operator=operator, family=family, hardware_aiv_core_num=64)
        oracle = load_computer_comm_fuse_model().predict_case(metadata, rows)
        for target in ('mean', 'persistent', 'critical'):
            request = dict(op_name=op_name, backend_type='theo',
                           target=dict(type='builtin', arch='950DT_9582'),
                           input_dict=dict(computer_comm_fuse_model=dict(case=case, include_feature_ledger=True)),
                           extra_param=dict(computer_comm_fuse_model_latency_target=target,
                                            computer_comm_fuse_model_hardware_calibration=False))
            result = op_latency_predict(request)
            assert 'error' not in result, (path.name, target, result.get('error'))
            info = result['tiling_info']['computer_comm_fuse_model']
            assert info['generated_feature_rows'] == rows
            assert info['stage1_us'] == oracle['stage1']
            assert info['e2e_us'] == oracle['e2e']
            assert result['latency'] == oracle['e2e'][target]
            assert result['kernel_launch_overhead'] == 0
            assert info['native_dsl_feature_parity_certified'] is False
            records.append(dict(case=path.name, target=target, latency=result['latency'],
                                e2e=info['e2e_us'], stage1=info['stage1_us'],
                                ledger_sha256=info['feature_generation']['feature_ledger_sha256']))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, help='Prior run JSON produced on the original Case-query tree')
    args = parser.parse_args()
    records = run(Path.cwd())
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding='utf-8'))['records']
        assert baseline == records, 'Original Case-query prediction/ledger parity failed'
    report = dict(status='PASS', cases=len({row['case'] for row in records}), api_calls=len(records),
                  direct_formula_parity=True, prior_tree_parity=bool(args.baseline),
                  scope='supplied synthetic examples; no native workload parity or real NPU accuracy', records=records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))
