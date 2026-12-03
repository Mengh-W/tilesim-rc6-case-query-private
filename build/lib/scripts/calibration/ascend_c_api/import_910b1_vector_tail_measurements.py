"""Import validated count-mask NPU samples for the offline vector-tail fitter."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from sync_910b1_vector_timing import CALIBRATION_DIR


def import_run(run_dir: Path, manifest_path: Path, minimum_samples=64):
    selected_paths = {'preset_raw', 'preset_control'}
    manifest = json.loads(manifest_path.read_text())
    binaries = {}
    for row in manifest['cases']:
        if row['path'] in selected_paths and row['returncode'] == 0:
            binary_hash = hashlib.sha256(Path(row['binary']).read_bytes()).hexdigest()
            if binary_hash != row['binary_sha256']:
                raise ValueError(f"Binary no longer matches manifest: {row['binary']}")
            binaries[row['path'], row['intrinsic'], row['dtype'], row['observer']] = binary_hash
    correct = {}
    for row in json.loads((run_dir/'correctness.json').read_text()):
        if row['path'] not in selected_paths:
            continue
        key = (row['path'], row['intrinsic'], row['dtype'], row['observer'], row['count'])
        if row['status'] != 'PASS' or row.get('binary_sha256') != binaries.get(key[:4]):
            raise ValueError(f'Correctness or binary gate failed: {key}')
        correct[key] = True
    raw_path = run_dir/'raw_samples.jsonl'
    samples = defaultdict(list)
    for line in raw_path.read_text().splitlines():
        row = json.loads(line)
        if row['path'] not in selected_paths:
            continue
        key = (row['path'], row['intrinsic'], row['dtype'], row['observer'], row['count'])
        if row['binary_sha256'] != binaries.get(key[:4]) or not row['monotonic'] or key not in correct:
            raise ValueError(f'Sample gate failed: {key}')
        samples[key].append(row['ticks'] * row['aiv_mhz'] / row['sys_cnt_mhz'] / row['batch_ops'])
    if not samples or min(map(len, samples.values())) < minimum_samples:
        raise ValueError('Insufficient samples')
    medians = {k: statistics.median(v) for k, v in samples.items()}
    groups = {}
    for (path, op, dtype, observer, count), target in sorted(medians.items()):
        if path != 'preset_raw':
            continue
        control_key = ('preset_control', None, dtype, observer, count)
        if control_key not in medians:
            raise ValueError(f'Missing paired control: {control_key}')
        group = groups.setdefault(f'{op}/{dtype}', {'source': 'dense', 'observations': []})
        group['observations'].append([observer, count, target-medians[control_key]])
    source = {
        'path': str(raw_path.resolve()), 'sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        'manifest': str(manifest_path.resolve()),
        'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'contract': 'count mask before SYS_CNT; raw CCE plus observer; matched target-control',
        'selected_paths': sorted(selected_paths),
        'raw_samples_current_binary': sum(map(len, samples.values())),
        'measurement_groups': len(samples), 'minimum_samples': min(map(len, samples.values())),
        'sample_gate': 'PASS', 'correctness_gate': 'PASS', 'binary_gate': 'PASS',
    }
    return source, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--build-manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=CALIBRATION_DIR/'vector_tail_observations.json')
    args = parser.parse_args()
    source, groups = import_run(args.run_dir, args.build_manifest)
    existing = json.loads(args.out.read_text())
    existing['sources']['dense'] = source
    for key, group in groups.items():
        existing['groups'][key] = group
    args.out.write_text(json.dumps(existing, indent=2)+'\n')
    print(json.dumps({'groups': len(groups), 'source': source}, indent=2))


if __name__ == '__main__':
    main()
