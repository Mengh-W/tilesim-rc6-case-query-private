"""Fit 910B1 relative vector tails and regenerate YAML from unchanged calibration CSVs."""
from __future__ import annotations
import argparse
import csv
from copy import deepcopy
from decimal import Decimal
import json
import math
from pathlib import Path
import statistics
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / 'core/config/arc_config/910B1'
CALIBRATION_DIR = (Path(__file__).resolve().parents[4] / 'ascend_c_api_lib/benchmark/experiments/'
                   'ascend_c_api_a2_accuracy/calibration/910B1')
CAST_FITS = {'CONV_F322F16', 'CONV_F322BF16', 'CONV_F322F16A', 'CONV_F322BF16A'}
COUNT_MASK_PROFILES = {
    'VABS', 'VADD', 'VADDS', 'VDIV', 'VEXP', 'VMUL', 'VMULS', 'VSUB', 'VMAX', 'VMIN',
    'VMAXS', 'VMINS', 'RELU', 'VLRELU', 'LOG', 'VSQRT', 'VECTOR_DUP', 'VSEL', 'VSEL_MODE2',
}
ELEMENT_BYTES = {'FP16': 2, 'BF16': 2, 'FP32': 4, 'FP8': 1, 'INT8': 1, 'UINT8': 1,
                 'INT16': 2, 'UINT16': 2, 'INT32': 4, 'UINT32': 4, 'INT64': 8}
HEADER = '''# Shared linear completion parameters plus a signed partial-repeat correction.
# Common PIPE_V base: 16 cycles; intrinsic completion excludes mask/observer costs.
# Export rounds parameters strictly within 0.01 of an integer; fitted observations stay unchanged.
# Regenerate: python scripts/calibration/ascend_c_api/sync_910b1_vector_timing.py
# Original calibration CSVs stay unchanged; tail measurements are in ../ascend_c_api_lib/benchmark/experiments/ascend_c_api_a2_accuracy/calibration/910B1/.
'''


def linear(startup, slope):
    return {'model': 'linear_repeat_v1', 'startup_cycles': startup, 'cycles_per_beat': slope}


def round_near_integer_parameters(value):
    """Apply the export precision policy after fitting, without refitting tails."""
    if isinstance(value, dict):
        return {key: round_near_integer_parameters(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_near_integer_parameters(item) for item in value]
    if isinstance(value, float) and math.isfinite(value):
        nearest = round(value)
        # Decimal preserves the strict 0.01/0.99 boundary for values such as
        # 7.01, whose binary subtraction from 7 is slightly less than 0.01.
        if abs(Decimal(str(value)) - nearest) < Decimal('0.01'):
            return nearest
    return value


def fit_tail(group, width, legacy_computing, *, computing_override=None):
    """Discrete least-squares G, continuous A and C from full-repeat anchors.

    Dense: fit R=1,2, validate R=3. Sparse: fit one_barrier, validate restore_one.
    Observer intercepts never replace the independently calibrated absolute HEAD.
    An inline completion sweep can supply a more precise full-repeat slope.
    """
    observations = group['observations']
    observers = sorted({r[0] for r in observations})
    anchors = {o: {n: y for obs, n, y in observations if obs == o and n % width == 0}
               for o in observers}
    slopes = [a[2*width] - a[width] for a in anchors.values() if 2*width in a]
    measured_c = statistics.mean(slopes) if slopes else None
    computing = (computing_override if computing_override is not None
                 else measured_c if measured_c is not None else legacy_computing)
    if computing < 0:
        raise ValueError('Negative fitted computing slope')
    rows = []
    for observer, n, y in observations:
        if n % width == 0:
            continue
        k, t = divmod(n, width)
        # Relative tails must remove the full-repeat slope of their own
        # observer. Replacing it with a new stage-ladder slope would absorb
        # the difference between measurement protocols into the tail penalty.
        observer_c = (anchors[observer][2*width] - anchors[observer][width]
                      if 2*width in anchors[observer] else computing)
        delta = y - anchors[observer][width] - k * observer_c
        train = k < 2 if group['source'] == 'dense' else observer == 'one_barrier'
        rows.append((t, delta, train))
    train = [r for r in rows if r[2]]
    candidates = []
    for grain in (2**i for i in range(width.bit_length()) if 2**i <= width):
        def work(t):
            return computing * (math.ceil(t / grain) / math.ceil(width / grain) - 1)
        penalty = max(0., statistics.mean(delta-work(t) for t, delta, _ in train if t*(256//width) % 32))
        errors = [work(t) + penalty*(t*(256//width) % 32 != 0)-delta for t, delta, _ in train]
        candidates.append((statistics.mean(e*e for e in errors), grain, penalty))
    _, grain, penalty = min(candidates)
    params = {'model': 'aligned_repeat_tail_v1', 'granule_elements': grain,
              'alignment_bytes': 32, 'unaligned_cycles': round(penalty, 9)}
    metrics = {}
    for label, selected in [('train', train), ('validation', [r for r in rows if not r[2]])]:
        errors = [computing*(math.ceil(t/grain)/math.ceil(width/grain)-1)
                  +params['unaligned_cycles']*(t*(256//width) % 32 != 0)-delta
                  for t, delta, _ in selected]
        metrics[label] = {'points': len(errors), 'mae_cycles': round(statistics.mean(map(abs, errors)), 9),
                          'max_error_cycles': round(max(map(abs, errors)), 9)}
    return computing, params, {'status': 'fitted', 'dataset': group['source'],
                              'measured_computing_cycles': measured_c,
                              'computing_source': ('inline_completion_fit' if computing_override is not None
                                                   else 'full_repeat_fit' if slopes else 'legacy_calibration'),
                              **metrics}


def fit_completion(group):
    """Fit full-repeat completion from independent inline CCE measurements."""
    points = group['train']
    repeats, cycles = zip(*points)
    x_mean, y_mean = statistics.mean(repeats), statistics.mean(cycles)
    denominator = sum((x-x_mean)**2 for x in repeats)
    if not denominator:
        raise ValueError('Completion fitting requires distinct full-repeat anchors')
    computing = sum((x-x_mean)*(y-y_mean) for x, y in points)/denominator
    head = y_mean + (1-x_mean)*computing
    if group.get('fit_policy') == 'linear_with_issue_floor':
        # These 256-byte repeat profiles cannot issue faster than one cycle.
        # Keep fractional throughput above that floor: rounding every slope
        # loses the measured long-repeat increment of ADD/SUB/MUL.
        computing = max(1., computing)
        head = round(statistics.median(y-(x-1)*computing for x, y in points))
    if computing <= 0 or head <= 0:
        raise ValueError('Completion fit must have positive head and repeat costs')
    computing, head = round(computing, 6), round(head, 6)
    curve = linear(head-computing, computing)
    return computing, head, curve


def fit_rsqrt(observations):
    """Reproduce the native Rsqrt fit: shared dtypes, with API/tail holdouts.

    Completion observations already exclude the 16-cycle PIPE_V reference.
    Keep the original training repeats and matched tail anchors; do not apply
    the issue-floor policy used by the other completion datasets.
    """
    if observations['pipe_barrier_cycles'] != 16:
        raise ValueError('910B1 Rsqrt calibration requires the common 16-cycle PIPE_V base')
    points, tails = [], []
    for dtype in ('FP16', 'FP32'):
        width = 256 // ELEMENT_BYTES[dtype]
        by_count = {row['count']: row['completion_cycles']
                    for row in observations['groups'][f'VRSQRT/{dtype}']['observations']}
        points.extend((repeat, by_count[repeat * width]) for repeat in (1, 2, 4, 8, 16))
        tails.extend(by_count[count] - by_count[width] for count in (1, 8)
                     if count * ELEMENT_BYTES[dtype] % 32)
    x_mean = statistics.mean(x for x, _ in points)
    y_mean = statistics.mean(y for _, y in points)
    slope = sum((x-x_mean)*(y-y_mean) for x, y in points) / sum(
        (x-x_mean)**2 for x, _ in points)
    startup = y_mean - slope*x_mean
    return round_near_integer_parameters({dtype: {
        'completion_cycles': linear(round(startup, 6), round(slope, 6)),
        'tail_cycles': {'model': 'aligned_repeat_tail_v1',
                        'granule_elements': 256 // ELEMENT_BYTES[dtype],
                        'alignment_bytes': 32, 'unaligned_cycles': round(statistics.median(tails), 6)},
    } for dtype in ('FP16', 'FP32')})


def synchronized_config(csv_path: Path, current: dict, observations: dict | None = None,
                        completion_observations: dict | None = None,
                        barrier_observations: dict | None = None,
                        rsqrt_observations: dict | None = None) -> dict:
    if observations is None:
        observations = json.loads((CALIBRATION_DIR/'vector_tail_observations.json').read_text())
    if completion_observations is None:
        completion_observations = json.loads(
            (CALIBRATION_DIR/'vector_completion_observations.json').read_text())
    if barrier_observations is None:
        barrier_observations = json.loads(
            (CALIBRATION_DIR/'vector_barrier16_observations.json').read_text())
    if barrier_observations['pipe_barrier_cycles'] != 16:
        raise ValueError('910B1 completion calibration requires the common 16-cycle PIPE_V base')
    if rsqrt_observations is None:
        rsqrt_observations = json.loads(
            (CALIBRATION_DIR/'vector_rsqrt_observations.json').read_text())
    mask_cycles = barrier_observations['mask_protocol_cycles']
    boundary_cycles = barrier_observations['completion_boundary_cycles']
    completion_groups = {**completion_observations['groups'], **barrier_observations['groups']}
    vector = {key: value for key, value in current['vector'].items()
              if key not in ('source', 'beat_bytes')}
    unsupported = vector.get('unsupported_intrinsics', {}) or {}
    intrinsics = {}
    with csv_path.open(newline='') as file:
        for row in csv.DictReader(file):
            name, dtype = row['intrinsic'], row['d_type']
            blocked_dtypes = unsupported.get(name, ())
            if '*' in blocked_dtypes or dtype in blocked_dtypes:
                continue
            entries = intrinsics.setdefault(name, {})
            if dtype in entries:
                raise ValueError(f'Duplicate vector profile: {name}/{dtype}')
            if name in CAST_FITS and dtype == 'FP32':
                fit = deepcopy(vector['intrinsics'][name][dtype])
                if fit.get('model') != 'exp_fill_v1':
                    raise ValueError(f'Missing independent Cast fit: {name}')
                # One-time normalization of independently fitted Cast curves.
                # The original full-API fit contains the same count-mask and
                # completion observer as the scalar-count vector API harness.
                if 'mask_protocol_cycles' not in vector:
                    fit['c0'] -= mask_cycles + boundary_cycles
                entries[dtype] = fit
                continue
            c, h, old_terminal = (int(row[k]) for k in ('computing_cycles', 'head_cycles', 'interval_cycles'))
            legacy_c, legacy_h = c, h
            floor = int(row.get('min_tail_cycles') or 0)
            width = 256//ELEMENT_BYTES[dtype]
            state = name in ('SET_CMP_MASK', 'VCMPV_GT', 'VCMPVS_EQ')
            completion_group = completion_groups.get(f'{name}/{dtype}')
            fitted_c = None
            if completion_group is not None:
                fitted_c, h, fitted_completion = fit_completion(completion_group)
                c = fitted_c
            group = observations['groups'].get(f'{name}/{dtype}')
            measured_group = barrier_observations['groups'].get(f'{name}/{dtype}')
            new_tail_group = group is None and measured_group and any(
                r['count'] % width for r in measured_group['observations'])
            if new_tail_group:
                group = {'source': 'dense', 'observations': [
                    ['stage_ladder', r['count'], r['completion_cycles']]
                    for r in barrier_observations['groups'][f'{name}/{dtype}']['observations']
                ]}
            if group is not None:
                c, tail, _ = fit_tail(group, width, c, computing_override=fitted_c)
                if new_tail_group:
                    tail['unaligned_cycles'] = round(tail['unaligned_cycles'])
            else:
                # Initialization only; these are explicitly not measured fits.
                grain = width if floor >= legacy_c or legacy_c <= 1 else max(1, math.ceil(width/legacy_c))
                tail = {'model': 'aligned_repeat_tail_v1', 'granule_elements': grain,
                        'alignment_bytes': 32, 'unaligned_cycles': max(0, old_terminal-legacy_h+max(floor, legacy_c))}
            completion = c+old_terminal if state else h
            curves = {'completion_cycles': linear(completion-c, c)}
            if completion_group is not None:
                curves['completion_cycles'] = fitted_completion
            if state:
                curves['head_cycles'] = linear(0, h)
            else:
                curves['tail_cycles'] = tail
            if f'{name}/{dtype}' not in barrier_observations['groups'] and name != 'SET_CMP_MASK':
                # Normalize remaining legacy priors to intrinsic completion.
                # This is a reference conversion, not a new measured fit.
                offset = boundary_cycles + (mask_cycles if name in COUNT_MASK_PROFILES
                                            or name.startswith('CONV_') else 0)
                curve = curves['completion_cycles']
                if curve['startup_cycles'] + curve['cycles_per_beat'] > 0:
                    curve['startup_cycles'] -= offset
            entries[dtype] = curves
    # Newly measured instruction/dtype pairs need no synthetic legacy CSV row.
    for key, group in completion_groups.items():
        name, dtype = key.split('/')
        if dtype in intrinsics.get(name, {}):
            continue
        if '*' in unsupported.get(name, ()) or dtype in unsupported.get(name, ()):
            continue
        c, h, completion = fit_completion(group)
        _, tail, _ = fit_tail(observations['groups'][key], 256//ELEMENT_BYTES[dtype], c,
                              computing_override=c)
        curves = {'completion_cycles': completion, 'tail_cycles': tail}
        intrinsics.setdefault(name, {})[dtype] = curves
    if not intrinsics:
        raise ValueError(f'Empty vector source: {csv_path}')
    # Raw scalar-clamp aliases are the same instruction without API mask setup.
    for name in ('VMAXS', 'VMINS'):
        for dtype in ('FP16', 'FP32'):
            intrinsics[name+'_RAW'][dtype] = deepcopy(intrinsics[name][dtype])
    for dtype, profile in fit_rsqrt(rsqrt_observations).items():
        blocked = unsupported.get('VRSQRT', ())
        if '*' not in blocked and dtype not in blocked:
            intrinsics.setdefault('VRSQRT', {})[dtype] = profile
    # Preserve presentation order, but regenerate values independently of YAML.
    intrinsics = {name: intrinsics[name]
                  for name in dict.fromkeys((*vector['intrinsics'], *intrinsics))
                  if name in intrinsics}
    vector['pipe_barrier_cycles'] = 16
    vector['mask_protocol_cycles'] = mask_cycles
    vector['completion_boundary_cycles'] = boundary_cycles
    return {**current, 'vector': round_near_integer_parameters({
        'pipe_barrier_cycles': vector['pipe_barrier_cycles'], **vector, 'intrinsics': intrinsics})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--calibration-dir', type=Path, default=CALIBRATION_DIR,
                        help='Offline 910B1 observations in the Ascend C API experiment')
    args = parser.parse_args()
    path = CONFIG_DIR/'vec_910B1.yaml'
    current = yaml.safe_load(path.read_text())
    observations = json.loads((args.calibration_dir/'vector_tail_observations.json').read_text())
    completion_observations = json.loads(
        (args.calibration_dir/'vector_completion_observations.json').read_text())
    barrier_observations = json.loads(
        (args.calibration_dir/'vector_barrier16_observations.json').read_text())
    rsqrt_observations = json.loads(
        (args.calibration_dir/'vector_rsqrt_observations.json').read_text())
    expected = synchronized_config(CONFIG_DIR/'vec_cycle_910B1.csv', current,
                                   observations, completion_observations, barrier_observations,
                                   rsqrt_observations)
    content = HEADER+yaml.safe_dump(expected, sort_keys=False, default_flow_style=None, width=180)
    if args.check:
        if path.read_text() != content:
            raise SystemExit(f'Out of date: {path}')
    else:
        path.write_text(content)
    tails = {f'{name}/{dtype}' for name, dtypes in expected['vector']['intrinsics'].items()
             for dtype, item in dtypes.items() if 'tail_cycles' in item}
    measured_tail_keys = observations['groups'].keys() | {
        key for key, group in barrier_observations['groups'].items()
        if any(r['count'] % (256//ELEMENT_BYTES[key.split('/')[1]])
               for r in group['observations'])}
    measured_tail_keys |= {f'VRSQRT/{dtype}' for dtype in ('FP16', 'FP32')}
    fitted = len(tails & measured_tail_keys)
    print(f"Vector profiles synchronized; {fitted} fitted tails, "
          f"{len(tails)-fitted} uncalibrated priors (coverage from offline observations)")


if __name__ == '__main__':
    main()
