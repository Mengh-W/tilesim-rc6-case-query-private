"""Read Triton measurements, fit TileOp costs, and assess calibration quality."""
import csv
import hashlib
import json
import logging
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

CSV_HEADERS = ('id env_id api_type compute_type api_name elements repeat_count dependency '
    'input_shape input_data_type input_data_format output_shape output_data_type '
    'output_data_format latency cycles gmt_create gmt_update is_delete').split()

POLICY = dict(max_train_ape_pct=25., max_holdout_ape_pct=25., max_p90_jitter_pct=10.,
              absolute_tolerance_us=.002, warning_ape_pct=5.)


class InvalidCalibration(ValueError):
    """The calibration plan or its observations cannot produce a valid cost model."""


class NoUsableCalibration(InvalidCalibration):
    """The requested mode has no measured runs or no runs that pass quality checks."""


class CalibrationData:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        meta = json.loads((self.root/'case_combinations.json').read_text(encoding='utf-8'))
        csv_path = self.root/'performance_results.csv'
        self.csv_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        if self.csv_sha256 != meta['csv_sha256']:
            raise ValueError('Raw performance CSV checksum mismatch')
        collections = meta.get('collections') or {
            meta['plan']['identity']: dict(plan=meta['plan'], samples=meta['samples'])}
        self.contract = next(iter(collections.values()))['plan']['contract']
        self.plans = {}
        self.rows = defaultdict(list)
        links = {}
        for key, collection in collections.items():
            if collection['plan']['contract'] != self.contract:
                raise ValueError('Incompatible measurement contracts in calibration directory')
            self.plans[key] = (collection['plan'], collection.get('session', {}))
            for link in collection['samples']:
                if link['id'] in links:
                    raise ValueError('Duplicate sample identity')
                links[link['id']] = (key, link)
        with csv_path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != CSV_HEADERS:
                raise ValueError('Performance CSV schema/order mismatch')
            for row in reader:
                key, link = links.pop(int(row['id']))
                value = float(row['latency'])
                if not math.isfinite(value) or value <= 0 or row['is_delete'] not in ('0', ''):
                    raise ValueError('Invalid/deleted timing sample')
                if row['api_type'] != 'triton':
                    raise ValueError('Triton costmodel requires Triton observations')
                link['latency_us'] = value
                self.rows[key, link.get('run', 0)].append(link)
        if links:
            raise ValueError('Missing raw measurement records')
        if not self.rows:
            raise ValueError('Calibration directory has no samples')

    def models(self, *, barrier=False):
        """Use every measured run. Local case IDs and timing boundaries belong to its plan."""
        if type(barrier) is not bool:
            raise ValueError('barrier must be boolean')
        models = []
        rejected_runs = []
        empty_ids = {}
        for key, (plan, _) in self.plans.items():
            try:
                empty_ids[key] = _validate_plan(plan)
            except InvalidCalibration as exc:
                raise InvalidCalibration(f'{key}: {exc}') from exc
        for (key, run), rows in sorted(self.rows.items()):
            plan, session = self.plans[key]
            if barrier not in plan.get('barrier_modes', [False]):
                continue
            cores = {row.get('physical_core') for row in rows}
            if len(cores) > 1:
                raise ValueError('Mixed physical cores in calibration run')
            try:
                model = _fit_run(plan, rows, barrier, empty_ids[key])
            except InvalidCalibration as exc:
                reason = f'{key} run {run} barrier={barrier}: {exc}'
                logging.getLogger(__name__).warning('%s', reason)
                rejected_runs.append(reason)
                continue
            model['run'] = run
            model['quality'] = assess(plan, rows, model)
            quality = model['quality']['profiles']
            failed_anchors = {anchor: quality[anchor]['reasons'] for anchor in plan['anchor_keys']
                              if not quality[anchor]['accepted']}
            if failed_anchors:
                reason = f'{key} run {run} barrier={barrier}: rejected required anchors: {failed_anchors}'
                logging.getLogger(__name__).warning('%s', reason)
                rejected_runs.append(reason)
                continue
            model['dataset'] = key
            model['csv_sha256'] = self.csv_sha256
            model['session'] = session
            model['physical_core'] = next(iter(cores))
            model['sample_ids_by_case'] = {}
            for row in rows:
                model['sample_ids_by_case'].setdefault(row['case_id'], []).append(row['id'])
            models.append(model)
        if not models:
            if rejected_runs:
                raise NoUsableCalibration('\n'.join(rejected_runs))
            raise NoUsableCalibration(f'No calibration for barrier={barrier} in calibration directory')
        return models


@lru_cache(maxsize=4)
def _cached(directory, fingerprints):
    return CalibrationData(directory)


def load_data(directory):
    root = Path(directory).resolve()
    fingerprints = tuple((p.stat().st_size, p.stat().st_mtime_ns)
        for p in (root/'performance_results.csv', root/'case_combinations.json'))
    return _cached(str(root), fingerprints)


def _validate_plan(plan):
    """Check the shared timing-window definition before selecting any runs."""
    if 'barrier_modes' in plan:
        modes = plan['barrier_modes']
        if (not isinstance(modes, (list, tuple)) or not modes
                or any(type(b) is not bool for b in modes) or len(set(modes)) != len(modes)):
            raise InvalidCalibration('Invalid barrier modes')
        if any(type(c.get('barrier')) is not bool or (c['kind'] != 'empty' and c['barrier'] not in modes)
               for c in plan['cases']):
            raise InvalidCalibration('Missing or inconsistent case barrier mode')
    empty_cases = [case['case_id'] for case in plan['cases'] if case['kind'] == 'empty']
    if len(empty_cases) != 1:
        raise InvalidCalibration(f'Expected one empty timing window in the plan, found {len(empty_cases)}')
    if not plan['anchor_keys'] or set(plan['anchor_keys']) - plan['packets'].keys():
        raise InvalidCalibration('Missing busy-boundary anchor in the plan')
    if len(set(plan['anchor_keys'])) != len(plan['anchor_keys']):
        raise InvalidCalibration('Duplicate busy-boundary anchor in the plan')
    return empty_cases[0]


def fit(plan, rows, *, barrier=False):
    """Fit independent probes from the selected run. All anchors must be valid."""
    if type(barrier) is not bool:
        raise ValueError('barrier must be boolean')
    return _fit_run(plan, rows, barrier, _validate_plan(plan))


def _fit_run(plan, rows, barrier, empty_id):
    samples = defaultdict(list)
    for row in rows:
        samples[row['case_id']].append(row['latency_us'])
    med = {cid: float(np.median(values)) for cid, values in samples.items()}
    if empty_id not in med:
        raise InvalidCalibration(f'Missing samples for empty timing window {empty_id}')
    training = defaultdict(list)
    for case in plan['cases']:
        if case['kind'] == 'independent' and case['split'] == 'train' and case.get('barrier', False) == barrier:
            training[case['packet_key']].append(case)
    profiles, invalid = {}, {}
    for key, spec in plan['packets'].items():
        try:
            profiles[key] = fit_packet(spec, training[key], med,
                completion_only=key in plan.get('completion_only_packets', []) and key not in plan['anchor_keys'])
        except (InvalidCalibration, np.linalg.LinAlgError) as exc:
            invalid[key] = str(exc)
    if set(plan['anchor_keys']) - profiles.keys():
        raise InvalidCalibration('Missing/invalid busy-boundary anchor')
    anchors = [profiles[key]['first_window_us']-profiles[key]['occupancy_us'] for key in plan['anchor_keys']]
    busy = float(np.median(anchors))
    if busy < 0:
        raise InvalidCalibration('Invalid busy-boundary normalization')
    for key, profile in list(profiles.items()):
        profile['completion_us'] = profile['first_window_us'] - busy
        if profile['completion_us'] <= 0:
            if key in plan['anchor_keys']:
                raise InvalidCalibration(f'Invalid completion normalization: {key}; '
                    f'first_window_us={profile["first_window_us"]:.9g}, boundary_us={busy:.9g}, anchor_values_us={anchors}')
            invalid[key] = 'Invalid completion normalization'
            del profiles[key]
    return dict(barrier=barrier, contract=plan['contract'], profiles=profiles, invalid_profiles=invalid,
        boundary_us=busy, idle_window_us=med[empty_id], busy_anchor_values_us=anchors)


def fit_packet(spec, selected, med, *, completion_only=False):
    if completion_only:
        if (len(selected) < 3 or {c['k'] for c in selected} != {1}
                or not any(c['repeat_count'] == 1 for c in selected)):
            raise InvalidCalibration('Completion-only fit requires K=1 and at least three observations including N=1')
        x = np.array([[1, c['repeat_count']-1] for c in selected], float)
        if np.linalg.matrix_rank(x) != 2:
            raise InvalidCalibration('Insufficient N coverage')
    else:
        x = np.array([[1, c['k']*c['repeat_count']-1, c['repeat_count']-1] for c in selected], float)
        if len(selected) < 3 or np.linalg.matrix_rank(x) != 3:
            raise InvalidCalibration('Insufficient K/N coverage')
    ids = [c['case_id'] for c in selected]
    try:
        y = np.array([med[case_id] for case_id in ids])
    except KeyError as exc:
        raise InvalidCalibration(f'Missing training samples for case {exc.args[0]}') from exc
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    if completion_only:
        if not np.isfinite(beta).all() or beta[0] <= 0 or beta[1] <= 0:
            raise InvalidCalibration('Invalid/nonpositive completion-only fit')
        parameters = dict(fit_mode='completion_only', occupancy_us=None, loop_us=None,
            repeat_step_us=float(beta[1]))
    else:
        if beta[2] < 0:
            beta[:2] = np.linalg.lstsq(x[:, :2], y, rcond=None)[0]
            beta[2] = 0.
        if not np.isfinite(beta).all() or beta[0] <= 0 or beta[1] <= 0:
            raise InvalidCalibration('Invalid/nonpositive packet fit')
        parameters = dict(occupancy_us=float(beta[1]), loop_us=float(beta[2]))
    return dict(contract=spec, first_window_us=float(beta[0]), **parameters,
        train_case_ids=ids)


def predict_window(profile, k, n):
    if profile.get('fit_mode') == 'completion_only':
        if k != 1:
            raise ValueError('Completion-only fit cannot predict independent K>1')
        return profile['first_window_us'] + (n-1)*profile['repeat_step_us']
    return profile['first_window_us'] + (k*n-1)*profile['occupancy_us'] + (n-1)*profile['loop_us']


def assess(plan, rows, model):
    """Check the fit against training and holdout samples from the same run."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['case_id']].append(row['latency_us'])
    cases_by_packet = defaultdict(list)
    for case in plan['cases']:
        if case['kind'] == 'independent' and case.get('barrier', False) == model.get('barrier', False):
            cases_by_packet[case['packet_key']].append(case)
    results = {}
    for key, profile in model['profiles'].items():
        errors = {'train': [], 'holdout': []}
        jitter, failed, warnings = [], [], []
        for case in cases_by_packet[key]:
            values = groups.get(case['case_id'], [])
            if len(values) < 3:
                failed.append(dict(case_id=case['case_id'], reason='insufficient_samples'))
                continue
            truth = float(np.median(values))
            prediction = predict_window(profile, case['k'], case['repeat_count'])
            delta = abs(prediction-truth)
            ape = delta/truth*100
            spread = float((np.percentile(values, 90)-np.percentile(values, 10))/truth*100)
            errors[case['split']].append(ape)
            jitter.append(spread)
            limit = POLICY['max_'+case['split']+'_ape_pct']
            if ape > limit and delta > POLICY['absolute_tolerance_us']:
                failed.append(dict(case_id=case['case_id'], reason=case['split']+'_residual', ape_pct=ape))
            elif ape > POLICY['warning_ape_pct'] and delta > POLICY['absolute_tolerance_us']:
                warnings.append(dict(case_id=case['case_id'], reason=case['split']+'_residual', ape_pct=ape))
        if not errors['holdout']:
            failed.append(dict(reason='no_independent_holdout'))
        p90 = float(np.percentile(jitter, 90)) if jitter else None
        if p90 is not None and p90 > POLICY['max_p90_jitter_pct']:
            failed.append(dict(reason='sample_jitter', p90_pct=p90))
        results[key] = dict(accepted=not failed, train_max_ape_pct=max(errors['train'], default=None),
            holdout_max_ape_pct=max(errors['holdout'], default=None), p90_jitter_pct=p90, reasons=failed, warnings=warnings)
    for key, reason in model.get('invalid_profiles', {}).items():
        results[key] = dict(accepted=False, reasons=[dict(reason='invalid_fit', detail=reason)], warnings=[])
    return dict(policy=POLICY, profiles=results, accepted=sum(q['accepted'] for q in results.values()),
                total=len(results))
