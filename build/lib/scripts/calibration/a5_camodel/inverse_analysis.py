"""Validated repeated completion measurements and original-formula calibration."""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np
from scipy.optimize import least_squares
import yaml
from finite_analysis import analyze_case, require, write_csv, configured_gbps
from finite_suite import PATHS, REPO, digest, save_json
from inverse_model import MODEL
from inverse_suite import SHARED


def analyze(root, manifest, refresh=False):
    state = json.loads((root/'run_state.json').read_text()) if (root/'run_state.json').exists() else {'attempts': []}
    rows, excluded = [], []
    signature = digest(Path(__file__)) + digest(Path(__file__).with_name('finite_analysis.py')) + digest(root/'manifest.json')
    for attempt in state['attempts']:
        if attempt['status'] == 'running': continue
        folder = Path(attempt['directory'])
        cache = root/'derived'/f'attempt_{attempt["id"]:03d}.json'
        if cache.exists() and not refresh:
            cached = json.loads(cache.read_text())
            if cached['signature'] == signature:
                rows.extend(cached['rows']); excluded.extend(cached['excluded'])
                continue
        good, bad = [], []
        log = (folder/'msprof_run.log').read_text(errors='replace') if (folder/'msprof_run.log').exists() else ''
        configs = list(folder.glob('OPPROF_*_config.json'))
        for cid in attempt['cases']:
            case = manifest['cases'][cid]
            try:
                require(attempt.get('exit_code') == 0 and attempt['status'] == 'finished', 'profiler did not finish successfully')
                require(all(s in log for s in ('BATCH_DONE', 'Profiling running finished. All task success.',
                                               'Op profiling finish. Welcome to next use.')), 'missing success markers')
                require(configs, 'actual simulator configuration missing')
                require(all(json.loads(p.read_text()).get('L2CACHE', {}).get('cache_enable') == 0 for p in configs), 'L2 enabled')
                traces = list(folder.glob(f'OPPROF_*/{case["kernel_name"]}/*/simulator/trace.json'))
                if not traces and len(attempt['cases']) == 1:
                    traces = list(folder.glob('OPPROF_*/simulator/trace.json'))
                require(len(traces) == 1, 'missing or ambiguous per-kernel trace')
                row, cores = analyze_case(case, traces[0], log)
                row['attempt'] = attempt['id']
                save_json(root/'derived'/f'{cid:03d}_attempt_{attempt["id"]}.json', dict(summary=row, per_core=cores))
                good.append(row)
            except (ValueError, KeyError, TypeError, FileNotFoundError, json.JSONDecodeError) as error:
                bad.append(dict(id=cid, attempt=attempt['id'], reason=str(error)))
        save_json(cache, dict(signature=signature, rows=good, excluded=bad))
        rows.extend(good); excluded.extend(bad)
    save_json(root/'measurements.json', rows)
    save_json(root/'excluded.json', excluded)
    write_csv(root/'measurements.csv', rows)
    points = aggregate(rows)
    save_json(root/'points.json', points)
    write_csv(root/'points.csv', points)
    save_json(root/'coverage.json', [dict(c, valid_repetitions=sum(r['id']==c['id'] for r in rows)) for c in manifest['cases']])
    print(f'ANALYZE observations={len(rows)} points={len(points)}/{len(manifest["cases"])} excluded={len(excluded)}', flush=True)
    return rows


def aggregate(rows):
    groups = {}
    for row in rows:
        require(row['repeats'] == 1 and row['role'] in ('fit', 'validate', 'local_scale'), 'streaming/unknown role cannot enter completion aggregation')
        groups.setdefault(row['id'], []).append(row)
    points = []
    for cid, observations in sorted(groups.items()):
        first = observations[0]
        require(all(all(r[k] == first[k] for k in ('op', 'cores', 'bytes', 'role')) for r in observations), 'coordinate/role changed across repetitions')
        field = 'common_span_us' if first['op'] in SHARED else 'median_core_us'
        values = [float(r[field]) for r in observations]
        median = statistics.median(values)
        points.append(dict(id=cid, op=first['op'], path=first['path'], cores=first['cores'], bytes=first['bytes'],
                           repeats=1, role=first['role'], count=len(values), observed_us=median,
                           range_us=max(values)-min(values), min_us=min(values), max_us=max(values),
                           mad_us=statistics.median(abs(v-median) for v in values), values_us=values,
                           start_skew_us=statistics.median(r['start_skew_us'] for r in observations),
                           min_core_us=min(r['min_core_us'] for r in observations),
                           max_core_us=max(r['max_core_us'] for r in observations),
                           common_span_us=statistics.median(r['common_span_us'] for r in observations)))
    return points


def predicted_us(params, point):
    n = point['cores'] if point['op'] in SHARED else 1
    request = dict(burst=1, burst_len=point['bytes'], core_count=n)
    return n*point['bytes']/(1000*configured_gbps(dict(params, model=MODEL), request))


def fit_parameters(points, shared, start=None):
    require(points and all(p['role'] == 'fit' and p['repeats'] == 1 for p in points), 'optimizer accepts only single-copy training coordinates')
    require(len({p['bytes'] for p in points}) >= 4, 'need four distinct training payloads')
    if shared: require(len({p['cores'] for p in points}) >= 3, 'need three distinct training core counts')
    def unpack(x):
        return dict(model=MODEL, b0_gbps_per_core=float(math.exp(x[0])), core_alpha=float(x[3]) if shared else 0.,
                    d0_bytes=float(math.exp(x[1])), data_beta=float(x[2]))
    def pack(p):
        return [math.log(p['b0_gbps_per_core']), math.log(p['d0_bytes']), p['data_beta']] + ([p['core_alpha']] if shared else [])
    def residual(x):
        params = unpack(x)
        return np.array([math.log(predicted_us(params, p)/p['observed_us']) for p in points])
    lower = [math.log(.01), math.log(.01), .1] + ([0.] if shared else [])
    upper = [math.log(1e6), math.log(1e8), 4.] + ([2.] if shared else [])
    starts = [pack(start)] if start else [[math.log(b), math.log(d), beta]+([.1] if shared else [])
                  for b in (40., 460.) for d in (2000., 16000.) for beta in (.8, 1.3)]
    fits = [least_squares(residual, x, bounds=(lower, upper), loss='soft_l1', f_scale=.1,
                          max_nfev=2000, ftol=1e-11, xtol=1e-11, gtol=1e-11) for x in starts]
    best = min(fits, key=lambda f: f.cost)
    require(best.success, 'optimizer did not converge')
    return unpack(best.x)


def errors_for(points, params):
    return [abs(predicted_us(params,p)-p['observed_us'])/max(p['observed_us'], .1) for p in points]


def per_core_extrema_error(point, params, normalized=True):
    predicted = predicted_us(params, point)
    return max(abs(predicted-observed)/(max(observed, .1) if normalized else observed)
               for observed in (point['min_core_us'], point['max_core_us']))


def separability(points):
    """A necessary condition of the original formula, independent of parameters."""
    table = {(p['cores'], p['bytes']): p for p in points if p['role'] == 'fit'}
    ns = sorted({n for n, d in table})
    ds = sorted({d for n, d in table})
    if len(ns) < 2: return None
    worst = None
    for n in ns[1:]:
        for da in ds:
            for db in ds:
                if da >= db or not all(k in table for k in ((ns[0],da),(n,da),(ns[0],db),(n,db))): continue
                cross = (table[n, da]['observed_us']/table[ns[0], da]['observed_us']) / (table[n, db]['observed_us']/table[ns[0], db]['observed_us'])
                gap = abs(math.log(cross))
                item = dict(cores=[ns[0], n], bytes=[da, db], observed_cross_ratio=cross,
                            expected_cross_ratio=1., minimum_max_log_error=gap/4,
                            minimum_symmetric_relative_error=math.tanh(gap/4))
                if worst is None or gap/4 > worst['minimum_max_log_error']: worst = item
    return worst


def core_power_law(points, role='fit'):
    """Bound unavoidable error when log(T) is not affine in log(N) at fixed D."""
    worst = None
    for d in sorted({p['bytes'] for p in points}):
        group = sorted((p for p in points if p['bytes'] == d and p['role'] == role), key=lambda p:p['cores'])
        for left in range(len(group)):
            for right in range(left+2, len(group)):
                a, b = group[left], group[right]
                for p in group[left+1:right]:
                    w = math.log(p['cores']/a['cores'])/math.log(b['cores']/a['cores'])
                    gap = abs(math.log(p['observed_us'])-(1-w)*math.log(a['observed_us'])-w*math.log(b['observed_us']))
                    bound = math.tanh(gap/2)
                    if worst is None or bound > worst['minimum_symmetric_relative_error']:
                        worst = dict(bytes=d, cores=[a['cores'],p['cores'],b['cores']],
                                     observed_us=[a['observed_us'],p['observed_us'],b['observed_us']],
                                     log_interpolation_weight=w, log_affine_gap=gap,
                                     minimum_max_log_error=gap/2, minimum_symmetric_relative_error=bound)
    return worst


def vector_domain_diagnostics(points):
    """Original-formula domain candidates; publishing them requires explicit selection."""
    diagnostics = {}
    for name, predicate in [('single_aiv', lambda n: n == 1), ('multiple_aiv', lambda n: n >= 2)]:
        selected = [p for p in points if predicate(p['cores'])]
        train = [p for p in selected if p['role'] == 'fit']
        validate = [p for p in selected if p['role'] == 'validate']
        try:
            params = fit_parameters(train, name == 'multiple_aiv')
            errors = errors_for(validate, params)
            diagnostics[name] = dict(parameters=params, training_ids=[p['id'] for p in train],
                                     validation_ids=[p['id'] for p in validate],
                                     validation_mean_error=float(np.mean(errors)) if errors else None,
                                     validation_max_error=max(errors) if errors else None)
        except ValueError as error:
            diagnostics[name] = dict(reason=str(error))
    return diagnostics


def baseline_time_us(root, params, point, previous_comparisons):
    """Use frozen comparison values when an archived model no longer exists."""
    n = point['cores'] if point['op'] in SHARED else 1
    request = dict(burst=1, burst_len=point['bytes'], core_count=n)
    try:
        return n*point['bytes']/(1000*configured_gbps(params, request))
    except KeyError as error:
        if 'Unknown performance function' not in str(error):
            raise
    hashes_path = root/'reference_sha256.json'
    hashes = json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
    snapshot = 'reference/performance_950PR_9599.yaml'
    require(hashes.get(snapshot) == digest(root/snapshot),
            'retired baseline model requires a verified configuration snapshot')
    matches = [r for r in previous_comparisons
               if all(int(r[k]) == point[k] for k in ('id', 'op', 'cores', 'bytes', 'repeats'))
               and r['role'] == point['role']]
    require(len(matches) == 1, 'retired baseline model has no unique frozen comparison for this coordinate')
    value = float(matches[0]['before_us'])
    require(math.isfinite(value) and value > 0, 'invalid frozen baseline time')
    return value


def fit_all(root, manifest, bootstrap=500, refresh=True):
    snapshot = root/'reference/performance_950PR_9599.yaml'
    require(snapshot.is_file(), 'fit requires --reference-config with the archived 9599 bandwidth curves')
    before = yaml.safe_load(snapshot.read_text())
    require(all(path in before.get('bandwidth', {}).get('paths', {}) for path in PATHS.values()),
            'fit requires all six bandwidth paths in the frozen reference profile')
    points = aggregate(analyze(root, manifest, refresh=refresh))
    previous_comparisons = []
    if (root/'fit_comparison.json').exists():
        previous_comparisons = json.loads((root/'fit_comparison.json').read_text())
    elif (root/'fit_comparison.csv').exists():
        with (root/'fit_comparison.csv').open() as stream:
            previous_comparisons = list(csv.DictReader(stream))
    result = dict(model=MODEL, fully_ready=False, paths={})
    comparisons = []
    rng = np.random.default_rng(9599)
    for op, path in PATHS.items():
        selected = [p for p in points if p['op'] == op]
        train = [p for p in selected if p['role'] == 'fit']
        validate = [p for p in selected if p['role'] == 'validate']
        expected = [c for c in manifest['cases'] if c['op'] == op]
        required = 3 if op in SHARED else 2
        missing = [c['id'] for c in expected if not any(p['id'] == c['id'] and p['count'] >= required for p in selected)]
        try:
            params = fit_parameters(train, op in SHARED)
        except ValueError as error:
            result['paths'][path] = dict(parameters=None, quality=dict(passed=False, reasons=[str(error)]))
            continue
        validation_errors = errors_for(validate, params)
        large = [abs(predicted_us(params,p)-p['observed_us'])/p['observed_us'] for p in validate if p['bytes'] >= 65536]
        scale_errors = [per_core_extrema_error(p, params)
                        for p in selected if p['role'] == 'local_scale']
        large += [per_core_extrema_error(p, params, normalized=False)
                  for p in selected if p['role'] == 'local_scale' and p['bytes'] >= 65536]
        noisy = [p['id'] for p in selected if p['range_us'] > max(.05*p['observed_us'],.02)]
        reasons = []
        if missing: reasons.append('missing required independent repetitions')
        if not validation_errors or np.mean(validation_errors) > .1 or max(validation_errors) > .2:
            reasons.append('held-out error exceeds mean 10% / max 20%')
        if not large or max(large) > .1: reasons.append('large-payload error exceeds 10%')
        if scale_errors and max(scale_errors) > .2: reasons.append('private per-core scaling check exceeds 20%')
        if noisy: reasons.append('raw repetition range exceeds max(5% median, 0.02 us)')
        intervals = {}
        draws = []
        if bootstrap and not missing:
            for _ in range(bootstrap):
                # Resample repetitions, and training coordinates, preserving
                # each core-count stratum. Holdouts never enter the optimizer.
                sampled = []
                for n in sorted({p['cores'] for p in train}):
                    group = [p for p in train if p['cores'] == n]
                    for ix in rng.integers(0, len(group), len(group)):
                        p = group[ix]
                        values = rng.choice(p['values_us'], size=p['count'], replace=True)
                        sampled.append(dict(p, observed_us=float(np.median(values))))
                if len({p['bytes'] for p in sampled}) < 4: continue
                draws.append(fit_parameters(sampled, op in SHARED, start=params))
            intervals = {key: [float(v) for v in np.percentile([d[key] for d in draws], [2.5,97.5])]
                         for key in params if key != 'model'} if draws else {}
        quality = dict(passed=not reasons, reasons=reasons, missing_ids=missing,
                       noisy_ids=noisy, validation_mean_error=float(np.mean(validation_errors)) if validation_errors else None,
                       validation_max_error=max(validation_errors) if validation_errors else None,
                       large_payload_max_error=max(large) if large else None,
                       training_mean_error=float(np.mean(errors_for(train,params))),
                       local_scale_max_error=max(scale_errors) if scale_errors else None)
        result['paths'][path] = dict(parameters=params, confidence_95=intervals,
                                    bootstrap_requested=bootstrap, bootstrap_valid_draws=len(draws), quality=quality,
                                    training_ids=[p['id'] for p in train], validation_ids=[p['id'] for p in validate],
                                    separability=separability(train), core_power_law=core_power_law(train),
                                    validation_core_power_law=core_power_law(validate, role='validate'))
        if op in (3,4):
            result['paths'][path]['domain_candidates'] = vector_domain_diagnostics(selected)
        for p in selected:
            old_t = baseline_time_us(root, before['bandwidth']['paths'][path], p, previous_comparisons)
            comparisons.append(dict(p, predicted_us=predicted_us(params,p), before_us=old_t,
                                    normalized_error=errors_for([p],params)[0]))
        print(f'FIT {path} passed={quality["passed"]} mean={quality["validation_mean_error"]} max={quality["validation_max_error"]} noisy={len(noisy)}', flush=True)
    result['fully_ready'] = all(p['quality']['passed'] for p in result['paths'].values())
    result['measurement_sha256'] = digest(root/'measurements.json')
    result['manifest_sha256'] = digest(root/'manifest.json')
    import scipy
    import matplotlib
    save_json(root/'reference/fit_environment.json', dict(
        python=sys.version, executable=sys.executable, numpy=np.__version__, scipy=scipy.__version__,
        matplotlib=matplotlib.__version__, pyyaml=yaml.__version__,
        bootstrap_requested=bootstrap, seed=9599,
    ))
    save_json(root/'fit_quality.json', result)
    save_json(root/'fit_comparison.json', comparisons)
    write_csv(root/'fit_comparison.csv', comparisons)
    candidate = before
    # Review artifact contains every converged candidate, including rejected
    # paths. apply_results gates publication or records explicit vector selection.
    for path, item in result['paths'].items():
        if item['parameters']: candidate['bandwidth']['paths'][path] = item['parameters']
    (root/'performance_950PR_9599.candidate.yaml').write_text(yaml.safe_dump(candidate, sort_keys=False))
    from inverse_report import generate_report
    generate_report(root, manifest, result, comparisons)
    return result


def apply_results(root, manifest, target, *, select_best_vectors=False):
    require(not (root/'preview.json').exists(), 'preview snapshot cannot publish configuration; use its source run')
    target = target.resolve()
    require(not target.is_relative_to((REPO/'core/config/arc_config').resolve()),
            'archived calibration can only update an external profile')
    require(not target.is_relative_to((root/'reference').resolve()),
            'copy the frozen reference profile before applying calibration')
    require(target.is_file(), 'apply target must be an existing copy of the archived performance YAML')
    result = fit_all(root, manifest)
    before = yaml.safe_load((root/'reference/performance_950PR_9599.yaml').read_text())
    current = yaml.safe_load(target.read_text())
    selection_path = root/'vector_selection.json'
    previous_selection = json.loads(selection_path.read_text()) if selection_path.exists() else None
    selection = None
    if select_best_vectors:
        from inverse_selection import select_vectors
        selection = select_vectors(root, result)
    elif previous_selection and previous_selection['measurement_sha256'] == result.get('measurement_sha256'):
        # Preserve an explicitly published selection on an ordinary rerun.
        if all(current['bandwidth']['paths'][path] == item['parameters']
               for path, item in previous_selection['paths'].items()):
            selection = previous_selection
    selected = selection['paths'] if selection else {}
    text = target.read_text()
    applied = []
    for path, item in result['paths'].items():
        if not item['quality']['passed'] and path not in selected: continue
        params = selected[path]['parameters'] if path in selected else item['parameters']
        allowed = [before['bandwidth']['paths'][path], params]
        if previous_selection and path in previous_selection['paths']:
            allowed.append(previous_selection['paths'][path]['parameters'])
        require(current['bandwidth']['paths'][path] in allowed, 'concurrent configuration edit: '+path)
        pattern = rf'^    {re.escape(path)}:\n(?:^      .*\n|^\n)*'
        block = '    '+path+':\n'+''.join('      '+line+'\n' for line in yaml.safe_dump(params, sort_keys=False).splitlines())
        text, count = re.subn(pattern, lambda _: block, text, count=1, flags=re.M)
        require(count == 1, 'cannot locate config block: '+path)
        applied.append(path)
    retained = [path for path in result['paths'] if path not in applied]
    header = '\n'.join([
        '# BEGIN CAModel inverse calibration',
        '# Ascend950PR_9599: globally synchronized single-COPY completion.',
        '# Decimal GB/s; physical bytes per AIC/AIV; CAModel 1800 MHz, no clock rescaling.',
        '# Passed original-formula calibration: '+(', '.join(p for p in applied if result['paths'][p]['quality']['passed']) or 'none'),
        '# Explicitly selected by validation error: '+(', '.join(selected) or 'none'),
        '# Retained existing parameters: '+(', '.join(retained) or 'none'),
        '# Four L2 curves were not recalibrated; see scripts/calibration/a5_camodel/INVERSE_README.md.',
        '# END CAModel inverse calibration',
        '',
    ])
    text = header + re.sub(r'^# BEGIN CAModel inverse calibration\n.*?^# END CAModel inverse calibration\n',
                           '', text, count=1, flags=re.M|re.S)
    temporary = target.with_suffix('.yaml.tmp')
    temporary.write_text(text); temporary.replace(target)
    if selection:
        save_json(selection_path, selection)
    save_json(root/'applied.json', dict(paths=applied, retained=retained, target=str(target),
                                      fully_ready=result['fully_ready'], sha256=digest(target),
                                      selected_vector_paths=list(selected),
                                      measurement_sha256=result.get('measurement_sha256')))
    return result
