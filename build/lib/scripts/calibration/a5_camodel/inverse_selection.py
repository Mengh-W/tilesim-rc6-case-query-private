"""Select complete-domain vector fits using the final repeated measurements."""
import json
from pathlib import Path
import statistics

import yaml

from finite_analysis import require, write_csv
from finite_suite import digest
from inverse_analysis import errors_for
from inverse_suite import MODEL


def rank_candidates(points, candidates):
    validation = [p for p in points if p['role'] == 'validate']
    require(validation and all(p['repeats'] == 1 for p in points), 'single-copy validation data required')
    ranked = []
    for candidate in candidates:
        params = candidate['parameters']
        require(params['model'] == MODEL, 'selection requires the original formula')
        errors = errors_for(validation, params)
        large = errors_for([p for p in validation if p['bytes'] >= 65536], params)
        ranked.append(dict(candidate, validation_mean_error=statistics.mean(errors),
                           validation_max_error=max(errors), large_payload_max_error=max(large) if large else None))
    require(ranked, 'no candidate parameters')
    return sorted(ranked, key=lambda r: (r['validation_mean_error'], r['validation_max_error'], r['name']))


def select_vectors(root, result):
    points = json.loads((root/'points.json').read_text())
    sources = [('final', root/'fit_quality.json', result)]
    first = root/'first_round/fit_quality.json'
    if first.exists():
        preview = json.loads((first.parent/'preview.json').read_text())
        require(Path(preview['source_root']).resolve() == root.resolve(), 'preview belongs to a different experiment')
        archived = json.loads(first.read_text())
        require(archived['manifest_sha256'] == result['manifest_sha256'], 'candidate sampling manifest differs')
        sources.append(('first_round', first, archived))
    before = yaml.safe_load((root/'reference/performance_950PR_9599.yaml').read_text())['bandwidth']['paths']
    selection = dict(
        criterion='minimum mean normalized error, then maximum error, on final validation-coordinate medians',
        validation_used_for_model_selection=True,
        measurement_sha256=result['measurement_sha256'], manifest_sha256=result['manifest_sha256'],
        paths={},
    )
    table = []
    for path in ('GM->UB', 'UB->GM'):
        selected = [p for p in points if p['path'] == path]
        require(not result['paths'][path]['quality']['missing_ids'], 'vector measurements are incomplete')
        candidates = [dict(name='previous_config', parameters=before[path],
                           source=str(root/'reference/performance_950PR_9599.yaml'))]
        for label, file, data in sources:
            item = data['paths'][path]
            candidates.append(dict(name=label+'_global', parameters=item['parameters'],
                                   source=str(file), source_sha256=digest(file)))
            domains = item.get('domain_candidates', item.get('domain_diagnostics_not_applied', {}))
            if all(domains.get(key, {}).get('parameters') for key in ('single_aiv', 'multiple_aiv')):
                params = dict(domains['multiple_aiv']['parameters'])
                params['single_core'] = {k: v for k, v in domains['single_aiv']['parameters'].items() if k != 'model'}
                candidates.append(dict(name=label+'_single_multiple', parameters=params,
                                       source=str(file), source_sha256=digest(file)))
        ranked = rank_candidates(selected, candidates)
        noisy = [p['id'] for p in selected if p['range_us'] > max(.05*p['observed_us'], .02)]
        selection['paths'][path] = dict(
            ranked[0], candidates=ranked, noisy_ids=noisy,
            validation_ids=[p['id'] for p in selected if p['role'] == 'validate'],
            quality_thresholds_passed=(not noisy and ranked[0]['validation_mean_error'] <= .1
                                      and ranked[0]['validation_max_error'] <= .2
                                      and ranked[0]['large_payload_max_error'] is not None
                                      and ranked[0]['large_payload_max_error'] <= .1),
            note='Explicitly selected despite repetition variability; validation was used for version selection.',
        )
        table.extend(dict(path=path, name=c['name'], mean_error=c['validation_mean_error'],
                          max_error=c['validation_max_error'], large_payload_max_error=c['large_payload_max_error'],
                          selected=c is ranked[0]) for c in ranked)
    write_csv(root/'vector_candidate_comparison.csv', table)
    return selection
