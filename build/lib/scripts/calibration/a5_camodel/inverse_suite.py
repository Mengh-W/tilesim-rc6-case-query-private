#!/usr/bin/env python3
"""Accuracy-oriented CAModel calibration with the original inverse-power model."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import resource
import shlex
import shutil
import signal
import subprocess
import time
import yaml

from finite_suite import (HERE, REPO, BASE_CONFIG, PATHS, CANN_DEFAULT, build,
                          cann_environment, digest, save_json)
from inverse_model import MODEL

SHARED = (0, 3, 4)


def make_manifest(*, architecture_clock_mhz=None):
    if architecture_clock_mhz is None:
        architecture_clock_mhz = yaml.safe_load(BASE_CONFIG.with_name('950PR_9599.yaml').read_text())['clock_freq']
    cases = []
    def add(op, n, sizes, role):
        for d in sizes:
            i = len(cases)
            cases.append(dict(id=i, kernel_name=f'bw_case_{i}', op=op, path=PATHS[op],
                              kind='aiv' if op in (3, 4) else 'aic', cores=n,
                              bytes=d, repeats=1, role=role, global_barrier=True))
    for op in SHARED:
        nmax = 32 if op == 0 else 64
        largest = 524288 if op == 0 else 245760
        intermediate = 262144 if op == 0 else 196608
        for n in (1, 4, 16, nmax):
            add(op, n, [512, 2048, 8192, 32768, 65536, 131072, largest], 'fit')
        for n in ((2, 8, 24) if op == 0 else (2, 8, 32, 48)):
            add(op, n, [4096, 16384, 65536, intermediate], 'validate')
        for n in (1, nmax):
            add(op, n, [1024, 4096, 16384, intermediate], 'validate')
    for op in (1, 2, 5):
        add(op, 1, [2048, 4096, 6144, 8192, 16384, 32768, 65536] if op == 5 else
            [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536], 'fit')
        add(op, 1, [10240, 12288, 24576, 49152] if op == 5 else
            [3072, 12288, 24576, 49152], 'validate')
        for n in (8, 32):
            add(op, n, [4096, 16384, 65536], 'local_scale')
    assert len({(c['op'], c['cores'], c['bytes']) for c in cases}) == len(cases)
    batches = []
    # Repetitions use separate profiler sessions. Shuffle payload order within
    # each session so payload and launch position are not perfectly correlated.
    for rep in range(3):
        for op in (0, 3, 4, 1, 2, 5):
            if rep == 2 and op not in SHARED:
                continue
            for n in sorted({c['cores'] for c in cases if c['op'] == op}):
                ids = [c['id'] for c in cases if c['op'] == op and c['cores'] == n]
                random.Random(9599 + 1000 * rep + 100 * op + n).shuffle(ids)
                for offset in range(0, len(ids), 6):
                    batches.append(dict(id=f'r{rep}_op{op}_n{n}_{offset//6}',
                                        op=op, cases=ids[offset:offset+6], repetition=rep))
    return dict(schema_version=2, model=MODEL, soc='Ascend950PR_9599',
                cache_enable=0, reference_clock_mhz=1800, architecture_clock_mhz=architecture_clock_mhz,
                overall_time_limit_seconds=None, overall_launch_limit=None,
                profiler_timeout_minutes=2880, shared_repetitions=3, private_repetitions=2,
                noisy_repetitions=9, seed=9599, cases=cases, batches=batches,
                metric='common window after global hardware barrier for shared paths; per-core duration for private paths',
                parameter_bounds=dict(b0=[.01, 1000000], alpha=[0, 2], d0=[.01, 100000000], beta=[.1, 4]),
                note='CANN accepts at most 2880 minutes per profiler application; no suite deadline.')


def prepare(root, reference_config=None):
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'manifest.json'
    if path.exists():
        existing = json.loads(path.read_text())
        # Clock metadata belongs to the saved run, even after the architecture
        # defaults change. Preserve it when resuming historical measurements.
        manifest = make_manifest(architecture_clock_mhz=existing['architecture_clock_mhz'])
        if existing != manifest:
            raise ValueError('manifest changed; choose a fresh output directory')
    else:
        manifest = make_manifest()
    ref = root / 'reference'
    if reference_config is not None:
        paths = yaml.safe_load(reference_config.read_text()).get('bandwidth', {}).get('paths', {})
        if not all(path in paths for path in PATHS.values()):
            raise ValueError('reference profile must contain the six archived 950PR_9599 bandwidth paths')
        snapshot = ref / BASE_CONFIG.name
        if snapshot.exists() and snapshot.read_bytes() != reference_config.read_bytes():
            raise ValueError('this run already has a different frozen bandwidth reference')
        if not snapshot.exists():
            ref.mkdir(exist_ok=True)
            shutil.copy2(reference_config, snapshot)
    if not path.exists():
        ref.mkdir(exist_ok=True)
        shutil.copy2(BASE_CONFIG.with_name('950PR_9599.yaml'), ref / '950PR_9599.yaml')
        (ref / 'tilesim_commit.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True))
        save_json(path, manifest)
    return manifest


def execute(root, cann, batch, state, manifest):
    cases = [manifest['cases'][i] for i in batch['cases']]
    kind = cases[0]['kind']
    assert all(c['kind'] == kind for c in cases)
    aid = len(state['attempts'])
    folder = root / 'raw' / f'{aid:03d}_{batch["id"]}'
    folder.mkdir(parents=True, exist_ok=False)
    tsv = folder / 'cases.tsv'
    tsv.write_text(''.join(f'{c["id"]} {c["op"]} {c["cores"]} {c["bytes"]} 1\n' for c in cases))
    save_json(folder / 'cases.json', cases)
    application = shlex.join([str(root/'build/runner'), str(root/'build'/f'{kind}.so'), str(tsv)])
    cmd = [str(cann/'tools/msopprof/bin/msopprof'), 'simulator', '--application='+application,
           '--soc-version=Ascend950PR_9599', '--launch-count='+str(len(cases)),
           '--output='+str(folder), '--timeout='+str(manifest['profiler_timeout_minutes'])]
    (folder / 'command.txt').write_text(shlex.join(cmd)+'\n')
    record = dict(id=aid, batch=batch['id'], cases=batch['cases'], directory=str(folder),
                  started_at=time.time(), status='running')
    state['attempts'].append(record)
    save_json(root/'run_state.json', state)
    print(f'START attempt={aid} {batch["id"]} kernels={len(cases)} elapsed_min={(time.time()-state["started_at"])/60:.1f}', flush=True)
    env = cann_environment(cann)
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65535, hard), hard))
    try:
        with (folder/'msprof_run.log').open('w') as log:
            proc = subprocess.Popen(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record['pid'] = proc.pid
            save_json(root/'run_state.json', state)
            while proc.poll() is None:
                for config in folder.glob('OPPROF_*/device*/tmp_dump/config/config.json'):
                    target = folder/(config.parents[3].name+'_config.json')
                    if not target.exists(): shutil.copy2(config, target)
                time.sleep(.25)
            code = proc.wait()
        record.update(exit_code=code, status='finished' if code == 0 else 'failed')
    except BaseException:
        if 'proc' in locals() and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        record['status'] = 'interrupted'
        raise
    finally:
        record['ended_at'] = time.time()
        save_json(root/'run_state.json', state)
    print(f'END attempt={aid} status={record["status"]} seconds={record["ended_at"]-record["started_at"]:.1f}', flush=True)
    return record


def run(root, cann, manifest, max_batches=0):
    from inverse_analysis import analyze, aggregate, fit_all
    build(root, cann, manifest, HERE/'inverse_src')
    state_path = root/'run_state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(started_at=time.time(), attempts=[])
    if any(a['status'] == 'running' for a in state['attempts']):
        raise RuntimeError('running attempt exists; verify its process before resuming')
    save_json(state_path, state)
    count = 0
    rows = analyze(root, manifest)
    def launch(batch):
        nonlocal count, rows
        previous = [a for a in state['attempts'] if a['batch'] == batch['id']]
        if previous:
            record = previous[-1]
        else:
            record = execute(root, cann, batch, state, manifest)
            rows = analyze(root, manifest)
            count += 1
        valid = {r['id'] for r in rows if r['attempt'] == record['id']}
        missing = [i for i in batch['cases'] if i not in valid]
        # One fresh individual retry per failed launch; failed measurements
        # never become numeric samples, and all exclusions remain in the report.
        for cid in missing:
            retry = dict(id=f'retry_{record["id"]}_{cid}', cases=[cid], op=batch['op'])
            if not any(a['batch'] == retry['id'] for a in state['attempts']):
                execute(root, cann, retry, state, manifest)
                count += 1
        if missing: rows = analyze(root, manifest)
    for batch in manifest['batches']:
        launch(batch)
        if max_batches and count >= max_batches: return
    # Precision refinement, independent of fit residuals: repeat every noisy
    # coordinate to 5 then 9 samples. Keep validation coordinates held out.
    for desired in (5, 9):
        key = f'precision_plan_{desired}'
        if key not in state:
            points = aggregate(analyze(root, manifest))
            noisy = [p for p in points if p['op'] in SHARED and p['count'] < desired and
                     p['range_us'] > max(.05*p['observed_us'], .02)]
            jobs = []
            for rep in range(desired):
                selected = [p for p in noisy if p['count'] <= rep]
                for op in SHARED:
                    ids = [p['id'] for p in selected if p['op'] == op]
                    for offset in range(0, len(ids), 6):
                        jobs.append(dict(id=f'precision{desired}_r{rep}_op{op}_{offset//6}', op=op,
                                         cases=ids[offset:offset+6]))
            state[key] = jobs
            save_json(state_path, state)
        for job in state[key]:
            launch(job)
            if max_batches and count >= max_batches: return
    state['collection_ended_at'] = time.time()
    state['collection_minutes'] = (state['collection_ended_at']-state['started_at'])/60
    save_json(state_path, state)
    if (root/'reference'/BASE_CONFIG.name).exists():
        fit_all(root, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['plan', 'build', 'run', 'analyze', 'fit', 'apply'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-config', type=Path, help='Archived 950PR_9599 performance YAML for baseline comparisons')
    parser.add_argument('--apply-target', type=Path, help='External writable copy of the archived performance YAML for apply')
    parser.add_argument('--cann', type=Path, default=Path(CANN_DEFAULT))
    parser.add_argument('--max-batches', type=int, default=0, help='Optional manual pause; 0 completes the sampling protocol')
    parser.add_argument('--select-best-vectors', action='store_true',
                        help='With apply, select saved GM/UB versions by final validation error despite quality-gate failures')
    args = parser.parse_args()
    if args.select_best_vectors and args.stage != 'apply':
        parser.error('--select-best-vectors requires apply')
    if args.stage == 'apply' and not args.apply_target:
        parser.error('apply requires --apply-target pointing to an external copy of the archived performance YAML')
    root = args.output.resolve()
    if (root/'preview.json').exists() and args.stage in ('build', 'run', 'apply'):
        raise ValueError('read-only preview snapshot; use the source run for collection and publication')
    manifest = prepare(root, args.reference_config)
    if args.stage == 'plan':
        print(json.dumps(dict(points=len(manifest['cases']), batches=len(manifest['batches']),
                              kernel_launches=sum(len(b['cases']) for b in manifest['batches']),
                              time_limit=None), indent=2))
    elif args.stage == 'build': build(root, args.cann, manifest, HERE/'inverse_src')
    elif args.stage == 'run':
        with (root/'collection.lock').open('a') as lock:
            try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: raise RuntimeError('another collector owns this output directory')
            run(root, args.cann, manifest, args.max_batches)
    else:
        from inverse_analysis import analyze, fit_all, apply_results
        if args.stage == 'analyze': analyze(root, manifest)
        elif args.stage == 'fit': fit_all(root, manifest)
        else: apply_results(root, manifest, args.apply_target, select_best_vectors=args.select_best_vectors)


if __name__ == '__main__': main()
