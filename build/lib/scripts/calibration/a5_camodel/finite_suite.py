#!/usr/bin/env python3
"""Historical bounded 9599 CAModel collection; fitting uses inverse_suite. See FINITE_README.md."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE_CONFIG = REPO / 'core/config/arc_config/950PR_9599/performance_950PR_9599.yaml'
PATHS = {0: 'GM->L1', 1: 'L1->L0A', 2: 'L1->L0B', 3: 'GM->UB', 4: 'UB->GM', 5: 'L0C->UB'}
CANN_DEFAULT = '/home/zsh/Ascend/cann-9.1.0'


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_manifest():
    cases, batches, supplements = [], [], []
    def batch(op, n, specs, extra=False):
        batch_id = f'{"extra" if extra else "base"}_{len(supplements) if extra else len(batches):02d}'
        members = []
        for d, role, repeats in specs:
            i = len(cases)
            cases.append(dict(id=i, kernel_name=f'bw_case_{i}', op=op, path=PATHS[op],
                              kind='aiv' if op in (3, 4) else 'aic', cores=n, bytes=d,
                              repeats=repeats, role=role, batch=batch_id))
            members.append(i)
        (supplements if extra else batches).append(dict(id=batch_id, cases=members, op=op))
    sizes = [512, 4096, 16384, 65536]
    for op in (0, 3, 4):
        nmax = 32 if op == 0 else 64
        if op == 0:
            batch(op, 1, [(d, 'fit', 1) for d in sizes[:2]])
            batch(op, 1, [(d, 'fit', 1) for d in sizes[2:]])
        else:
            batch(op, 1, [(d, 'fit', 1) for d in sizes])
        batch(op, nmax, [(d, 'fit', 1) for d in sizes] + [(8192, 'validate', 1), (65536, 'repeat', 1)])
        batch(op, nmax // 2, [(d, 'validate', 1) for d in (4096, 65536)])
    for op in (1, 2, 5):
        ds = [2048, 4096, 16384, 65536] if op == 5 else sizes
        vs = [8192, 32768] if op == 5 else [2048, 32768]
        specs = [(d, 'fit', 1) for d in ds] + [(d, 'validate', 1) for d in vs] + [(65536, 'repeat', 1)]
        if op == 5:
            specs.append((65536, 'stream_diagnostic', 4))
        batch(op, 1, specs)
        batch(op, 32, [(65536, 'local_scale', 1)])
    for op in (0, 3, 4, 1, 2, 5):
        n = (8 if op == 0 else 16) if op in (0, 3, 4) else 1
        # FP32 dual-destination NZ requires M/2 to be a multiple of 16.
        ds = [4096, 16384, 65536] if op in (0, 3, 4) else ([6144, 12288, 49152] if op == 5 else [1024, 8192, 49152])
        batch(op, n, [(d, 'supplement', 1) for d in ds], True)
    assert len(batches) == 16 and sum(len(b['cases']) for b in batches) == 61
    return dict(schema_version=1, soc='Ascend950PR_9599', budget_minutes=120,
                reserve_minutes=5, batch_timeout_seconds=360, max_attempts=20,
                cache_enable=0, reference_clock_mhz=1800, cases=cases,
                batches=batches, supplements=supplements)


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = make_manifest()
    target = root / 'manifest.json'
    if target.exists():
        if json.loads(target.read_text()) != manifest:
            raise ValueError('existing manifest differs; use a fresh output directory')
        return manifest
    save_json(target, manifest)
    ref = root / 'reference'
    ref.mkdir(exist_ok=True)
    shutil.copy2(BASE_CONFIG, ref / BASE_CONFIG.name)
    shutil.copy2(BASE_CONFIG.parent / '950PR_9599.yaml', ref / '950PR_9599.yaml')
    (ref / 'tilesim_commit.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True))
    return manifest


def cann_environment(cann):
    env = os.environ.copy()
    for key in ('LD_LIBRARY_PATH','PYTHONPATH','CMAKE_PREFIX_PATH'):
        env.setdefault(key, '')
    # CANN's official environment setup is shell code; capture it without
    # printing environment variables or rewriting installation files.
    command = 'source "$1/set_env.sh" >/dev/null; env -0'
    data = subprocess.check_output(['bash','-c',command,'finite-bandwidth',str(cann)],env=env,timeout=15)
    return dict(item.split('=',1) for item in data.decode().split('\0') if '=' in item)


def build(root, cann, manifest, source_dir=None):
    out = root / 'build'
    out.mkdir(exist_ok=True)
    source_dir = Path(source_dir) if source_dir else HERE / 'finite_src'
    sources = [source_dir / name if (source_dir / name).exists() else HERE / 'finite_src' / name
               for name in ('aic.cpp', 'aiv.cpp', 'runner.cpp')]
    fingerprint = {str(p.relative_to(HERE)): digest(p) for p in sources}
    fingerprint['manifest'] = digest(root / 'manifest.json')
    fingerprint['cann'] = str(cann.resolve())
    stamp = out / 'build_stamp.json'
    if stamp.exists() and json.loads(stamp.read_text()) == fingerprint:
        if (all((out / p).exists() for p in ('aic.so','aiv.so','runner')) and
                all((root/'reference'/p).exists() for p in ('profiler_version.txt', 'Ascend950PR_9599.ini'))):
            return
    if (root/'run_state.json').exists():
        previous=json.loads((root/'run_state.json').read_text())
        if previous['attempts']:
            raise RuntimeError('kernel inputs changed after collection started; use a fresh run directory')
    env = cann_environment(cann)
    compiler = cann / 'tools/bisheng_compiler/bin/bisheng'
    for kind in ('aic','aiv'):
        include = '\n'.join(f'BW_CASE({c["id"]}, {c["op"]}, {c["bytes"]}, {c["repeats"]})' for c in manifest['cases'] if c['kind'] == kind) + '\n'
        (out / f'{kind}_cases.inc').write_text(include)
        cmd = [str(compiler),'-fPIC','-shared','-xcce',f'--cce-aicore-arch=dav-c310-{"cube" if kind == "aic" else "vec"}',
               '-O2','-g','-std=c++17','-I'+str(cann/'aarch64-linux/asc/include'),
               '-I'+str(cann/'aarch64-linux/asc'),'-I'+str(out),str(sources[0 if kind == 'aic' else 1]),'-o',str(out/f'{kind}.so')]
        with (out / f'{kind}.build.log').open('w') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    cmd = ['g++',str(sources[2]),'-O2','-std=c++17',
           '-I'+str(cann/'aarch64-linux/include'),'-L'+str(cann/'aarch64-linux/lib64'),
           '-L'+str(cann/'aarch64-linux/devlib'),'-lascendcl','-ldl','-o',str(out/'runner')]
    with (out/'runner.build.log').open('w') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    ref = root / 'reference'
    for p in sources:
        shutil.copy2(p, ref / p.name)
    save_json(ref/'binary_sha256.json', {p.name:digest(p) for p in [out/'runner',out/'aic.so',out/'aiv.so']})
    for name, cmd in [('compiler_version',[str(compiler),'--version']),('profiler_version',[str(cann/'tools/msopprof/bin/msopprof'),'--version'])]:
        (ref/f'{name}.txt').write_text(subprocess.check_output(cmd,env=env,text=True,stderr=subprocess.STDOUT,timeout=15))
    platform = cann/'aarch64-linux/data/platform_config/Ascend950PR_9599.ini'
    if platform.exists(): shutil.copy2(platform, ref/platform.name)
    save_json(stamp, fingerprint)


def execute_batch(root, cann, manifest, batch, state, deadline):
    if len(state['attempts']) >= manifest['max_attempts'] or time.time() >= deadline:
        return None
    cases = [manifest['cases'][i] for i in batch['cases']]
    kind = cases[0]['kind']
    assert all(c['kind'] == kind for c in cases)
    aid = len(state['attempts'])
    folder = root/'raw'/f'{aid:02d}_{batch["id"]}'
    folder.mkdir(parents=True, exist_ok=False)
    tsv = folder/'cases.tsv'
    tsv.write_text(''.join(f'{c["id"]} {c["op"]} {c["cores"]} {c["bytes"]} {c["repeats"]}\n' for c in cases))
    save_json(folder/'cases.json',cases)
    application = shlex.join([str(root/'build/runner'),str(root/'build'/f'{kind}.so'),str(tsv)])
    cmd = [str(cann/'tools/msopprof/bin/msopprof'),'simulator','--application='+application,
           '--soc-version=Ascend950PR_9599','--launch-count='+str(len(cases)),
           '--output='+str(folder),'--timeout=5']
    (folder/'command.txt').write_text(shlex.join(cmd)+'\n')
    record = dict(id=aid,batch=batch['id'],cases=batch['cases'],directory=str(folder),started_at=time.time(),status='running')
    state['attempts'].append(record)
    save_json(root/'run_state.json',state)
    print(f'START {aid+1}/20 {batch["id"]} kernels={len(cases)} remaining_min={(deadline-time.time())/60:.1f}',flush=True)
    env = cann_environment(cann)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE,(min(65535,hard),hard))
    limit = min(manifest['batch_timeout_seconds'], max(0,deadline-time.time()))
    try:
        with (folder/'msprof_run.log').open('w') as log:
            proc = subprocess.Popen(cmd,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record['pid'] = proc.pid
            save_json(root/'run_state.json',state)
            timed_out = False
            while proc.poll() is None:
                for config in folder.glob('OPPROF_*/device*/tmp_dump/config/config.json'):
                    target = folder/(config.parents[3].name+'_config.json')
                    if not target.exists(): shutil.copy2(config,target)
                if time.time()-record['started_at'] >= max(0,limit-10):
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGTERM)
                    try: proc.wait(timeout=8)
                    except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL)
                    break
                time.sleep(0.25)
            code = proc.wait(timeout=2)
        record.update(exit_code=code,status='timeout' if timed_out else ('finished' if code == 0 else 'failed'))
    except BaseException:
        if 'proc' in locals() and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
        record['status']='interrupted'
        raise
    finally:
        record['ended_at']=time.time()
        save_json(root/'run_state.json',state)
    print(f'END {batch["id"]} {record["status"]} elapsed_s={record["ended_at"]-record["started_at"]:.1f}',flush=True)
    return record


def run(root, cann, manifest, budget, max_batches):
    from finite_analysis import analyze_all
    build(root,cann,manifest)
    state_path = root/'run_state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(started_at=time.time(),budget_seconds=budget*60,attempts=[])
    if any(r['status'] == 'running' for r in state['attempts']):
        raise RuntimeError('unfinished attempt in ledger; verify and terminate its process before resuming')
    deadline = state['started_at'] + state['budget_seconds'] - manifest['reserve_minutes']*60
    save_json(state_path,state)
    count = 0
    valid = {r['id'] for r in analyze_all(root,manifest)}
    fallback = state.get('single_kernel_fallback',False)
    for batch in manifest['batches']:
        if any(r['batch'] == batch['id'] for r in state['attempts']): continue
        pending = [cid for cid in batch['cases'] if cid not in valid]
        jobs = [dict(id=f'single_{cid}',op=batch['op'],cases=[cid]) for cid in pending] if fallback else [batch]
        for job in jobs:
            if not job['cases']: continue
            record = execute_batch(root,cann,manifest,job,state,deadline)
            if record is None: break
            count += 1
            valid = {r['id'] for r in analyze_all(root,manifest)}
            if batch['id']=='base_00' and record.get('exit_code')==0 and not set(job['cases']) <= valid:
                errors=json.loads((root/'excluded.json').read_text())
                if any(e['attempt']==record['id'] and 'per-kernel trace' in e['reason'] for e in errors):
                    fallback=True
                    state['single_kernel_fallback']=True
                    save_json(state_path,state)
            if max_batches and count >= max_batches: return
    # At most four extra attempts, including retries. Do not reinterpret an
    # elapsed deadline as authorization for another round on resume.
    extra_used = sum(a['batch'].startswith(('retry_','extra_','repeatcheck_')) for a in state['attempts'])
    failed = [b for b in manifest['batches'] if not set(b['cases']) <= valid]
    for batch in failed:
        if extra_used >= 4: break
        retry_id='retry_'+batch['id']
        if any(a['batch']==retry_id for a in state['attempts']): continue
        pending=[cid for cid in batch['cases'] if cid not in valid]
        job=dict(id=retry_id,op=batch['op'],cases=pending)
        record=execute_batch(root,cann,manifest,job,state,deadline)
        if record is None: break
        extra_used += 1; count += 1
        valid={r['id'] for r in analyze_all(root,manifest)}
        if max_batches and count >= max_batches: return
    state['collection_ended_at']=time.time()
    state['collection_stop_reason']=('deadline' if time.time()>=deadline else
                                     'attempt_limit' if len(state['attempts'])>=manifest['max_attempts'] else
                                     'planned_sampling_complete')
    save_json(state_path,state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['plan','build','run','analyze'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cann',type=Path,default=Path(CANN_DEFAULT))
    parser.add_argument('--budget-minutes',type=float,default=120)
    parser.add_argument('--max-batches',type=int,default=0,help='Pause after this many new batches; elapsed budget is not reset on resume')
    args = parser.parse_args()
    root = args.output.resolve()
    if args.budget_minutes <= 5 or args.budget_minutes > 120:
        parser.error('budget must be more than 5 and at most 120 minutes')
    manifest = prepare(root)
    if args.stage == 'plan':
        print(json.dumps(dict(base_batches=len(manifest['batches']),base_kernels=61,base_single_copy_points=54,max_attempts=20,budget_minutes=args.budget_minutes),indent=2))
    elif args.stage == 'build': build(root,args.cann,manifest)
    elif args.stage == 'run': run(root,args.cann,manifest,args.budget_minutes,args.max_batches)
    else:
        from finite_analysis import analyze_all
        analyze_all(root,manifest)

if __name__ == '__main__': main()
