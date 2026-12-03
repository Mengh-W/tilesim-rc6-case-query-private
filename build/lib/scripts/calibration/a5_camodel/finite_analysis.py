"""Shared CAModel trace validation and historical finite-run analysis."""
from __future__ import annotations
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

from finite_suite import PATHS, REPO, digest, save_json
from inverse_model import MODEL, inverse_power_gbps
sys.path.insert(0, str(REPO))
from core.arch.performance.registry import PERFORMANCE_FUNCTIONS

PIPES = {0: {'MTE2'}, 1: {'MTE1'}, 2: {'MTE1'}, 3: {'MTE2'}, 4: {'MTE3'}, 5: {'FIX','FIXP','FIXPIPE'}}
SYNC_NAMES = ('FLAG', 'WAIT', 'BARRIER', 'FFTS', 'SET_INTRA', 'SET_CROSS_CORE')


def require(condition, message):
    if not condition: raise ValueError(message)


def union_length(intervals):
    total, end = 0.0, -math.inf
    for lo, hi in sorted(intervals):
        total += max(0.0, hi-max(lo,end))
        end = max(end,hi)
    return total


def operand(detail, name):
    match = re.search(rf'{name}:X\d+=(0x[0-9a-fA-F]+|\d+)',detail)
    require(match is not None, f'missing operand {name}: {detail}')
    return int(match[1],0)


def validate_operand(case, event):
    d, op = case['bytes'], case['op']
    detail = event.get('args',{}).get('detail','')
    xm = operand(detail,'XM')
    if op == 0: expected = ((d//32)<<25)|16
    elif op in (1,2): expected = ((d//512)<<40)|(1<<32)
    elif op in (3,4): expected = (d<<25)|16
    else:
        # FP32, N=16, contiguous NZ, split M across the two attached UBs.
        require('Src:L0C32' in detail and 'Dst:UB' in detail,
                'unexpected FIXPIPE source/destination or source type')
        expected = l0c_expected_xm(d)
        require(operand(detail,'XT') == ((d//64)|(1<<16)),
                'FIXPIPE stride/dual-destination mode mismatch')
    require(xm == expected, f'payload operand mismatch: XM={xm:#x}, expected={expected:#x}, D={d}')


def l0c_expected_xm(d):
    require(d>=2048 and d<=65536 and d%2048==0,'invalid FP32 split-M NZ payload')
    m=d//64
    # Actual 9599 traces: 2 KiB -> XM=0x2000200100, XT=0x10020;
    # 64 KiB -> XM=0x40004000100, XT=0x10400. M and source stride
    # occupy bits 16..31 and 32..47; N=16 occupies bits 4..15.
    return (m<<32)|(m<<16)|(16<<4)


def validate_l0c_initialization(case, events, cores):
    computation = [e for e in events if e.get('tid') in {'M', 'CUBE'}
                   and not any(w in e.get('name', '') for w in SYNC_NAMES)]
    require(len(computation) == len(cores) and {e['pid'] for e in computation} == set(cores),
            'missing or ambiguous L0C initialization computation')
    # Verified 9599 MMAD encoding: F16 -> F32, M=D/64, N=K=16,
    # initialize accumulator (bit 63). 64 KiB: XT=0x8000000010010400.
    expected = (1<<63)|(16<<24)|(16<<12)|(case['bytes']//64)
    for event in computation:
        detail = event.get('args', {}).get('detail', '')
        require(event['name'] == 'MMAD' and 'dtype:F16F32' in detail,
                'L0C initialization must produce FP32 from FP16 inputs')
        match = re.search(r'XT:(0x[0-9a-fA-F]+)', detail)
        require(match is not None and int(match[1], 16) == expected,
                'L0C initialization shape or accumulator initialization flag mismatch')
        require('XD:0x0XN:0x0XM:0x0' in detail, 'unexpected L0C initialization buffers')


def analyze_case(case, trace_path, log):
    cid, n, d, repeats, op = (case[k] for k in ('id','cores','bytes','repeats','op'))
    matches = [json.loads(m) for m in re.findall(r'CASE_JSON=(\{[^\n]+\})',log)]
    matches = [m for m in matches if m['id'] == cid]
    require(len(matches)==1, 'missing or ambiguous CASE_JSON')
    meta = matches[0]
    require(meta['soc_name']=='Ascend950PR_9599','wrong actual SoC')
    require(all(meta[k]==case[k] for k in ('op','cores','bytes','repeats')), 'host/manifest mismatch')
    require(re.search(rf'^CASE_DONE={cid}$',log,re.M), 'missing CASE_DONE')
    trace = json.loads(trace_path.read_text())
    all_events = [e for e in trace['traceEvents'] if e.get('ph')=='X' and float(e.get('dur',0))>0]
    target = [e for e in all_events if e.get('tid') in PIPES[op]
              and not any(w in e.get('name','') for w in SYNC_NAMES)]
    require(len(target)==n*repeats, f'wrong dynamic target count {len(target)} != {n*repeats}')
    cores = sorted({e['pid'] for e in target})
    require(len(cores)==n, f'wrong active core count {len(cores)} != {n}')
    suffix = 'veccore' if op in (3,4) else 'cubecore'
    require(all(suffix in core for core in cores),'wrong physical core type')
    groups = {}
    for core in cores: groups[core.split('.')[0]] = groups.get(core.split('.')[0], 0)+1
    if case.get('global_barrier') and op in (3,4):
        require(len(groups) == (n+1)//2 and sorted(groups.values()) == [1]*(n%2)+[2]*(n//2),
                'unexpected AIV placement; calibration requires the measured packed core-group topology')
    for event in target: validate_operand(case,event)
    if case.get('global_barrier'):
        if op == 5:
            validate_l0c_initialization(case, all_events, cores)
        # Hardware flag events have zero duration in real 9599 traces.
        sync_events = [e for e in trace['traceEvents'] if e.get('ph') == 'X'
                       and any(s in e.get('name','') for s in ('FFTS', 'SET_CROSS_CORE'))]
        require(len(sync_events) == n and {e['pid'] for e in sync_events} == set(cores),
                'missing cross-core hardware synchronization')
        for event in sync_events:
            if event['name'] == 'SET_CROSS_CORE':
                flag = 14 if op in (3,4) else 11
                require(operand(event['args']['detail'],'XT') == (1|(flag<<8)),
                        'incorrect all-core synchronization mode/flag')
        if op in (1,2,4,5):
            init_pipes = {'MTE2'} if op in (1,2,4) else {'MTE2','MTE1','CUBE','M'}
            initialization = [e for e in all_events if e.get('tid') in init_pipes
                              and not any(w in e.get('name','') for w in SYNC_NAMES)]
            require(initialization, 'missing global initialization')
            require(max(e['ts']+e['dur'] for e in initialization) <= min(e['ts'] for e in target)+1e-5,
                    'cross-core initialization overlaps target window')
    names = {e['name'] for e in target}
    per_core, addresses = [], []
    calls, cycles, csv_us, csv_rows, csv_expected_us = 0, 0, 0.0, 0, 0.0
    for core in cores:
        events = sorted((e for e in target if e['pid']==core),key=lambda e:e['ts'])
        require(len(events)==repeats, 'unequal target count per core')
        if op in (0,3,4):
            regs = [operand(e['args']['detail'],'XD' if op==4 else 'XN') for e in events]
            require(all(b-a==d for a,b in zip(regs,regs[1:])), 'unexpected repeated GM offsets')
            addresses.extend(regs)
        if op in (1,2,4,5):
            pre_pipes = {'MTE2'} if op in (1,2,4) else {'MTE2','MTE1','CUBE','M'}
            preload = [e for e in all_events if e['pid']==core and e.get('tid') in pre_pipes
                       and not any(w in e.get('name','') for w in SYNC_NAMES)]
            require(preload, 'missing initialization instructions')
            require(max(e['ts']+e['dur'] for e in preload) <= events[0]['ts'] + 1e-5,
                    'initialization overlaps target transfer')
        intervals = [(e['ts'],e['ts']+e['dur']) for e in events]
        span = max(hi for _,hi in intervals)-min(lo for lo,_ in intervals)
        per_core.append(dict(core=core,start_us=intervals[0][0],span_us=span,
                             union_us=union_length(intervals),duration_sum_us=sum(e['dur'] for e in events)))
        files = list((trace_path.parent/core).glob('*_instr_exe*.csv'))
        require(len(files)==1, 'missing or ambiguous instruction CSV')
        # CSV running_time is a union per *static instruction address*. A
        # compiler-unrolled stream has several addresses whose intervals may
        # overlap; summing its CSV rows is not the whole-pipeline union.
        by_pc={}
        for event in events:
            pc=int(event['args']['pc_addr'],0)
            by_pc.setdefault(pc,[]).append(event)
        seen=set()
        with files[0].open() as f:
            for row in csv.DictReader(f):
                if row['pipe'] in PIPES[op] and row['instr'] in names:
                    pc=int(row['addr'],0)
                    require(pc in by_pc and pc not in seen,'CSV static instruction address mismatch')
                    seen.add(pc)
                    expected_time=union_length([(e['ts'],e['ts']+e['dur']) for e in by_pc[pc]])
                    require(int(row['call_count'])==len(by_pc[pc]),'CSV per-address call count mismatch')
                    require(abs(float(row['running_time(us)'])-expected_time)<=.011,'CSV per-address time mismatch')
                    csv_expected_us+=expected_time
                    calls += int(row['call_count']); cycles += int(row['cycles'])
                    csv_us += float(row['running_time(us)']); csv_rows += 1
        require(seen==set(by_pc),'target instruction addresses missing from CSV')
    if addresses:
        ordered = sorted(addresses)
        require(all(b-a>=d for a,b in zip(ordered,ordered[1:])), 'GM regions overlap')
    require(calls==n*repeats, 'CSV/trace target count mismatch')
    duration_sum = sum(e['dur'] for e in target)
    frequency = cycles/duration_sum
    require(abs(frequency-1800)<1, f'trace time unit/frequency mismatch: {frequency}')
    require(abs(csv_us-csv_expected_us) <= .011*csv_rows,'CSV time/per-address trace union mismatch')
    span = max(e['ts']+e['dur'] for e in target)-min(e['ts'] for e in target)
    require(span>0 and math.isfinite(span),'invalid time window')
    if repeats==1:
        require(case['role']!='stream_diagnostic','single target mislabeled streaming')
    else: require(case['role']=='stream_diagnostic','streaming sample in completion dataset')
    row = dict(case)
    row.update(status='valid',total_bytes=n*d*repeats,common_span_us=span,
               median_core_us=statistics.median(c['span_us'] for c in per_core),
               min_core_us=min(c['span_us'] for c in per_core),max_core_us=max(c['span_us'] for c in per_core),
               start_skew_us=max(c['start_us'] for c in per_core)-min(c['start_us'] for c in per_core),
               summed_instruction_us=duration_sum,aggregate_gbps=n*d*repeats/(span*1000),
               active_cores=len(cores),target_instructions=len(target),cycles_per_us=frequency,
               participating_aic_groups=len(groups),aiv_group_occupancy=';'.join(map(str,sorted(groups.values()))) if op in (3,4) else '',
               instruction_names=';'.join(sorted(names)),trace_path=str(trace_path),
               trace_sha256=digest(trace_path))
    return row, per_core


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def analyze_all(root, manifest):
    state_path = root/'run_state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'attempts':[]}
    valid, excluded, rechecks = {}, [], []
    for attempt in state['attempts']:
        folder = Path(attempt['directory'])
        if attempt['status']=='running': continue
        log = (folder/'msprof_run.log').read_text(errors='replace') if (folder/'msprof_run.log').exists() else ''
        configs = list(folder.glob('OPPROF_*_config.json'))
        for cid in attempt['cases']:
            case = manifest['cases'][cid]
            try:
                require(attempt.get('exit_code')==0 and attempt['status']=='finished','profiler execution failed or timed out')
                require(all(x in log for x in ('BATCH_DONE','Profiling running finished. All task success.',
                                               'Op profiling finish. Welcome to next use.')), 'missing profiler completion markers')
                require(configs, 'actual simulator configuration not captured')
                require(all(json.loads(p.read_text()).get('L2CACHE',{}).get('cache_enable')==0 for p in configs),
                        'actual L2 cache is not disabled')
                paths = list(folder.glob(f'OPPROF_*/{case["kernel_name"]}/*/simulator/trace.json'))
                # Single-kernel profiler versions may omit the kernel directory.
                if not paths and len(attempt['cases'])==1: paths=list(folder.glob('OPPROF_*/simulator/trace.json'))
                require(len(paths)==1, 'missing or ambiguous per-kernel trace')
                row, cores = analyze_case(case, paths[0], log)
                row['attempt']=attempt['id']
                if cid in valid:
                    rechecks.append({**row,'original_attempt':valid[cid]['attempt']})
                valid.setdefault(cid,row)
                save_json(root/'derived'/f'{cid:03d}_attempt_{attempt["id"]}.json',{'summary':row,'per_core':cores})
            except (ValueError,KeyError,TypeError,FileNotFoundError,json.JSONDecodeError) as error:
                excluded.append(dict(id=cid,attempt=attempt['id'],reason=str(error)))
    rows = sorted(valid.values(),key=lambda r:r['id'])
    save_json(root/'measurements.json',rows)
    save_json(root/'excluded.json',excluded)
    save_json(root/'recheck_measurements.json',rechecks)
    write_csv(root/'measurements.csv',rows)
    coverage = []
    attempted = {cid for a in state['attempts'] for cid in a['cases']}
    for case in manifest['cases']:
        coverage.append({**case,'status':'valid' if case['id'] in valid else ('invalid' if case['id'] in attempted else 'not_run')})
    save_json(root/'coverage.json',coverage)
    print(f'ANALYZE valid={len(rows)} excluded_attempt_samples={len(excluded)} base_missing={sum(c["status"]!="valid" and c["role"]!="supplement" for c in coverage)}',flush=True)
    return rows



def configured_gbps(params, request):
    if params['model'] == MODEL:
        cores = max(float(request['core_count']), 1.0)
        data_size = max(float(request['burst']) * float(request['burst_len']), 1.0)
        if cores == 1 and 'single_core' in params:
            params = params['single_core']
        return inverse_power_gbps(data_size, cores, float(params['b0_gbps_per_core']), float(params['core_alpha']),
                                  float(params.get('d0_bytes', 0.0)), float(params.get('data_beta', 1.0)))
    return PERFORMANCE_FUNCTIONS.evaluate(params['model'],request,params)
