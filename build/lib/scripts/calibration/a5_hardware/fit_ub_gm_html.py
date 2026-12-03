#!/usr/bin/env python3
"""Fit the three UB/GM scenarios in the offline HTML independently per core count.

No rows are dropped. Select among existing TileSim curve forms using five
interleaved whole-size holdouts (selection CV, not an independent test set).
Outputs are immutable run directories; applying parameters is a separate step.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from scipy.optimize import least_squares
import scipy
import yaml

ROUTES = {
    'copy_ubuf_to_gm_align_v2_l2_bypass': 'UB->GM',
    'copy_ubuf_to_gm_align_v2': 'UB->L2',
    'copy_gm_to_ubuf_align_v2': 'L2->UB',
}
MODELS = ['quantized', 'capped', 'gated']


def predict(model, x, d):
    p = np.exp(x)
    if model == 'quantized':
        b, t = p
        return d / np.maximum(t, 128 * np.ceil(d / 128) / b)
    if model == 'capped':
        b, t, a, s, c = p
        return np.minimum(d / (t + a * (-np.expm1(-d / s)) + d / b), c)
    b, t, a, s, k, power = p
    gate = 1 / (1 + np.exp(np.clip(power * np.log(d / k), -700, 700)))
    return d / (128 * np.ceil(d / 128) / b + (t + a * (-np.expm1(-d / s))) * gate)


def fit(model, d, y):
    peak = float(np.median(y[d >= np.percentile(d, 75)]))
    floor = float(np.median(d[:8] / y[:8]))
    if model == 'quantized':
        seeds = [[peak, floor]]
        lo, hi = [1, .01], [2000, 5000]
    elif model == 'capped':
        seeds = [[peak * factor, floor / 2, floor / 2, 512, peak] for factor in [1.05, 8]]
        lo, hi = [1, .01, .001, 16, 1], [20000, 5000, 5000, 262144, 2000]
    else:
        seeds = [[peak, floor*.7, floor*.3, 512, peak*floor*factor, 4] for factor in [1, 2]]
        lo, hi = [1, .01, .001, 16, 128, .25], [2000, 5000, 5000, 262144, 1048576, 32]
    best = None
    for seed in seeds:
        seed = np.clip(seed, np.array(lo)*1.001, np.array(hi)*.999)
        r = least_squares(lambda x: np.log(predict(model, x, d) / y), np.log(seed),
                          bounds=(np.log(lo), np.log(hi)), loss='soft_l1', f_scale=.04,
                          max_nfev=2000, ftol=1e-8, xtol=1e-8, gtol=1e-8)
        if r.success and (best is None or r.cost < best.cost):
            best = r
    if best is None:
        raise RuntimeError(f'No converged fit: {model}')
    return best.x


def parameters(model, x):
    p = np.exp(x).tolist()
    if model == 'quantized':
        return dict(model='percore_latency_shared_ceiling_v1', peak_gbps_per_core=p[0],
                    latency_floor_ns=p[1], quantum_bytes=128)
    if model == 'capped':
        return dict(model='percore_latency_shared_ceiling_v1', **dict(zip(
            ['local_peak_GBs','latency_floor_ns','latency_rise_ns','latency_scale_bytes','shared_peak_GBs'], p)))
    return dict(model='percore_gated_quantized_latency_v1', quantum_bytes=128, **dict(zip(
        ['peak_gbps_per_core','t0_ns','latency_rise_ns','latency_scale_bytes','transition_bytes','transition_exponent'], p)))


def metrics(y, pred):
    e = np.abs(pred/y-1)*100
    return dict(count=len(y), MAPE_pct=float(e.mean()), median_APE_pct=float(np.median(e)),
                P95_APE_pct=float(np.percentile(e,95)), max_APE_pct=float(e.max()))


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scenario-set', choices=['store-miss-and-reuse', 'read-miss-and-reuse'],
                        default='store-miss-and-reuse')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    routes = dict(ROUTES)
    if args.scenario_set == 'read-miss-and-reuse':
        routes.pop('copy_ubuf_to_gm_align_v2_l2_bypass')
        routes['copy_gm_to_ubuf_align_v2_l2_miss'] = 'GM->UB'
    text=args.html.read_text()
    match=re.search(r'<script id="dataset" type="application/json">(.*?)</script>',text,re.S)
    if match is None:raise ValueError('HTML dataset not found')
    dataset=json.loads(match[1]); selected=[r for r in dataset['routes'] if r['id'] in routes]
    assert len(selected)==3
    (out/'input_routes.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
    source=dict(html=str(args.html.resolve()),html_sha256=hashlib.sha256(args.html.read_bytes()).hexdigest(),
                created=dataset['created'],bandwidth=dataset['bandwidth'],rep_fields=dataset['rep_fields'],
                source_exports=dataset['sources'],python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                objective='soft-L1 log residuals f_scale=.04; all points, no clipping or deletion',
                selection='five interleaved whole-size folds; choose lowest CV MAPE, prefer fewer parameters within 0.25 percentage points',
                quantum_bytes=128,quantum_note='fixed input grid resolution, not identified physical transfer quantum')
    (out/'provenance.json').write_text(json.dumps(source,ensure_ascii=False,indent=2))
    configs={};summary={};qualities=[];predictions=[];candidates=[];anomalies=[]
    for route in selected:
        path=routes[route['id']];points=[p for s in route['scenarios'] for p in s['points']]
        assert len({(p['n'],p['d']) for p in points})==len(points)
        fields=route.get('rep_fields',dataset['rep_fields'])
        for p in points:
            assert len(p['reps'])==5 and len({v[0] for v in p['reps']})==5
            whole_kernel=route.get('bandwidth_basis') in ('msprof_kernel','msprof_op_kernel')
            time_key='kernel_time_us' if whole_kernel else ('copy_window_ns' if 'copy_window_ns' in fields else 'auxiliary_copy_window_ns')
            divisor=1000 if whole_kernel else 1
            recomputed=np.median([p['d']*p['iterations']/(rep[fields.index(time_key)]*divisor) for rep in p['reps']])
            assert np.isclose(recomputed,p['y'],rtol=1e-10)
            assert p['d']>0 and p['y']>0 and np.isfinite(p['y'])
        ns=sorted({p['n'] for p in points});assert ns in ([1,*range(2,57,2)],list(range(1,57)))
        table={};route_y=[];route_pred=[];route_cv=[]
        for n in ns:
            ps=sorted([p for p in points if p['n']==n],key=lambda p:p['d'])
            d=np.array([p['d'] for p in ps],float);y=np.array([p['y'] for p in ps],float)
            assert len(d)==101
            fits=[]
            for model in MODELS:
                x=fit(model,d,y);pred=predict(model,x,d);cv=np.zeros_like(y)
                for fold in range(5):
                    test=np.arange(len(d))%5==fold
                    cx=fit(model,d[~test],y[~test]);cv[test]=predict(model,cx,d[test])
                record=dict(path=path,N=n,form=model,parameters=parameters(model,x),train=metrics(y,pred),cv=metrics(y,cv))
                candidates.append(record);fits.append((record,pred,cv))
            best=min(v[0]['cv']['MAPE_pct'] for v in fits)
            chosen=next(v for v in fits if v[0]['cv']['MAPE_pct']<=best+.25)
            record,pred,cv=chosen
            table[str(n)] = record['parameters'].copy()
            qualities.append(dict(path=path,N=n,form=record['form'],**{'train_'+k:v for k,v in record['train'].items()},**{'cv_'+k:v for k,v in record['cv'].items()}))
            route_y.extend(y);route_pred.extend(pred);route_cv.extend(cv)
            for p,a,b in zip(ps,pred,cv):
                item=dict(path=path,N=n,D_bytes=p['d'],measured_GBs=p['y'],predicted_GBs=float(a),cv_GBs=float(b),
                          error_pct=float((a/p['y']-1)*100),flags=json.dumps(p['flags']),sample_ids=json.dumps([r[1] for r in p['reps']]))
                predictions.append(item)
                if p['flags'] or abs(item['error_pct'])>20:anomalies.append(item)
            print(path,n,record['form'],'MAPE',round(record['train']['MAPE_pct'],2),'CV',round(record['cv']['MAPE_pct'],2),flush=True)
        default_model = table[str(ns[0])]['model']
        for row in table.values():
            if row['model'] == default_model:
                del row['model']
        configs[path] = {'model': default_model, 'per_core': table}
        summary[path]=dict(train=metrics(np.array(route_y),np.array(route_pred)),cv=metrics(np.array(route_y),np.array(route_cv)),
                           domain=dict(N=ns,D_min_bytes=128,D_max_bytes=212992),form_counts={m:sum(q['path']==path and q['form']==m for q in qualities) for m in MODELS})
        (out/'partial_summary.json').write_text(json.dumps(summary,indent=2))
    (out/'fitted_paths.yaml').write_text(yaml.safe_dump({'bandwidth':{'paths':configs}},sort_keys=False))
    for file,value in [('summary.json',summary),('candidates.json',candidates)]:
        (out/file).write_text(json.dumps(value,indent=2))
    write_csv(out/'per_core_quality.csv',qualities);write_csv(out/'predictions.csv',predictions)
    if anomalies:write_csv(out/'anomalies.csv',anomalies)
    shutil.copy2(__file__,out/Path(__file__).name)
    (out/'REPRODUCE.txt').write_text(f'{sys.executable} {Path(__file__).resolve()} --html {args.html.resolve()} --scenario-set {args.scenario_set} --output <new-output-directory>\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
