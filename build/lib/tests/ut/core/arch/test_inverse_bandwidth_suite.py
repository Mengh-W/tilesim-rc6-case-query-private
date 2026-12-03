"""Original model semantics, identifiable fitting, and repeated-sample isolation."""
from pathlib import Path
import csv
import json
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'scripts/calibration/a5_camodel'))
from inverse_suite import make_manifest, MODEL
from inverse_analysis import aggregate, fit_parameters, predicted_us, separability, core_power_law, vector_domain_diagnostics
from finite_analysis import configured_gbps, validate_operand
from finite_suite import PATHS


def test_sampling_covers_asymptote_and_keeps_all_holdout_repetitions_separate():
    m=make_manifest()
    assert m['overall_time_limit_seconds'] is None
    assert m['overall_launch_limit'] is None
    assert len(m['cases'])==205
    assert sum(len(b['cases']) for b in m['batches'])==562
    keys=[(c['op'],c['cores'],c['bytes']) for c in m['cases']]
    assert len(set(keys))==len(keys)
    for case in m['cases']:
        count=sum(case['id'] in b['cases'] for b in m['batches'])
        assert count==(3 if case['op'] in (0,3,4) else 2)
    assert max(c['bytes'] for c in m['cases'] if c['op']==0)==524288
    assert max(c['bytes'] for c in m['cases'] if c['op']==3)==245760


def test_collection_uses_current_topology_and_fit_reuses_external_reference(tmp_path, monkeypatch):
    import yaml
    import inverse_suite as suite
    from inverse_analysis import fit_all
    config_dir=tmp_path/'config'
    config_dir.mkdir()
    arch = config_dir/'950PR_9599.yaml'
    arch.write_text('clock_freq: 1800\n')
    reference = config_dir/'performance_950PR_9599.yaml'
    reference.write_text('cube: {}\n')
    monkeypatch.setattr(suite, 'BASE_CONFIG', reference)
    output = tmp_path/'run'
    with pytest.raises(ValueError, match='six archived'):
        suite.prepare(output, reference)
    assert not (output/'manifest.json').exists()
    manifest = suite.prepare(output)
    assert manifest['architecture_clock_mhz'] == 1800
    with pytest.raises(ValueError, match='--reference-config'):
        fit_all(output, manifest)
    assert not (output/'measurements.json').exists()
    reference.write_text(yaml.safe_dump({'bandwidth': {'paths': dict.fromkeys(PATHS.values(), {'model': MODEL})}}))
    assert suite.prepare(output, reference) == manifest
    assert (output/'reference'/reference.name).read_bytes() == reference.read_bytes()
    reference.write_text(reference.read_text()+'# different input\n')
    with pytest.raises(ValueError, match='different frozen bandwidth reference'):
        suite.prepare(output, reference)
    reference.unlink()
    arch.unlink()
    assert suite.prepare(output) == manifest


def test_old_formula_b0_is_single_core_asymptote_and_returns_aggregate():
    params=dict(model=MODEL,b0_gbps_per_core=50.,core_alpha=.25,d0_bytes=4096.,data_beta=1.)
    bw=configured_gbps(params,dict(burst=2,burst_len=2048,core_count=32))
    assert bw==pytest.approx(50*32**.75/2)
    assert bw/32==pytest.approx(50/(32**.25*2))
    assert configured_gbps(params,dict(burst=1,burst_len=10**20,core_count=1))==pytest.approx(50.)
    assert configured_gbps(
        dict(params,core_alpha=1.,d0_bytes=0.),
        dict(burst=1,burst_len=4096,core_count=32),
    )==pytest.approx(50.)


def test_single_core_parameters_switch_only_at_one_core_and_preserve_aggregate_units():
    params=dict(model=MODEL,b0_gbps_per_core=25.,core_alpha=0.,d0_bytes=4096.,data_beta=1.,
                single_core=dict(b0_gbps_per_core=50.,core_alpha=0.,d0_bytes=4096.,data_beta=1.))
    original=json.dumps(params,sort_keys=True)
    for n in (1,2,64):
        assert predicted_us(params, dict(op=3, bytes=4096, cores=n))==pytest.approx(.16384 if n==1 else .32768)
    assert json.dumps(params,sort_keys=True)==original


def test_candidate_ranking_compares_full_validation_scope_with_domain_dispatch():
    from inverse_selection import rank_candidates
    multi=dict(model=MODEL,b0_gbps_per_core=25.,core_alpha=0.,d0_bytes=6250.,data_beta=1.)
    domain=dict(multi,single_core=dict(b0_gbps_per_core=50.,core_alpha=0.,d0_bytes=12500.,data_beta=1.))
    points=[dict(op=3,cores=n,bytes=d,repeats=1,role='validate',
                 observed_us=.25+d/(50000 if n==1 else 25000))
            for n in (1,2,64) for d in (4096,65536)]
    ranked=rank_candidates(points,[dict(name='global',parameters=multi),dict(name='domains',parameters=domain)])
    assert ranked[0]['name']=='domains'
    assert ranked[0]['validation_max_error']<1e-12
    assert ranked[1]['validation_mean_error']>.1


def synthetic(shared):
    params=dict(model=MODEL,b0_gbps_per_core=60. if shared else 460.8,
                core_alpha=.12 if shared else 0.,d0_bytes=12000.,data_beta=1.1)
    points=[]
    for n in ((1,4,16,64) if shared else (1,)):
        for d in (512,2048,8192,32768,65536,245760):
            p=dict(op=3 if shared else 1,cores=n,bytes=d,role='fit',repeats=1)
            points.append(dict(p,observed_us=predicted_us(params,p)))
    return params,points


@pytest.mark.parametrize('shared',[True,False])
def test_identifiable_original_parameters_recovered_and_holdouts_rejected(shared):
    true,points=synthetic(shared)
    fitted=fit_parameters(points,shared)
    for key in true:
        if key!='model': assert fitted[key]==pytest.approx(true[key],rel=1e-5,abs=1e-7)
    points[0]['role']='validate'
    with pytest.raises(ValueError,match='only single-copy training'): fit_parameters(points,shared)


def test_repeated_observations_use_common_window_and_do_not_hide_range():
    base=dict(id=0,op=3,path='GM->UB',cores=64,bytes=65536,repeats=1,role='fit',
              median_core_us=1.,min_core_us=.8,max_core_us=1.2,start_skew_us=.3)
    points=aggregate([dict(base,common_span_us=t) for t in (2.,2.1,8.)])
    assert points[0]['observed_us']==2.1
    assert points[0]['range_us']==6.
    assert points[0]['count']==3
    assert predicted_us(dict(b0_gbps_per_core=460.8,core_alpha=0,d0_bytes=7424,data_beta=1),
                        dict(op=1,cores=32,bytes=65536))==pytest.approx(.1583333333333)
    with pytest.raises(ValueError,match='streaming/unknown role'):
        aggregate([dict(base,common_span_us=1.,role='stream_diagnostic',repeats=4)])
    with pytest.raises(ValueError,match='coordinate/role changed'):
        aggregate([dict(base,common_span_us=1.),dict(base,common_span_us=1.,role='validate')])


def test_separability_detects_structural_error_without_fitting():
    _,points=synthetic(True)
    assert separability(points)['minimum_symmetric_relative_error']<1e-12
    points[-1]['observed_us']*=4
    diagnostic=separability(points)
    assert diagnostic['minimum_symmetric_relative_error']>0.3


def test_private_core_extrema_each_use_their_own_observed_denominator(monkeypatch):
    import inverse_analysis as analysis
    monkeypatch.setattr(analysis,'predicted_us',lambda *a:.122)
    point=dict(min_core_us=.1,max_core_us=.13)
    assert analysis.per_core_extrema_error(point,{})==pytest.approx(.22)
    assert analysis.per_core_extrema_error(point,{},normalized=False)==pytest.approx(.22)


def test_l0c_requires_actual_fp32_initialization_of_the_full_payload():
    from finite_analysis import validate_l0c_initialization
    case=dict(bytes=65536)
    cores=['core0.cubecore0','core1.cubecore0']
    detail='dtype:F16F32XD:0x0XN:0x0XM:0x0XT:0x8000000010010400id:106'
    events=[dict(name='MMAD',tid='CUBE',pid=core,args={'detail':detail}) for core in cores]
    validate_l0c_initialization(case,events,cores)
    with pytest.raises(ValueError,match='missing or ambiguous'):
        validate_l0c_initialization(case,events[:1],cores)
    for invalid in [detail.replace('8000000010010400','0000000010010400'),
                    detail.replace('8000000010010400','8000000010010020'),
                    detail.replace('F16F32','F16F16')]:
        events[0]['args']['detail']=invalid
        with pytest.raises(ValueError,match='initialization'):
            validate_l0c_initialization(case,events,cores)


def test_core_count_power_law_detects_pair_sharing_that_cannot_be_fitted_away():
    _,points=synthetic(True)
    assert core_power_law(points)['minimum_symmetric_relative_error']<1e-12
    points=[dict(role='fit',cores=n,bytes=65536,observed_us=1. if n==1 else 2.) for n in (1,2,64)]
    diagnostic=core_power_law(points)
    assert diagnostic['minimum_symmetric_relative_error']==pytest.approx(.281040389,rel=1e-6)


def test_domain_diagnostic_uses_original_formula_and_keeps_validation_independent():
    points=[]
    for role,ns,ds in [('fit',(1,4,16,64),(512,2048,8192,32768,65536,245760)),
                       ('validate',(1,2,8),(4096,16384))]:
        for n in ns:
            for d in ds:
                points.append(dict(id=len(points),op=3,cores=n,bytes=d,repeats=1,role=role,
                                   observed_us=.3+d/(54000 if n==1 else 27000)))
    diagnostic=vector_domain_diagnostics(points)
    for domain,peak in [('single_aiv',54),('multiple_aiv',27)]:
        item=diagnostic[domain]
        assert item['parameters']['model']==MODEL
        assert item['parameters']['b0_gbps_per_core']==pytest.approx(peak,rel=1e-5)
        assert item['parameters']['core_alpha']==pytest.approx(0,abs=1e-6)
        assert item['validation_max_error']<1e-6
        assert set(item['training_ids']).isdisjoint(item['validation_ids'])


@pytest.mark.parametrize('op,d',[(0,524288),(3,131072),(3,245760),(4,245760)])
def test_large_physical_operands_and_truncated_ub_length_rejection(op,d):
    xm=(((d//32) if op==0 else d)<<25)|16
    validate_operand(dict(op=op,bytes=d),dict(args={'detail':f'XM:X1={xm}'}))
    with pytest.raises(ValueError,match='payload operand mismatch'):
        validate_operand(dict(op=op,bytes=d),dict(args={'detail':'XM:X1=16'}))


def test_global_barrier_rejects_preload_on_another_core_even_if_local_dependencies_pass(tmp_path):
    from finite_analysis import analyze_case
    case=dict(id=0,op=4,cores=2,bytes=4096,repeats=1,role='fit')
    events=[]
    for i in range(2):
        core=f'core0.veccore{i}'
        folder=tmp_path/core; folder.mkdir()
        events += [dict(ph='X',pid=core,tid='MTE2',name='PRELOAD',ts=2*i,dur=.5),
                   dict(ph='X',pid=core,tid='MTE3',name='FFTS_CROSS_CORE_SYNC',ts=2*i+.5,dur=.01),
                   dict(ph='X',pid=core,tid='MTE3',name='MOV_SRC_TO_DST_ALIGNv2',ts=2*i+1,dur=.5,
                        args={'pc_addr':'0x100','detail':f'XD:X0={i*65536}, XM:X1={(4096<<25)|16}'})]
        with (folder/'test_instr_exe.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['instr','addr','pipe','call_count','cycles','running_time(us)'])
            w.writeheader(); w.writerow(dict(instr='MOV_SRC_TO_DST_ALIGNv2',addr='256',pipe='MTE3',call_count=1,cycles=900,**{'running_time(us)':.5}))
    trace=tmp_path/'trace.json'; trace.write_text(json.dumps(dict(traceEvents=events)))
    log='CASE_JSON='+json.dumps(dict(case,soc_name='Ascend950PR_9599'))+'\nCASE_DONE=0\n'
    assert analyze_case(case,trace,log)[0]['common_span_us']==2.5
    with pytest.raises(ValueError,match='cross-core initialization overlaps'):
        analyze_case(dict(case,global_barrier=True),trace,log)
    for e in events:
        if e['name']=='MOV_SRC_TO_DST_ALIGNv2': e['ts']=3
    trace.write_text(json.dumps(dict(traceEvents=events)))
    assert analyze_case(dict(case,global_barrier=True),trace,log)[0]['common_span_us']==.5
    # Real dav_3510 traces encode hardware barrier events with zero duration.
    for e in events:
        if e['name']=='FFTS_CROSS_CORE_SYNC':
            e.update(name='SET_CROSS_CORE',dur=0,args={'detail':'XT:X0=3585'})
    trace.write_text(json.dumps(dict(traceEvents=events)))
    row,_=analyze_case(dict(case,global_barrier=True),trace,log)
    assert row['participating_aic_groups']==1
    events[1]['args']['detail']='XT:X0=2817'  # AIC flag on an AIV is invalid.
    trace.write_text(json.dumps(dict(traceEvents=events)))
    with pytest.raises(ValueError,match='synchronization mode/flag'):
        analyze_case(dict(case,global_barrier=True),trace,log)


def test_resume_retries_missing_kernels_once_and_preserves_good_observations(tmp_path,monkeypatch):
    import inverse_suite as suite
    import inverse_analysis as analysis
    state=dict(started_at=0,attempts=[dict(id=0,batch='original',cases=[0,1],status='finished')])
    (tmp_path/'run_state.json').write_text(json.dumps(state))
    manifest=dict(batches=[dict(id='original',op=0,cases=[0,1])])
    rows=[dict(id=0,attempt=0)]  # Second kernel's artifact was invalid.
    launches=[]
    monkeypatch.setattr(suite,'build',lambda *a:None)
    monkeypatch.setattr(analysis,'analyze',lambda *a:list(rows))
    monkeypatch.setattr(analysis,'aggregate',lambda *a:[])
    fitted = []
    monkeypatch.setattr(analysis,'fit_all',lambda *a:fitted.append(a))
    def execute(root,cann,batch,state,manifest):
        launches.append(batch)
        record=dict(id=len(state['attempts']),batch=batch['id'],cases=batch['cases'],status='finished')
        state['attempts'].append(record)
        rows.extend(dict(id=cid,attempt=record['id']) for cid in batch['cases'])
        return record
    monkeypatch.setattr(suite,'execute',execute)
    suite.run(tmp_path,None,manifest)
    assert not fitted
    (tmp_path/'reference').mkdir()
    (tmp_path/'reference'/suite.BASE_CONFIG.name).touch()
    suite.run(tmp_path,None,manifest)
    assert len(fitted)==1
    assert [b['cases'] for b in launches]==[[1]]
    assert len(rows)==2


def test_only_validated_original_curves_are_published_and_other_blocks_survive(tmp_path,monkeypatch):
    import inverse_analysis as analysis
    text=('bandwidth:\n  paths:\n    GM->L1:\n'
          '      model: constant_per_core_bandwidth_v1\n      gbps_per_core: 55\n'
          '    UB->GM:\n      model: constant_per_core_bandwidth_v1\n      gbps_per_core: 10\n'
          '    L2->L1:\n      model: constant_per_core_bandwidth_v1\n      gbps_per_core: 20\n'
          '\ncube:\n  model: preserved\n')
    target=tmp_path/'config.yaml';target.write_text(text)
    (tmp_path/'reference').mkdir()
    (tmp_path/'reference/performance_950PR_9599.yaml').write_text(text)
    params=dict(model=MODEL,b0_gbps_per_core=54.,core_alpha=0.,d0_bytes=13000.,data_beta=1.04)
    result=dict(fully_ready=False,paths={'GM->L1':dict(parameters=params,quality={'passed':True}),
                                       'UB->GM':dict(parameters=params,quality={'passed':False})})
    monkeypatch.setattr(analysis,'fit_all',lambda *args:result)
    with pytest.raises(ValueError, match='external profile'):
        analysis.apply_results(tmp_path,{},analysis.REPO/'core/config/arc_config'/'profile.yaml')
    with pytest.raises(ValueError, match='frozen reference'):
        analysis.apply_results(tmp_path,{},tmp_path/'reference/performance_950PR_9599.yaml')
    analysis.apply_results(tmp_path,{},target)
    after=target.read_text()
    assert 'b0_gbps_per_core: 54.0' in after
    assert after[after.index('    UB->GM:'):]==text[text.index('    UB->GM:'):]
    assert json.loads((tmp_path/'applied.json').read_text())['paths']==['GM->L1']
    analysis.apply_results(tmp_path,{},target)
    assert target.read_text()==after
    target.write_text(after.replace('b0_gbps_per_core: 54.0','b0_gbps_per_core: 80.0'))
    edited=target.read_text()
    with pytest.raises(ValueError,match='concurrent configuration edit'):
        analysis.apply_results(tmp_path,{},target)
    assert target.read_text()==edited


def test_retired_baseline_uses_verified_frozen_values_without_restoring_its_model(tmp_path):
    from inverse_analysis import baseline_time_us
    from finite_suite import digest
    from core.arch.performance.registry import PERFORMANCE_FUNCTIONS
    point=dict(id=0,op=0,cores=32,bytes=65536,repeats=1,role='validate')
    params=dict(model='retired_test_model')
    reference=tmp_path/'reference/performance_950PR_9599.yaml'
    reference.parent.mkdir()
    reference.write_text('archived configuration\n')
    (tmp_path/'reference_sha256.json').write_text(json.dumps({'reference/performance_950PR_9599.yaml':digest(reference)}))
    frozen=[dict(point,before_us=1.5)]
    assert baseline_time_us(tmp_path,params,point,frozen)==1.5
    with pytest.raises(KeyError,match='Unknown performance function'):
        PERFORMANCE_FUNCTIONS.evaluate(params['model'],{},params)
    with pytest.raises(ValueError,match='no unique frozen comparison'):
        baseline_time_us(tmp_path,params,dict(point,bytes=4096),frozen)
    with pytest.raises(ValueError,match='invalid frozen baseline time'):
        baseline_time_us(tmp_path,params,point,[dict(point,before_us=float('nan'))])
    reference.write_text('changed configuration\n')
    with pytest.raises(ValueError,match='verified configuration snapshot'):
        baseline_time_us(tmp_path,params,point,frozen)


def test_explicit_vector_selection_publishes_nested_parameters_and_survives_default_apply(tmp_path,monkeypatch):
    import yaml
    import inverse_analysis as analysis
    import inverse_selection as selection_module
    text='bandwidth:\n  paths:\n    GM->UB:\n      model: constant_per_core_bandwidth_v1\n      gbps_per_core: 10\n'
    target=tmp_path/'config.yaml';target.write_text(text)
    (tmp_path/'reference').mkdir()
    (tmp_path/'reference/performance_950PR_9599.yaml').write_text(text)
    params=dict(model=MODEL,b0_gbps_per_core=25.,core_alpha=0.,d0_bytes=6250.,data_beta=1.,
                single_core=dict(b0_gbps_per_core=50.,core_alpha=0.,d0_bytes=12500.,data_beta=1.))
    result=dict(fully_ready=False,measurement_sha256='samples',paths={'GM->UB':dict(parameters={},quality={'passed':False})})
    choice=dict(measurement_sha256='samples',paths={'GM->UB':dict(parameters=params)})
    monkeypatch.setattr(analysis,'fit_all',lambda *a:result)
    monkeypatch.setattr(selection_module,'select_vectors',lambda *a:choice)
    analysis.apply_results(tmp_path,{},target)
    assert yaml.safe_load(target.read_text())==yaml.safe_load(text)
    analysis.apply_results(tmp_path,{},target,select_best_vectors=True)
    assert yaml.safe_load(target.read_text())['bandwidth']['paths']['GM->UB']==params
    after=target.read_text()
    analysis.apply_results(tmp_path,{},target)
    assert target.read_text()==after
    published=json.loads((tmp_path/'applied.json').read_text())
    assert published['selected_vector_paths']==['GM->UB']
    assert not published['fully_ready']
