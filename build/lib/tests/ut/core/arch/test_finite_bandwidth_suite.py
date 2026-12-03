"""Sampling, trace validation and data-isolation regressions."""
import csv
import json
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[4] / 'scripts/calibration/a5_camodel'
sys.path.insert(0, str(SCRIPTS))
from finite_suite import execute_batch, make_manifest
from finite_analysis import analyze_case
from inverse_analysis import aggregate


def test_fixed_sampling_contract_and_vector_topology():
    m = make_manifest()
    base = [c for c in m['cases'] if c['role'] != 'supplement']
    assert len(m['batches']) == 16
    assert len(base) == 61
    assert sum(c['role'] in ('fit','validate','local_scale') for c in base) == 54
    assert sum(c['role'] == 'repeat' for c in base) == 6
    assert [c['repeats'] for c in base if c['role']=='stream_diagnostic'] == [4]
    assert max(c['cores'] for c in base if c['op']==3) == 64
    assert max(c['cores'] for c in base if c['op']==0) == 32
    fit_keys = {(c['op'],c['cores'],c['bytes']) for c in m['cases'] if c['role'] in ('fit','supplement')}
    validation = {(c['op'],c['cores'],c['bytes']) for c in m['cases'] if c['role']=='validate'}
    assert fit_keys.isdisjoint(validation)
    assert all(c['bytes']%2048 == 0 for c in m['cases'] if c['op']==5)


def test_no_launch_after_deadline_or_attempt_limit(tmp_path):
    manifest=make_manifest()
    assert execute_batch(tmp_path,tmp_path,manifest,manifest['batches'][0],{'attempts':[{}]*20},float('inf')) is None
    assert execute_batch(tmp_path,tmp_path,manifest,manifest['batches'][0],{'attempts':[]},0) is None
    assert not list(tmp_path.iterdir())


def trace_fixture(tmp_path, *, cores=2, repeats=1, zero_length=False):
    case=dict(id=0,op=0,cores=cores,bytes=4096,repeats=repeats,
              role='fit' if repeats==1 else 'stream_diagnostic')
    events=[]
    for core_id in range(cores):
        core=f'core{core_id}.cubecore0'
        folder=tmp_path/core
        folder.mkdir()
        for repeat in range(repeats):
            # Deliberately overlapping events: union/window != sum(duration).
            detail=f'XN:X0={65536*core_id+4096*repeat},XM:X1={16 if zero_length else (128<<25)|16}'
            events.append(dict(ph='X',tid='MTE2',pid=core,name='MOV_OUT_TO_L1v2',
                               ts=repeat*.25,dur=.5,args={'detail':detail,'pc_addr':'0x100'}))
        with (folder/f'{core}_instr_exe.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['instr','addr','pipe','call_count','cycles','running_time(us)'])
            w.writeheader();w.writerow(dict(instr='MOV_OUT_TO_L1v2',addr='256',pipe='MTE2',call_count=repeats,
                                            cycles=900*repeats,**{'running_time(us)':.5+.25*(repeats-1)}))
    path=tmp_path/'trace.json'
    path.write_text(json.dumps(dict(displayTimeUnit='ns',traceEvents=events)))
    log='CASE_JSON='+json.dumps({**case,'soc_name':'Ascend950PR_9599'})+'\nCASE_DONE=0\n'
    return case,path,log


def test_trace_window_does_not_sum_across_cores_or_rescale_display_unit(tmp_path):
    case,path,log=trace_fixture(tmp_path)
    row,_=analyze_case(case,path,log)
    assert row['common_span_us']==.5
    assert row['summed_instruction_us']==1.
    assert row['aggregate_gbps']==pytest.approx(2*4096/.5/1000)
    assert row['cycles_per_us']==1800


def test_streaming_overlap_is_retained_but_cannot_enter_completion_fit(tmp_path):
    case,path,log=trace_fixture(tmp_path,repeats=4)
    row,_=analyze_case(case,path,log)
    assert row['common_span_us']==1.25
    assert row['summed_instruction_us']==4.
    with pytest.raises(ValueError,match='streaming/unknown role'):
        aggregate([row])


def test_zero_payload_operand_is_rejected(tmp_path):
    case,path,log=trace_fixture(tmp_path,zero_length=True)
    with pytest.raises(ValueError,match='payload operand mismatch'):
        analyze_case(case,path,log)


def test_missing_csv_and_wrong_soc_are_rejected(tmp_path):
    case,path,log=trace_fixture(tmp_path)
    with pytest.raises(ValueError,match='wrong actual SoC'):
        analyze_case(case,path,log.replace('9599','9589'))
    next(tmp_path.glob('core0*/*.csv')).unlink()
    with pytest.raises(ValueError,match='instruction CSV'):
        analyze_case(case,path,log)


def test_fixpipe_physical_payload_and_dual_destination_match_real_encodings():
    from finite_analysis import validate_operand
    for size,xm,xt in [(2048,'0x2000200100','0x10020'),(65536,'0x40004000100','0x10400')]:
        case=dict(op=5,bytes=size)
        event=dict(args={'detail':f'Src:L0C32, Dst:UB, XM:X1={xm}, XT:X0={xt}'})
        validate_operand(case,event)
        event['args']['detail']=f'Src:L0C32, Dst:UB, XM:X1={xm}, XT:X0=0'
        with pytest.raises(ValueError,match='dual-destination'): validate_operand(case,event)


def test_unrolled_stream_csv_unions_are_per_static_instruction(tmp_path):
    case,path,log=trace_fixture(tmp_path,cores=1,repeats=4)
    trace=json.loads(path.read_text())
    for i,event in enumerate(trace['traceEvents']): event['args']['pc_addr']=hex(256+4*i)
    path.write_text(json.dumps(trace))
    csv_path=next(tmp_path.glob('core*/*.csv'))
    with csv_path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['instr','addr','pipe','call_count','cycles','running_time(us)'])
        writer.writeheader()
        for i in range(4):
            writer.writerow(dict(instr='MOV_OUT_TO_L1v2',addr=str(256+4*i),pipe='MTE2',call_count=1,
                                 cycles=900,**{'running_time(us)':.5}))
    row,_=analyze_case(case,path,log)
    assert row['common_span_us']==1.25
    assert row['summed_instruction_us']==2.
