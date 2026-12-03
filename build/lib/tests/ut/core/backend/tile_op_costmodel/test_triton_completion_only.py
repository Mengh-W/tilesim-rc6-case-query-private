"""K=1 can identify completion, but must never invent separate Q and G."""
import pytest

from core.backend.tile_op_costmodel.triton.calibration import assess, fit_packet, predict_window


def test_completion_only_retains_identifiable_parameters_and_holdout():
    train=[dict(case_id=n,k=1,repeat_count=n,packet_key='p',kind='independent',split='train') for n in [1,2,4,8,16]]
    med={c['case_id']:.2+(c['repeat_count']-1)*.03 for c in train}
    with pytest.raises(ValueError,match='Insufficient K/N'):
        fit_packet({},train,med)
    p=fit_packet({},train,med,completion_only=True)
    assert p['first_window_us']==pytest.approx(.2)
    assert p['repeat_step_us']==pytest.approx(.03)
    assert p['occupancy_us'] is None and p['loop_us'] is None
    with pytest.raises(ValueError,match='K>1'):predict_window(p,2,1)
    holdout=dict(case_id=12,k=1,repeat_count=12,packet_key='p',kind='independent',split='holdout')
    cases=train+[holdout]
    rows=[dict(run=0,case_id=c['case_id'],latency_us=.2+(c['repeat_count']-1)*.03) for c in cases for _ in range(5)]
    model=dict(run=0,barrier=False,profiles={'p':p})
    assert assess(dict(cases=cases),rows,model)['profiles']['p']['accepted']
    for r in rows:
        if r['case_id']==12:r['latency_us']*=2
    assert not assess(dict(cases=cases),rows,model)['profiles']['p']['accepted']


def test_full_fit_still_separates_q_and_g():
    cases=[dict(case_id=i,k=k,repeat_count=n) for i,(k,n) in enumerate([(1,1),(1,2),(1,4),(2,1),(2,4)])]
    med={c['case_id']:.2+(c['k']*c['repeat_count']-1)*.02+(c['repeat_count']-1)*.01 for c in cases}
    p=fit_packet({},cases,med)
    assert p['occupancy_us']==pytest.approx(.02)
    assert p['loop_us']==pytest.approx(.01)
    assert predict_window(p,3,12)==pytest.approx(1.01)
