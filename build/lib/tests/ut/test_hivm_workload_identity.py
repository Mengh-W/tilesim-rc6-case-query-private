"""Composite logical identities preserve work and are independent of placement."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from core.frontend.ir.mir.core import ForOp, IndexVar, IfOp
from core.performance_analysis.load_balance.hivm_workload import analyze_hivm_workload
from core.performance_analysis.load_balance.analyzer import analyze_load_balance
from tests.ut.test_hivm_aic_workload import OPTIONS, item_for, matrix


def test_composite_identity_covers_reused_local_and_group_indices():
    item = item_for([ForOp(IndexVar('group'), 0, 2, body=[
        ForOp(IndexVar('tile'), 0, 3, body=[IfOp('tile != 1', then_body=[matrix()])])])])
    original = repr(item.module)
    baseline = analyze_hivm_workload(item, OPTIONS)
    legacy = analyze_hivm_workload(item, dict(OPTIONS, workload_task_index='tile'))
    assert legacy['status'] == 'not_applicable' and 'identities' in legacy['reason']
    options = dict(OPTIONS, workload_task_index='tile', workload_task_identity=['block','group','tile'])
    report = analyze_hivm_workload(item, options)
    assert report['status'] == 'estimated_only', report
    assert report['current_cores'] == baseline['current_cores']
    tasks = report['workload_search']['logical_tasks']
    assert len(tasks) == len({t['task_id'] for t in tasks}) == 18
    assert sum(t['matrix_instruction_count'] for t in tasks) == 12
    assert sum(t['matrix_scalar_ops'] == 0 for t in tasks) == 6
    assert {tuple(t['logical_coordinates'].values()) for t in tasks} == {
        (b,g,t) for b in range(3) for g in range(2) for t in range(3)}
    assert repr(item.module) == original
    # Rebinding physical cores must not rename the original logical work.
    request = item.evaluation_request
    placement = request.execution.placement
    new_bindings = {key:replace(value, cv_group=2-value.cv_group) for key,value in placement.bindings.items()}
    remapped = replace(item, evaluation_request=replace(request, execution=replace(
        request.execution, placement=replace(placement, bindings=new_bindings))))
    again = analyze_hivm_workload(remapped, options)
    assert again['status'] == 'estimated_only', again
    other = again['workload_search']['logical_tasks']
    assert {t['task_id'] for t in tasks} == {t['task_id'] for t in other}
    assert {t['task_id']:2-t['aic_core_id'] for t in tasks} == {t['task_id']:t['aic_core_id'] for t in other}


def test_identity_cannot_read_inner_or_unknown_indices():
    item=item_for([ForOp(IndexVar('q'),0,2,body=[ForOp(IndexVar('k'),0,2,body=[matrix()])])])
    for names in (['q','k'],['q','missing']):
        report=analyze_hivm_workload(item,dict(OPTIONS,workload_task_index='q',workload_task_identity=names))
        assert report['status']=='not_applicable'
        assert 'enclosing' in report['reason']
        assert 'workload_search' not in report


def test_incomplete_identity_still_rejects_collisions():
    item=item_for([ForOp(IndexVar('g'),0,2,body=[ForOp(IndexVar('q'),0,2,body=[matrix()])])])
    report=analyze_hivm_workload(item,dict(OPTIONS,workload_task_index='q',workload_task_identity=['block','q']))
    assert report['status']=='not_applicable' and 'identities' in report['reason']
    assert 'workload_search' not in report


@pytest.mark.parametrize('value',[[], 'q', ['q','q'], ['q',None], [''], ['block']])
def test_identity_options_reject_invalid_schema(value):
    context=SimpleNamespace(input_type='hivm_ir',mir_inputs=[])
    with pytest.raises(ValueError, match='workload_task_identity'):
        analyze_load_balance(context,{'load_balance':{'workload_task_index':'q','workload_task_identity':value}})


def test_identity_requires_boundary():
    with pytest.raises(ValueError,match='include workload_task_index'):
        analyze_load_balance(SimpleNamespace(input_type='hivm_ir',mir_inputs=[]),
                             {'load_balance':{'workload_task_identity':['q']}})
