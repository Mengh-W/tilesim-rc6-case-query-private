"""Shape generalization and provenance; synthetic costs are not hardware truth."""
from copy import deepcopy

import numpy as np
import pytest

from core.backend.tile_op_costmodel.triton.contracts import digest, packet
from core.backend.tile_op_costmodel.triton.interpolation import (
    MissingShapeCalibration, ShapeResolver, linear_weights, shape_descriptor,
)
from tests.ut.core.backend.tile_op_costmodel.test_triton import (
    graph, predict_graph, write_synthetic_calibration,
)


def spec(n, op='add', attrs=None):
    g = graph(n, op, attrs)
    return packet(g['inputs'], g['nodes'][0])


def model(entries, dataset='base', barrier=False, run=0):
    profiles, quality = {}, {}
    for p, latency, accepted in entries:
        profiles[p['key']] = dict(contract=p, completion_us=latency,
            first_window_us=latency+.03, occupancy_us=latency, loop_us=0., train_case_ids=[1])
        quality[p['key']] = dict(accepted=accepted)
    return dict(profiles=profiles, quality={'profiles': quality}, dataset=dataset, contract={},
                csv_sha256=dataset, run=run, barrier=barrier, boundary_us=.03,
                session={}, physical_core=0, sample_ids_by_case={1: [11,12]})


def unit_axis_spec():
    p=dict(version=3,op='broadcast',inputs=[dict(shape=[128],block_shape=[128],dtype='int32',storage='UB',mask=None)],
        output=dict(shape=[128,1],block_shape=[128,1],dtype='int32',storage='UB',mask=None),
        input_aliases=[0],attrs={},transforms=[],backend='triton_simd',boundary='retained_vf',
        signature=dict(operation='tt.expand_dims',inputs=['tensor<128xi32>'],outputs=['tensor<128x1xi32>'],attributes={'axis':1}))
    p['key']=digest(p)
    return p


def test_unit_axis_view_needs_no_calibration_and_is_not_fallback():
    cost,meta=ShapeResolver(model([])).resolve(unit_axis_spec())
    assert cost==0 and meta['match_kind']=='structural_view'
    assert meta['dependencies_preserved'] and not meta['calibrated']


@pytest.mark.parametrize('change',['broadcast','elements','dtype','axis','mask'])
def test_real_broadcast_or_invalid_view_still_requires_calibration(change):
    p=unit_axis_spec()
    if change=='broadcast':p['signature']['operation']='tt.broadcast'
    if change=='elements':p['output']['shape']=[128,2];p['output']['block_shape']=[128,2]
    if change=='dtype':p['output']['dtype']='int64'
    if change=='axis':p['signature']['attributes']['axis']=0
    if change=='mask':p['output']['mask']={'kind':'prefix','elements':64,'block':128}
    with pytest.raises(MissingShapeCalibration):ShapeResolver(model([])).resolve(p)


def test_exact_priority_and_adjacent_shape_interpolation():
    entries = [(spec(n), n/1000, True) for n in (32, 64, 256, 512)]
    resolver = ShapeResolver(model(entries))
    cost, meta = resolver.resolve(spec(64))
    assert cost == .064 and meta['match_kind'] == 'exact'
    cost, meta = resolver.resolve(spec(128))
    assert cost == pytest.approx(.128)
    assert meta['match_kind'] == 'shape_interpolation'
    endpoints = meta['interpolation_sources']
    assert {e['packet_key'] for e in endpoints} == {spec(64)['key'], spec(256)['key']}
    assert [e['weight'] for e in sorted(endpoints, key=lambda e:e['completion_us'])] == pytest.approx([2/3,1/3])
    assert all(e['training_sample_ids'] == {'1':[11,12]} for e in endpoints)
    assert not meta['extrapolated']


def test_rejected_exact_cost_does_not_contaminate_interpolation():
    resolver = ShapeResolver(model([(spec(64),.064,True), (spec(128),99.,False), (spec(256),.256,True)]))
    assert resolver.resolve(spec(128))[0] == pytest.approx(.128)
    with pytest.raises(MissingShapeCalibration, match='outside_sample_hull'):
        resolver.resolve(spec(1024))


def test_rejected_duplicate_does_not_replace_a_qualified_measurement():
    qualified = model([(spec(64), .064, True)])
    rejected = model([(spec(64), 99., False)], run=1)
    value, meta = ShapeResolver(qualified, rejected).resolve(spec(64))
    assert value == .064 and meta['match_kind'] == 'exact'


def test_multidimensional_convex_interpolation_and_hull_rejection():
    points = [[2,2],[2,8],[8,2]]
    weights = linear_weights(points, [4,4])
    assert weights == pytest.approx([1/3,1/3,1/3])
    assert np.asarray(weights) @ np.asarray(points) == pytest.approx([4,4])
    assert linear_weights(points, [7,7]) is None  # Inside bbox, outside triangle.
    assert linear_weights([[2,2],[8,8]], [4,6]) is None
    assert linear_weights([[2,2]], [4,4]) is None


@pytest.mark.parametrize('change', ['dtype','scalar','axis','alias','mask','signedness','rank','unit_axis','boundary'])
def test_semantic_and_geometry_topology_are_not_relaxed(change):
    base = dict(version=3, op='reduce_sum', inputs=[dict(shape=[4,64],block_shape=[4,64],dtype='float32',storage='UB',mask=None)],
                output=dict(shape=[4],block_shape=[4],dtype='float32',storage='UB',mask=None),
                input_aliases=[0], attrs={'axis':1,'value':2}, boundary='retained_vf', backend='triton_simd',
                signature={'operation':'arith.addf','inputs':['tensor<4x64xf32>'], 'outputs':['tensor<4xf32>'],'attributes':{}})
    other=deepcopy(base)
    if change=='dtype':other['inputs'][0]['dtype']='bfloat16'
    if change=='scalar':other['attrs']['value']=3
    if change=='axis':other['attrs']['axis']=0
    if change=='alias':other['input_aliases']=[1]
    if change=='mask':other['inputs'][0]['mask']={'kind':'prefix','elements':200,'block':256}
    if change=='signedness':other['signature']['operation']='arith.addi'
    if change=='rank':other['inputs'][0]['shape']=[256]
    if change=='unit_axis':other['inputs'][0]['shape']=[1,256]
    if change=='boundary':other['boundary']='other'
    assert shape_descriptor(base)[0] != shape_descriptor(other)[0]


def test_v3_signature_dimensions_can_change_without_changing_family():
    def make(n):
        return dict(version=3,op='add',inputs=[{'shape':[4,n],'block_shape':[4,n],'dtype':'int32','mask':None}],
            output={'shape':[4,n],'block_shape':[4,n],'dtype':'int32','mask':None},attrs={},
            signature={'operation':'arith.addi','inputs':[f'tensor<4x{n}xi32>'],'attributes':{}})
    assert shape_descriptor(make(32))[0] == shape_descriptor(make(128))[0]
    assert shape_descriptor(make(32))[1] != shape_descriptor(make(128))[1]


def test_ttir_event_uses_interpolated_cost_and_reports_its_endpoints(tmp_path):
    data = write_synthetic_calibration(tmp_path, [spec(256)])
    result = predict_graph(graph(128),{},data_dir=data)
    assert result['status']=='approximation'
    event=next(e for e in result['events'] if e['op']=='add')
    assert event['duration']==pytest.approx(.02)
    assert event['costmodel']['match_kind']=='shape_interpolation'
    assert {source['packet_key'] for source in event['costmodel']['interpolation_sources']} == {
        spec(64)['key'], spec(256)['key'],
    }
