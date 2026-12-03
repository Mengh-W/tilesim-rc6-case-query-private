"""Cost-family normalization must not erase execution-changing semantics."""
from copy import deepcopy

import pytest

from core.backend.tile_op_costmodel.triton.contracts import digest
from core.backend.tile_op_costmodel.triton.interpolation import MissingShapeCalibration, ShapeResolver, cost_descriptor
from tests.ut.core.backend.tile_op_costmodel.test_triton_interpolation import spec, model


def extended(n=128, block=None, dtype='float32', op='add', attrs=None, dims=None):
    block = block or n
    shape = dims or [n]
    physical = dims or [block]
    operand = dict(shape=shape, block_shape=physical, dtype=dtype, storage='UB', mask=None)
    if n<block:operand['mask']=dict(kind='prefix',elements=n,block=block)
    arity = 1 if op.endswith('_scalar') else 2
    source = 'arith.'+op.removesuffix('_scalar')+('f' if dtype.startswith(('float','bfloat')) else 'i')
    typestr='tensor<'+'x'.join(str(d) for d in physical)+'x'+{'float32':'f32','bfloat16':'bf16','float16':'f16','int32':'i32'}[dtype]+'>'
    packet=dict(version=3,op=op,inputs=[deepcopy(operand) for _ in range(arity)],output=deepcopy(operand),
        input_aliases=list(range(arity)),attrs=attrs or {},
        signature=dict(operation=source,inputs=[typestr]*arity,outputs=[typestr],attributes={}),transforms=[],
        backend='triton_simd',boundary='retained_vf',auxiliary_policy='explicit-mir-events')
    packet['key']=digest(packet)
    return packet


def test_dense_rank_mask_and_format_normalize_to_physical_work():
    legacy=spec(128)
    dense=extended(dims=[1,128,1])
    tail=extended(100,128)
    for p in (dense,tail):
        assert cost_descriptor(p)[:2]==cost_descriptor(legacy)[:2]
    resolver=ShapeResolver(model([(legacy,.2,True)]))
    value,meta=resolver.resolve(tail)
    assert value==.2
    assert meta['compatibility_policy']=='dense_pointwise_v1'
    assert meta['same_geometry_reuse']
    assert 'load_store_prefix_mask' in meta['compatibility_rules']
    assert meta['interpolation_sources'][0]['packet_key']==legacy['key']


def test_fill_provenance_can_share_cost_but_not_dtype_value_or_geometry():
    a=extended(128,op='fill')
    a.update(inputs=[],input_aliases=[],attrs={'value':0.})
    a['signature']=dict(operation='arith.constant',attributes={'constant':0.})
    b=deepcopy(a);b['signature']=dict(operation='tt.store',attributes={})
    assert cost_descriptor(a)[:2]==cost_descriptor(b)[:2]
    for field,value in [('value',1.),('value','-inf')]:
        changed=deepcopy(b);changed['attrs'][field]=value
        assert cost_descriptor(changed)[0]!=cost_descriptor(a)[0]
    changed=deepcopy(b);changed['output']['dtype']='int32'
    assert cost_descriptor(changed)[0]!=cost_descriptor(a)[0]
    changed=deepcopy(b);changed['signature']['attributes']['unknown']=True
    assert cost_descriptor(changed) is None


def test_interpolate_relaxed_family_by_block_not_valid_elements():
    resolver=ShapeResolver(model([(spec(64),.064,True),(spec(256),.256,True)]))
    assert resolver.resolve(extended(100,128))[0]==pytest.approx(.128)
    assert resolver.resolve(extended(dims=[1,128]))[0]==pytest.approx(.128)
    with pytest.raises(MissingShapeCalibration):resolver.resolve(extended(dims=[8,16]))
    with pytest.raises(MissingShapeCalibration):resolver.resolve(extended(300,512))


def test_strict_interpolation_remains_preferred_over_relaxed_same_block():
    query=spec(128)
    resolver=ShapeResolver(model([(spec(64),.064,True),(spec(256),.256,True),(extended(100,128),99.,True)]))
    value,meta=resolver.resolve(query)
    assert value==pytest.approx(.128)
    assert meta['compatibility_policy']=='strict_shape'


@pytest.mark.parametrize('value',[.125,.5,1.,1e-6])
def test_ordinary_fp32_add_literals_share_family(value):
    assert cost_descriptor(spec(128,'add_scalar',{'value':value}))[0]==cost_descriptor(spec(64,'add_scalar',{'value':2.}))[0]


def test_relaxed_same_shape_costs_are_averaged_not_arbitrarily_selected():
    a=spec(128,'mul_scalar',{'value':2.})
    b=spec(128,'mul_scalar',{'value':4.})
    query=spec(128,'mul_scalar',{'value':25.})
    resolver=ShapeResolver(model([(a,.1,True),(b,.3,True)]))
    value,meta=resolver.resolve(query)
    assert value==pytest.approx(.2)
    assert [e['weight'] for e in meta['interpolation_sources']]==[.5,.5]


@pytest.mark.parametrize('op,values', [('add_scalar',[0.,1e-45]),('mul_scalar',[0.,1.,-1.,1e-45])])
def test_special_literals_do_not_borrow_ordinary_arithmetic_cost(op,values):
    ordinary=cost_descriptor(spec(128,op,{'value':2.}))[0]
    for value in values:
        assert cost_descriptor(spec(128,op,{'value':value}))[0]!=ordinary


def test_integer_and_division_constants_are_not_relaxed():
    for op in ('add_scalar','mul_scalar'):
        assert cost_descriptor(extended(dtype='int32',op=op,attrs={'value':2}))[0]!=cost_descriptor(extended(dtype='int32',op=op,attrs={'value':4}))[0]
    assert cost_descriptor(spec(128,'div_scalar',{'value':2.,'side':'right'}))[0]!=cost_descriptor(spec(128,'div_scalar',{'value':4.,'side':'right'}))[0]


def test_one_point_and_true_multidimensional_vector_paths_remain_distinct():
    assert cost_descriptor(extended(1,dtype='int32'))[0]!=cost_descriptor(extended(2,dtype='int32'))[0]
    assert cost_descriptor(extended(dims=[8,16]))[0]!=cost_descriptor(extended(dims=[1,128]))[0]


@pytest.mark.parametrize('change',['dtype','alias','nan','flags','broadcast','mask','reduction','storage','boundary'])
def test_execution_changing_contracts_remain_separate(change):
    base=extended()
    other=deepcopy(base)
    if change=='dtype':other=extended(dtype='bfloat16')
    if change=='alias':other['input_aliases']=[0,0]
    if change=='nan':other['signature']['operation']='arith.minimumf'
    if change=='flags':other['signature']['attributes']['fastmath']='fast'
    if change=='broadcast':other['inputs'][0]['shape']=[1];other['inputs'][0]['block_shape']=[1]
    if change=='mask':other['inputs'][0]['mask']={'kind':'arbitrary'}
    if change=='reduction':other['op']='reduce_sum'
    if change=='storage':other['inputs'][0]['storage']='GM'
    if change=='boundary':other['boundary']='native_fused'
    descriptor=cost_descriptor(other)
    assert descriptor is None or descriptor[0]!=cost_descriptor(base)[0]


def test_cast_conversion_kind_rounding_and_signedness_are_preserved():
    a=extended(op='add_scalar')
    a['op']='cast';a['attrs']={'rounding':'rtne : tensor<128xf32'}
    a['output']['dtype']='float8_e4m3fn'
    a['signature']['operation']='tt.fp_to_fp'
    a['signature']['attributes']={'rounding':'rtne : tensor<128xf32'}
    b=deepcopy(a);b['attrs']['rounding']='rtne';b['signature']['attributes']['rounding']='rtne'
    assert cost_descriptor(a)[0]==cost_descriptor(b)[0]
    b['attrs']['rounding']='rtz';b['signature']['attributes']['rounding']='rtz'
    assert cost_descriptor(a)[0]!=cost_descriptor(b)[0]
    b['signature']['operation']='arith.bitcast'
    assert cost_descriptor(a)[0]!=cost_descriptor(b)[0]


def test_legacy_and_extended_numeric_cast_share_cost_family():
    legacy=spec(128)
    legacy.update(op='cast',inputs=legacy['inputs'][:1],input_aliases=[0],attrs={'rounding':'rtne'})
    legacy['output']['dtype']='bfloat16'
    v3=extended(op='add_scalar')
    v3.update(op='cast',attrs={'rounding':'CAST_NONE'})
    v3['output']['dtype']='bfloat16';v3['signature']['operation']='arith.truncf'
    assert cost_descriptor(legacy)[:2]==cost_descriptor(v3)[:2]
