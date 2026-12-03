"""Raw-data matching and shared TileSim scheduling, independent of real devices."""
from copy import deepcopy
from dataclasses import replace
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock, patch

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.evaluation.l2_access import SDCMCostModelError
from core.common.backend_config import BackendConfig, CostModelSelection, CostModelSuite, resolve_backend
from core.pipeline.mir_to_eng import mir_module_to_eng_sim
from core.common.tile_op_enum import TileOpType
from core.backend.tile_op_costmodel import GLOBAL_TILEOP_REGISTRY, TileOpModelType
from core.backend.tile_op_costmodel.triton.calibration import CSV_HEADERS, CalibrationData, InvalidCalibration
from core.backend.tile_op_costmodel.triton.contracts import packet, packet_for_tileop, validate_module
from core.backend.tile_op_costmodel.triton import MissingTritonCalibration
from tilesim import predict_ttir

from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.mir_utils import OpNode, TaskNode, TensorRef, adaptor_nodes_to_mir
from core.frontend.adaptor.ttir.semantics import annotate_mir
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity

def tensor(n):
    return dict(shape=[n], block_shape=[1 << (n-1).bit_length()], dtype='float32', layout='ND')


def graph(n=64, op='add', attrs=None):
    inputs = {'x': tensor(n), 'y': tensor(n)} if op == 'add' else {'x': tensor(n)}
    node = dict(id='out', op=op, inputs=list(inputs), attrs=attrs or {}, output=tensor(n))
    accesses = []
    for kind, name, spec in [('load', k, v) for k,v in inputs.items()] + [('store', 'out', tensor(n))]:
        accesses.append(dict(kind=kind, value=name, spec=spec, mask=None,
            address=dict(op='addptr', args=[dict(op='argument', name='ptr_'+name), dict(op='range', start=0, end=n)])))
    return dict(name='test', inputs=inputs, nodes=[node], outputs=['out'], accesses=accesses, diagnostics=[])


def predict_graph(g, context, *, data_dir, **options):
    """Test fixture only: generate TTIR rather than bypassing the production pipeline."""
    if options.get('target') == ArchName.N910B1:
        return predict_ttir(data_dir/'unused.ttir', data_dir=data_dir, **options)
    n=next(iter(g['inputs'].values()))['shape'][0]
    block=1 << (n-1).bit_length()
    resident=not g.get('accesses')
    typ=f'tensor<{block}xf32>'
    args=', '.join(f'%p{i}: '+(typ if resident else '!tt.ptr<f32>') for i in range(len(g['inputs'])))
    if not resident: args+=', %result_ptr: !tt.ptr<f32>'
    lines=[f'module {{ tt.func public @{g["name"]}({args}) {{',
        f'%r = tt.make_range {{start = 0 : i32, end = {block} : i32}} : tensor<{block}xi32>',
        f'%h = arith.constant dense<{n}> : tensor<{block}xi32>',
        f'%mask = arith.cmpi slt, %r, %h : tensor<{block}xi32>']
    for i,name in enumerate(g['inputs']):
        if resident: continue
        lines.extend([f'%ps{i} = tt.splat %p{i} : !tt.ptr<f32> -> tensor<{block}x!tt.ptr<f32>>',
            f'%ptr{i} = tt.addptr %ps{i}, %r : tensor<{block}x!tt.ptr<f32>>, tensor<{block}xi32>',
            f'%{name} = tt.load %ptr{i}, %mask : tensor<{block}x!tt.ptr<f32>>'])
    for node in g['nodes']:
        op=node['op']; operands=['%'+name for name in node['inputs']]
        if resident: operands=['%p'+str(list(g['inputs']).index(name)) for name in node['inputs']]
        if op == 'clamp':
            attrs = node['attrs']
            lines.extend([f'%lower = arith.constant dense<{attrs["lower"]:.9e}> : {typ}',
                          f'%upper = arith.constant dense<{attrs["upper"]:.9e}> : {typ}',
                          f'%{node["id"]} = tt.clampf {operands[0]}, %lower, %upper, propagateNan = {attrs["propagate_nan"]} : {typ}'])
            continue
        if op.endswith('_scalar'):
            c=node['id']+'_scalar'
            lines.append(f'%{c} = arith.constant dense<{node["attrs"]["value"]:.9e}> : {typ}')
            operands.append('%'+c)
        name={'add':'arith.addf','mul_scalar':'arith.mulf','add_scalar':'arith.addf','unknown':'math.erf'}.get(op,'arith.mulf')
        lines.append(f'%{node["id"]} = {name} '+', '.join(operands)+f' : {typ}')
    if not resident:
        lines.extend([f'%os = tt.splat %result_ptr : !tt.ptr<f32> -> tensor<{block}x!tt.ptr<f32>>',
            f'%optr = tt.addptr %os, %r : tensor<{block}x!tt.ptr<f32>>, tensor<{block}xi32>',
            f'tt.store %optr, %{g["outputs"][0]}, %mask : tensor<{block}x!tt.ptr<f32>>'])
    if context.get('loop',{}).get('kind','none')!='none':
        lines[1:1]=['%lb = arith.constant 0 : i32','%ub = arith.constant 2 : i32',
                    '%step = arith.constant 1 : i32','scf.for %i = %lb to %ub step %step : i32 {']
        lines.append('}')
    lines+=['tt.return','}}']
    path=data_dir/'fixture.ttir';path.write_text('\n'.join(lines))
    return predict_ttir(path,data_dir=data_dir,**options)


@pytest.fixture
def data(tmp_path):
    return write_synthetic_calibration(tmp_path)


def write_synthetic_calibration(tmp_path, extra_packets=(), *, run_costs=(.02,)):
    """Synthetic linear timings verify the pipeline, never hardware accuracy."""
    packets = {}
    anchor_keys = []
    for op, value in [('add_scalar', .125), ('mul_scalar', .875), ('mul', None), ('add', None), ('clamp', None)]:
        attrs = dict(lower=-128.,upper=127.,propagate_nan='none') if op=='clamp' else {'value': value} if value is not None else {}
        g = graph(op=op, attrs=attrs)
        if op == 'mul':
            g['inputs']['y'] = tensor(64); g['nodes'][0]['inputs'].append('y')
        spec = packet(g['inputs'], g['nodes'][0]); packets[spec['key']] = spec
        if op not in ('add','clamp'): anchor_keys.append(spec['key'])
    packets.update({spec['key']: spec for spec in extra_packets})
    cases = [dict(case_id=1, kind='empty', split='control', packet_key=None, k=0, repeat_count=0)]
    for key in packets:
        for k, ns, split in [(1,[1,2,4,8,16],'train'),(2,[1,4,16],'train'),(1,[3,12,32],'holdout'),(3,[1,12],'holdout')]:
            for n in ns:
                cases.append(dict(case_id=len(cases)+1, kind='independent', split=split, packet_key=key, k=k, repeat_count=n))
    contract = dict(target='Ascend950PR_9579', backend='triton_simd', boundary='retained_vf',
        output_slots=2, timing_protocol='completed_compute_window-v2')
    plan = dict(identity='fixture', packets=packets, cases=cases, anchor_keys=anchor_keys, contract=contract)
    links, rows = [], []
    for run, cost in enumerate(run_costs):
        boundary = .03 * (run + 1)
        for c in cases:
            value = boundary + c['k']*c['repeat_count']*cost + (c['repeat_count']-1)*.001 if c['case_id']!=1 else .01
            for sample in range(8):
                row = {key:'' for key in CSV_HEADERS}
                row.update(id=len(rows)+1, env_id=3, api_type='triton', latency=value, is_delete=0)
                rows.append(row); links.append(dict(id=row['id'], run=run, case_id=c['case_id'], sample=sample, physical_core=None))
    csv_path = tmp_path/'performance_results.csv'
    with csv_path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=CSV_HEADERS);writer.writeheader();writer.writerows(rows)
    (tmp_path/'case_combinations.json').write_text(json.dumps(dict(
        collections={'fixture':dict(plan=plan,samples=links)}, csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest())))
    return tmp_path


def test_registered_type_and_exact_arch(data):
    assert TileOpModelType.from_backend_type(TileOpType.TRITON).to_backend_type() is TileOpType.TRITON
    assert GLOBAL_TILEOP_REGISTRY.has('add', ArchName.N950PR_9579, TileOpType.TRITON)
    assert not GLOBAL_TILEOP_REGISTRY.has('add', ArchName.N910B1, TileOpType.TRITON)
    with patch('core.backend.tile_op_costmodel.triton.contracts.packet', wraps=packet) as priced_packet:
        result = predict_graph(graph(), {}, data_dir=data)
    priced_packet.assert_called_once()
    assert result['status']=='approximation'
    assert result['data_transfer_bytes']=={'GM_2_UB':512,'UB_2_GM':256}
    assert len(result['events'])==4
    add = next(e for e in result['events'] if e['op']=='add')
    assert add['duration']==pytest.approx(.02)
    assert add['costmodel']['used_suite']=='triton'
    assert add['costmodel']['training_sample_ids']
    assert add['start']>=max(e['end'] for e in result['events'][:2])
    assert result['events'][-1]['start']>=add['end']
    assert result['predicted_us']==max(e['end'] for e in result['events'])


def test_dt_target_requires_matching_measurements(data):
    """Synthetic timings exercise target routing, not hardware accuracy."""
    target=ArchName.N950DT_9582
    with pytest.raises(ValueError,match='Calibration hardware conflicts'):
        predict_graph(graph(),{},data_dir=data,target=target)
    meta_path=data/'case_combinations.json';meta=json.loads(meta_path.read_text())
    meta['collections']['fixture']['plan']['contract']['target']='Ascend950DT_9582'
    meta_path.write_text(json.dumps(meta))
    result=predict_graph(graph(),{},data_dir=data)  # Infer the DT target from its calibration.
    assert result['status']=='approximation'
    assert result['target']=='950DT_9582'
    assert next(e for e in result['events'] if e['op']=='add')['duration']==pytest.approx(.02)


def test_missing_exact_shape_or_constant(data):
    for g in [graph(65),graph(op='add_scalar',attrs={'value':0.})]:
        result=predict_graph(g,{},data_dir=data)
        assert result['status']=='missing_calibration' and result['predicted_us'] is None
        assert len(result['missing'])==1
    # Ordinary nonzero FP32 literals use the same vadds cost family.
    compatible=predict_graph(graph(op='add_scalar',attrs={'value':.5}),{},data_dir=data)
    assert compatible['status']=='approximation'
    assert next(e for e in compatible['events'] if e.get('costmodel',{}).get('match_kind')=='shape_interpolation')['costmodel']['compatibility_policy']=='dense_pointwise_v1'


def test_exact_scalar_and_graph_renaming(data):
    result=predict_graph(graph(op='mul_scalar',attrs={'value':.875}),{},data_dir=data)
    assert result['status']=='approximation'
    renamed=graph();renamed['name']='different_kernel'
    assert predict_graph(renamed,{},data_dir=data)['predicted_us']==pytest.approx(predict_graph(graph(),{},data_dir=data)['predicted_us'])


def test_direct_scalar_handler_accepts_existing_mir_attribute(data):
    from core.arch import load_arch_config
    from core.common.entity import DType, MemLoc
    from core.backend.tile_op_costmodel import TileEntity, TileOpEntity, TileOpContext, TileOpCode, predict_tileop
    tensor_in=TileEntity('x',DType.FP32,MemLoc.UB,[1,64])
    tensor_out=TileEntity('out',DType.FP32,MemLoc.UB,[1,64])
    context=TileOpContext(load_arch_config(ArchName.N950PR_9579),1,False,True,data_dir=str(data))
    op=TileOpEntity('muls',TileOpCode.MULS,[tensor_in],[tensor_out],context,attrs={'scalar':.875})
    result=predict_tileop(tile_op=op,model_type=TileOpType.TRITON)
    assert result.latency==pytest.approx(.02)


def test_broadcast_preserves_source_and_prices_output_on_plain_fallback(data, monkeypatch):
    arch = ArchName.N910B3
    item = GLOBAL_TILEOP_REGISTRY.get(TileOpCode.BROADCAST, TileOpType.PLAIN, arch=arch)
    handler = Mock(wraps=item.handler)
    monkeypatch.setitem(GLOBAL_TILEOP_REGISTRY._items, item.key, replace(item, handler=handler))
    src = TensorRef('src', [8, 1], DType.FP32, MemLoc.UB)
    dst = TensorRef('dst', [8, 64], DType.FP32, MemLoc.UB)
    op = OpNode(TileOpCode.BROADCAST, [src], [dst])
    mir = adaptor_nodes_to_mir('broadcast', [TaskNode('task', body=[op])])
    for suite in (CostModelSuite.PLAIN, CostModelSuite.TRITON):
        backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(arch), effective_program_count=1,
            costmodel=CostModelSelection(suite=suite, fallback_suite=CostModelSuite.PLAIN, data_dir=data)))
        result = mir_module_to_eng_sim(mir, backend)
        handler.assert_called_once()
        request, = handler.call_args.args
        tile = request.tile_op
        assert [t.shape for t in tile.i_operand] == [[8, 1]]
        assert [t.shape for t in tile.o_operand] == [[8, 64]]
        full_tile = replace(tile, i_operand=tile.o_operand)
        assert result.latency == pytest.approx(item.handler(replace(request, tile_op=full_tile)).latency)
        handler.reset_mock()


def predict_clamp_barrier(data, suite, barrier):
    backend = resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N950PR_9579), effective_program_count=1,
        costmodel=CostModelSelection(suite=suite, fallback_suite=CostModelSuite.TRITON, data_dir=data)))
    src, dst = [TensorRef(name, [1,64], DType.FP32, MemLoc.UB) for name in ('src', 'dst')]
    op = OpNode(TileOpCode.CLAMP, [src], [dst],
                attrs=dict(lower=-128., upper=127., propagate_nan='none', pipe_barrier_after=barrier))
    mir = adaptor_nodes_to_mir('clamp', [TaskNode('task', body=[op])])
    return mir_module_to_eng_sim(mir, backend, retain_trace=True)


@pytest.mark.parametrize('suite', [CostModelSuite.TRITON, 'triton', 'TRITON', CostModelSuite.PLAIN])
def test_barrier_modes_use_distinct_raw_cases_and_dispatch_cache(data, suite):
    from core.arch import load_arch_config
    from core.backend.tile_op_costmodel import TileOpContext, predict_tileop
    meta_path=data/'case_combinations.json'
    meta=json.loads(meta_path.read_text())
    collection=meta['collections']['fixture']; plan=collection['plan']
    with (data/'performance_results.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    case_map={c['case_id']:c for c in plan['cases']}
    offset=max(case_map)
    plan['barrier_modes']=[False,True]
    for c in plan['cases']:c['barrier']=False
    plan['cases'] += [dict(c,case_id=c['case_id']+offset,barrier=True)
                      for c in list(plan['cases']) if c['kind']!='empty']
    original_rows={int(r['id']):r for r in rows}
    for link in list(collection['samples']):
        c=case_map[link['case_id']]
        if c['kind']=='empty':continue
        latency=.03+(c['k']*c['repeat_count']*.06+(c['repeat_count']-1)*.001)*(link['run']+1)
        rid=len(rows)+1
        rows.append(dict(original_rows[link['id']],id=rid,latency=latency))
        collection['samples'].append(dict(link,id=rid,case_id=c['case_id']+offset))
    csv_path=data/'performance_results.csv'
    with csv_path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=CSV_HEADERS);writer.writeheader();writer.writerows(rows)
    meta['csv_sha256']=hashlib.sha256(csv_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta))
    x=TileEntity('x',DType.FP32,MemLoc.UB,[1,64]);y=TileEntity('y',DType.FP32,MemLoc.UB,[1,64])
    for barrier,expected in [(False,.02),(True,.06),(False,.02)]:
        ctx=TileOpContext(load_arch_config(ArchName.N950PR_9579),1,barrier,True,data_dir=str(data))
        result=predict_tileop(tile_op=TileOpEntity('scalar',TileOpCode.MULS,[x],[y],ctx,attrs={'scalar':.875}),model_type=TileOpType.TRITON)
        assert result.latency==pytest.approx(expected)
        assert result.metadata['barrier']==barrier
        assert all((cid>offset)==barrier for cid in result.metadata['train_case_ids'])
    for barrier,expected in [(False,.02),(True,.06)]:
        result = predict_clamp_barrier(data, suite, barrier)
        assert result.latency == pytest.approx(expected)
        metadata = result.trace[0]['costmodel']
        assert metadata['used_suite'] == 'triton' and metadata['barrier'] is barrier
        assert metadata['fallback'] is (suite is CostModelSuite.PLAIN)


def test_missing_barrier_mode_does_not_reuse_unbarriered_data(data):
    with pytest.raises(ValueError,match='No calibration for barrier=True'):
        list(CalibrationData(data).models(barrier=True))
    for suite in (CostModelSuite.TRITON, CostModelSuite.PLAIN):
        with pytest.raises(SDCMCostModelError, match='No calibration for barrier=True'):
            predict_clamp_barrier(data, suite, True)


def test_unmeasured_barrier_mode_returns_missing_from_api_and_cli(data):
    path = data / 'case_combinations.json'
    meta = json.loads(path.read_bytes())
    plan = meta['collections']['fixture']['plan']
    plan['barrier_modes'] = [True]
    for case in plan['cases']:
        case['barrier'] = True
    path.write_text(json.dumps(meta))
    selected = predict_clamp_barrier(data, CostModelSuite.TRITON, True)
    assert selected.trace[0]['costmodel']['completion_us'] == pytest.approx(.02)
    result = predict_graph(graph(), {}, data_dir=data)
    assert result['status'] == 'missing_calibration' and result['predicted_us'] is None
    assert result['missing'] == {} and 'barrier=False' in result['reason']
    script = Path(__file__).resolve().parents[5] / 'scripts' / 'predict_triton.py'
    cli = subprocess.run([sys.executable, str(script), str(data / 'fixture.ttir'), '--data', str(data)],
                         capture_output=True, text=True)
    assert cli.returncode == 2, cli.stderr
    assert json.loads(cli.stdout)['status'] == 'missing_calibration'


def test_cast_and_compare_matching_keep_dtype_rounding_and_predicate():
    x=TileEntity('x',DType.FP32,MemLoc.UB,[1,64]);y=TileEntity('y',DType.FP32,MemLoc.UB,[1,64])
    half=TileEntity('half',DType.FP16,MemLoc.UB,[1,64]);mask=TileEntity('mask',DType.BOOL,MemLoc.UB,[1,64])
    cast=TileOpEntity('cast',TileOpCode.CAST,[x],[half],attrs={'round_mode':'rtne'})
    spec=packet_for_tileop(cast)
    assert spec['inputs'][0]['dtype']=='float32' and spec['output']['dtype']=='float16'
    cast.attrs['round_mode']='rtz'
    with pytest.raises(ValueError,match='rounding'):packet_for_tileop(cast)
    cast.attrs['round_mode']='rtne'
    for kind in ('bitcast','unsigned'):
        cast.attrs['cast_kind']=kind
        with pytest.raises(ValueError,match='cast kind'):packet_for_tileop(cast)
    compare=TileOpEntity('compare',TileOpCode.LESS,[x,y],[mask],attrs={'arithmetic_flags':'predicate=olt'})
    first=packet_for_tileop(compare)
    assert first['output']['dtype']=='bool'
    compare.attrs['arithmetic_flags']=None
    with pytest.raises(ValueError,match='explicit predicate'):packet_for_tileop(compare)
    compare.attrs['arithmetic_flags']='predicate=oeq'
    with pytest.raises(ValueError,match='conflicts'):packet_for_tileop(compare)
    compare.opcode=TileOpCode.EQUAL;compare.attrs['arithmetic_flags']='predicate=oeq'
    assert packet_for_tileop(compare)['key']!=first['key']
    select=TileOpEntity('select',TileOpCode.SELECT,[mask,x,y],[x])
    assert packet_for_tileop(select)['inputs'][0]['dtype']=='bool'


def test_output_block_and_unary_shape_must_match_calibration():
    x=TileEntity('x',DType.FP32,MemLoc.UB,[1,65])
    y=TileEntity('y',DType.FP32,MemLoc.UB,[1,65])
    op=TileOpEntity('exp',TileOpCode.EXP,[x],[y],attrs={'output_block_shape':[256]})
    with pytest.raises(ValueError,match='BLOCK'):packet_for_tileop(op)
    op.attrs={};op.o_operand=[TileEntity('scalar',DType.FP32,MemLoc.UB,[1,1])]
    with pytest.raises(ValueError,match='element count'):packet_for_tileop(op)
    op.opcode=TileOpCode.REDUCE_SUM;op.o_operand=[y];op.attrs={'axis':1}
    with pytest.raises(ValueError,match='one output element'):packet_for_tileop(op)


def test_unknown_op_loop_missing_memory_and_wrong_hardware_fail_closed(data):
    bad=graph();bad['nodes'][0]['op']='unknown';bad['nodes'][0]['inputs']=['x']
    for g,c in [(bad,{}),(graph(),{'loop':{'kind':'constant','count':2}}),(dict(graph(),accesses=[]),{})]:
        result=predict_graph(g,c,data_dir=data)
        assert result['status']=='unsupported_structure' and result['predicted_us'] is None
    with pytest.raises(ValueError,match='hardware'):
        predict_graph(graph(),{},data_dir=data,target=ArchName.N910B1)


def test_nonzero_runs_contribute_and_checksum_is_verified(tmp_path):
    data = write_synthetic_calibration(tmp_path, run_costs=(.02, .04, .15))
    path = data / 'case_combinations.json'
    meta = json.loads(path.read_bytes())
    for sample in meta['collections']['fixture']['samples']:
        sample['run'] += 1
    path.write_text(json.dumps(meta))
    result = predict_graph(graph(), {}, data_dir=data)
    add = next(event for event in result['events'] if event['op'] == 'add')
    assert add['duration'] == pytest.approx(.04)
    assert {source['run'] for source in add['costmodel']['calibration_sources']} == {1, 2, 3}
    assert 'dataset' not in result and 'run' not in result
    with (data/'performance_results.csv').open('a') as stream:stream.write('\n')
    with pytest.raises(ValueError,match='checksum'):
        CalibrationData(data)


def test_rejected_anchors_disqualify_only_their_run(tmp_path, caplog):
    path = write_synthetic_calibration(tmp_path, run_costs=(.02, .04))
    raw = CalibrationData(path)
    plan, _ = raw.plans['fixture']
    train = {c['case_id'] for c in plan['cases']
             if c['split'] == 'train' and c['packet_key'] in plan['anchor_keys'][:2]}
    for row in raw.rows['fixture', 0]:
        if row['case_id'] in train:
            row['latency_us'] -= .025
    model, = raw.models()
    add = next(key for key, spec in plan['packets'].items() if spec['op'] == 'add')
    assert model['run'] == 1 and model['profiles'][add]['completion_us'] == pytest.approx(.04)
    assert 'fixture run 0 barrier=False' in caplog.text and 'holdout_residual' in caplog.text
    del raw.rows['fixture', 1]
    with pytest.raises(InvalidCalibration, match='run 0 barrier=False: rejected required anchors'):
        raw.models()


def test_duplicate_busy_boundary_anchor_is_rejected(data):
    path = data / 'case_combinations.json'
    meta = json.loads(path.read_bytes())
    anchors = meta['collections']['fixture']['plan']['anchor_keys']
    anchors.append(anchors[0])
    path.write_text(json.dumps(meta))
    with pytest.raises(SDCMCostModelError, match='Duplicate busy-boundary anchor'):
        predict_graph(graph(), {}, data_dir=data)


def test_empty_window_uses_case_kind_and_run_samples(data):
    raw = CalibrationData(data)
    plan, _ = raw.plans['fixture']
    empty, = [c for c in plan['cases'] if c['kind'] == 'empty']
    original_id = empty['case_id']
    empty['case_id'] = 987
    with pytest.raises(InvalidCalibration, match='Missing samples for empty timing window 987'):
        raw.models()
    for row in raw.rows['fixture', 0]:
        if row['case_id'] == original_id:
            row['case_id'] = 987
    assert raw.models()[0]['idle_window_us'] == pytest.approx(.01)
    plan['cases'].append(dict(empty, case_id=988))
    with pytest.raises(InvalidCalibration, match='found 2'):
        raw.models()
    plan['cases'] = [c for c in plan['cases'] if c['kind'] != 'empty']
    with pytest.raises(InvalidCalibration, match='found 0'):
        raw.models()


@pytest.mark.parametrize('run_costs', [(-.0001, .04), (-.0001, -.0002)])
def test_failed_fit_isolated_per_run(tmp_path, run_costs):
    # Decreasing positive window times give the bad runs a negative fitted throughput.
    write_synthetic_calibration(tmp_path, run_costs=run_costs)
    result = predict_graph(graph(), {}, data_dir=tmp_path)
    if run_costs[1] > 0:
        assert result['status'] == 'approximation'
        add = next(event for event in result['events'] if event['op'] == 'add')
        assert add['duration'] == pytest.approx(.04)
        assert add['costmodel']['run'] == 1
    else:
        assert result['status'] == 'missing_calibration' and result['predicted_us'] is None
        assert result['missing'] == {}
        for run in (0, 1):
            assert f'fixture run {run} barrier=False: Missing/invalid busy-boundary anchor' in result['reason']


@pytest.mark.parametrize('overrides, reason', [
    ({'barrier_modes': [False, False]}, 'Invalid barrier modes'),
    ({'barrier_modes': []}, 'Invalid barrier modes'),
    ({'barrier_modes': [False]}, 'Missing or inconsistent case barrier mode'),
    ({'cases': []}, 'Expected one empty timing window'),
    ({'anchor_keys': ['unknown']}, 'Missing busy-boundary anchor in the plan'),
])
def test_malformed_plan_is_reported_even_with_a_valid_collection(tmp_path, overrides, reason):
    write_synthetic_calibration(tmp_path, run_costs=(.02, .04))
    path = tmp_path / 'case_combinations.json'
    meta = json.loads(path.read_bytes())
    valid = meta['collections']['fixture']
    plan = dict(valid['plan'], identity='malformed', **overrides)
    meta['collections']['malformed'] = dict(plan=plan, samples=[s for s in valid['samples'] if s['run'] == 1])
    valid['samples'] = [s for s in valid['samples'] if s['run'] == 0]
    path.write_text(json.dumps(meta))
    with pytest.raises(SDCMCostModelError, match=reason):
        predict_graph(graph(), {}, data_dir=tmp_path)


def test_all_collections_contribute_with_independent_case_ids(tmp_path):
    data = write_synthetic_calibration(tmp_path, run_costs=(.02, .04))
    path = data / 'case_combinations.json'
    meta = json.loads(path.read_bytes())
    first = meta['collections']['fixture']
    second_plan = deepcopy(first['plan'])
    second_plan['identity'] = 'second'
    # The same local case IDs describe Add[64] in the first plan and Add[256] in the second.
    old_key = next(key for key, spec in second_plan['packets'].items() if spec['op'] == 'add')
    del second_plan['packets'][old_key]
    changed = graph(256)
    spec = packet(changed['inputs'], changed['nodes'][0])
    second_plan['packets'][spec['key']] = spec
    for case in second_plan['cases']:
        if case['packet_key'] == old_key:
            case['packet_key'] = spec['key']
    meta['collections']['second'] = dict(plan=second_plan, samples=[
        dict(sample, run=0) for sample in first['samples'] if sample['run'] == 1])
    first['samples'] = [sample for sample in first['samples'] if sample['run'] == 0]
    path.write_text(json.dumps(meta))

    shared = graph(op='clamp', attrs=dict(lower=-128., upper=127., propagate_nan='none'))
    for requested, kind, cost in [(graph(64), 'exact', .02), (graph(256), 'exact', .04),
                                  (shared, 'exact', .03), (graph(128), 'shape_interpolation', (.02*2 + .04)/3)]:
        result = predict_graph(requested, {}, data_dir=data)
        assert result['status'] == 'approximation', result
        op = requested['nodes'][0]['op']
        event = next(event for event in result['events'] if event['op'] == op)
        assert event['costmodel']['match_kind'] == kind
        assert event['duration'] == pytest.approx(cost)

    second_plan['contract']['timing_protocol'] = 'different_window_protocol'
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='contract'):
        predict_graph(graph(64), {}, data_dir=data)


def test_input_alias_requires_matching_calibration(data):
    g=graph()
    g['nodes']=[dict(id='a',op='add',inputs=['x','x'],attrs={},output=tensor(64)),
        dict(id='b',op='add',inputs=['a','y'],attrs={},output=tensor(64))]
    # Alias-specific cost is deliberately not present; do not silently use x+y.
    g['outputs']=['b'];g['accesses'][-1]['value']='b'
    r=predict_graph(g,{},data_dir=data)
    assert r['status']=='missing_calibration'


@pytest.mark.parametrize('suite', [CostModelSuite.TRITON, 'triton', 'TRITON'])
def test_duration_provider_preserves_triton_operands(data, suite):
    from core.arch import BuiltinHardwareTarget
    from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
    from core.common.backend_config import BackendConfig, CostModelSelection, resolve_backend
    from core.frontend.ir.mir.effects import TensorRegion
    from core.frontend.ir.mir.event_view import Event

    provider = MirCostModelDurationProvider(resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(ArchName.N950PR_9579),
        costmodel=CostModelSelection(suite=suite, fallback_suite=None, data_dir=str(data)),
    )))
    x, y, dst = [TensorRegion(name, (0,), (64,), MemLoc.UB, DType.FP32) for name in ('x', 'y', 'dst')]
    distinct = provider.estimate(Event(0, TileOpCode.ADD, reads=[x, y], writes=[dst]))
    assert distinct.costmodel['packet']['input_aliases'] == [0, 1]
    with pytest.raises(MissingTritonCalibration) as alias:
        provider.estimate(Event(1, TileOpCode.ADD, reads=[x, x], writes=[dst]))
    assert alias.value.spec['input_aliases'] == [0, 0]

    scalar = TensorRegion('scalar', (0,), (1,), MemLoc.UB, DType.FP32)
    with pytest.raises(MissingTritonCalibration) as broadcast:
        provider.estimate(Event(2, TileOpCode.BROADCAST, reads=[scalar], writes=[dst],
                                attrs={'ttir_signature': {'operation': 'tt.broadcast'}}))
    assert broadcast.value.spec['inputs'][0]['shape'] == [1]
    assert broadcast.value.spec['output']['shape'] == [64]


def test_shared_mte_vec_overlap_preserves_nonadjacent_raw(data):
    g=graph()
    g['nodes']=[dict(id='a',op='mul_scalar',inputs=['x'],attrs={'value':.875},output=tensor(64)),
        dict(id='b',op='add',inputs=['x','y'],attrs={},output=tensor(64)),
        dict(id='c',op='add',inputs=['a','b'],attrs={},output=tensor(64))]
    g['outputs']=['c'];g['accesses'][-1]['value']='c'
    r=predict_graph(g,{},data_dir=data)
    first,second,a,b,c,store=r['events']
    assert a['start']>=first['end']
    assert a['start']<second['end']  # compute x while unrelated input y is arriving
    assert b['start']>=second['end']
    assert c['start']>=max(a['end'],b['end'])
    assert a['event_id'] in {p['event_id'] for p in c['predecessors'] if p['kind']=='raw'}
    assert store['start']>=c['end']


def test_no_collector_dependency():
    import ast
    root=Path(__file__).resolve().parents[5]
    for path in (root/'core/backend/tile_op_costmodel/triton').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom):assert not (node.module or '').startswith('tileop_profiler')


def test_dispatch_cache_does_not_hide_block_or_alias_changes(data):
    from core.arch import load_arch_config
    from core.common.entity import DType, MemLoc
    from core.backend.tile_op_costmodel import TileEntity, TileOpEntity, TileOpContext, TileOpCode
    from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, reset_tile_op_cache
    context = TileOpContext(load_arch_config(ArchName.N950PR_9579), 1, False, True, data_dir=str(data))
    x, y, z = [TileEntity(name, DType.FP32, MemLoc.UB, [1, 64]) for name in ('x','y','z')]
    op = TileOpEntity('add', TileOpCode.ADD, [x, y], [z], context,
                      attrs={'input_block_shapes': [[64], [64]], 'output_block_shape': [64]})
    reset_tile_op_cache()
    other = data / 'other'
    other.mkdir()
    write_synthetic_calibration(other, run_costs=(.04,))
    for directory, expected in [(data, .02), (other, .04), (data, .02)]:
        context.data_dir = str(directory)
        assert tile_op_dispatch(op, TileOpType.TRITON).latency == pytest.approx(expected)
    alias = deepcopy(op)
    alias.i_operand[1] = alias.i_operand[0]
    with pytest.raises(MissingTritonCalibration):
        tile_op_dispatch(alias, TileOpType.TRITON)
    block = deepcopy(op)
    block.attrs['input_block_shapes'][0] = [128]
    with pytest.raises(ValueError, match='BLOCK'):
        tile_op_dispatch(block, TileOpType.TRITON)


def module():
    x = TensorRef('input0', [1, 65], DType.FP32, MemLoc.UB)
    y = TensorRef('op0', [1, 65], DType.FP32, MemLoc.UB)
    gm = lambda name, offset: TensorRef(name, [1, 65], DType.FP32, MemLoc.GM, offsets=[0, offset])
    ops = [OpNode(TileOpCode.COPY, [gm('gm_x', 3)], [x], {'valid_shape': [1, 65]}),
           OpNode(TileOpCode.MULS, [x], [y], {'scalar': .5}),
           OpNode(TileOpCode.COPY, [y], [gm('gm_y', 7)], {'valid_shape': [1, 65]})]
    result = adaptor_nodes_to_mir('generic', [TaskNode('program', ops, core_type=CoreType.AIV)])
    result.attrs['ttir_context'] = {'frontend': 'text'}
    annotate_mir(result, {
        'input0': dict(block_shape=[128], prefix_mask=True, padding_value=0.0),
        'op0': dict(block_shape=[128], prefix_mask=True)},
        [{'canonical_line': 11}, {'canonical_line': 12}, {'canonical_line': 13}])
    return result


@pytest.mark.parametrize('change', ['block', 'missing_block'])
def test_missing_or_inconsistent_mir_block_is_rejected(change):
    mir = module()
    op = mir.funcs[0].body[0].body[1]
    if change == 'block':
        op.inputs[0].attrs['region']['attrs']['block_shape'] = [256]
    else:
        del op.inputs[0].attrs['region']['attrs']['block_shape']
    with pytest.raises(ValueError, match='BLOCK'):
        validate_module(mir)


@pytest.mark.parametrize('attrs', [
    {'operand_transforms': [{'operand': 0, 'transforms': [{'operation': 'tt.reshape', 'shape': [128]}]}]},
    {'arithmetic_flags': 'fastmath<fast>'},
])
def test_costmodel_rejects_unsupported_semantics(attrs):
    x = TileEntity('x', DType.FP32, MemLoc.UB, [1, 65])
    y = TileEntity('y', DType.FP32, MemLoc.UB, [1, 65])
    op = TileOpEntity('mul_scalar', TileOpCode.MULS, [x], [y], attrs={'scalar': .5, **attrs})
    with pytest.raises(ValueError):
        packet_for_tileop(op)


def test_direct_cost_preserves_scalar_and_aliases():
    x = TileEntity('x', DType.FP32, MemLoc.UB, [1, 65])
    y = TileEntity('y', DType.FP32, MemLoc.UB, [1, 65])
    op = TileOpEntity('mul_scalar', TileOpCode.MULS, [x], [y], attrs={'scalar': .5, 'input_block_shapes': [[128]], 'output_block_shape': [128]})
    assert packet_for_tileop(op)['attrs'] == {'value': .5}
    op.opcode, op.attrs, op.i_operand = TileOpCode.MUL, {'input_block_shapes': [[128], [128]], 'output_block_shape': [128]}, [x, y]
    distinct = packet_for_tileop(op)
    op.i_operand = [x, x]
    alias = packet_for_tileop(op)
    assert distinct['input_aliases'] == [0, 1]
    assert alias['input_aliases'] == [0, 0]
    assert distinct['key'] != alias['key']


def test_reduction_uses_mir_axis_combiner_and_padding_proof():
    x = TileEntity('x', DType.FP32, MemLoc.UB, [1, 65])
    y = TileEntity('y', DType.FP32, MemLoc.UB, [1, 1])
    op = TileOpEntity('sum', TileOpCode.REDUCE_SUM, [x], [y], attrs={'axis': 1, 'input_block_shapes': [[128]], 'output_block_shape': []})
    assert packet_for_tileop(op)['attrs'] == {'axis': 0, 'neutral': 0.0}
    for attrs in ({'axis': 0}, {'axis': 1, 'reduction_combiner': 'arith.addi'},
                  {'axis': 1, 'reduction_padding_valid': False},
                  {'axis': 1, 'arithmetic_flags': 'fastmath<fast>'}):
        op.attrs = dict(attrs, input_block_shapes=[[128]], output_block_shape=[])
        with pytest.raises(ValueError):
            packet_for_tileop(op)


def test_clamp_predicts_from_exact_calibration_and_reports_missing_variants(data):
    attrs=dict(lower=-128., upper=127., propagate_nan='none')
    result=predict_graph(graph(op='clamp',attrs=attrs),{},data_dir=data)
    assert result['status']=='approximation'
    node=next(e for e in result['events'] if e['op']=='clamp')
    assert node['duration']==pytest.approx(.02)
    assert node['costmodel']['used_suite']=='triton'
    assert node['costmodel']['packet']['attrs']==attrs
    for update in (dict(lower=-448.,upper=448.), dict(propagate_nan='all')):
        changed={**attrs,**update}
        missing=predict_graph(graph(op='clamp',attrs=changed),{},data_dir=data)
        assert missing['status']=='missing_calibration'
        assert missing['predicted_us'] is None
        assert next(iter(missing['missing'].values()))['attrs']==changed


def test_clamp_rejects_unknown_policy_and_dynamic_bounds(data):
    attrs=dict(lower=-128., upper=127., propagate_nan='bogus')
    result=predict_graph(graph(op='clamp',attrs=attrs),{},data_dir=data)
    assert result['status']=='unsupported_structure'
    assert result['predicted_us'] is None
    attrs['propagate_nan']='none'
    predict_graph(graph(op='clamp',attrs=attrs),{},data_dir=data)
    source=(data/'fixture.ttir').read_text().replace('tt.clampf %x, %lower, %upper','tt.clampf %x, %x, %upper')
    (data/'dynamic-clamp.ttir').write_text(source)
    result=predict_ttir(data/'dynamic-clamp.ttir',data_dir=data)
    assert result['status']=='unsupported_structure'
    assert 'constant bounds' in result['reason']
