"""TTIR memory identities, store producers and runtime control dependencies."""
import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.tile_op_costmodel.triton.contracts import validate_module
from core.common.backend_config import BackendConfig, CostModelSelection, CostModelSuite, resolve_backend
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam
from core.frontend.ir.mir.effects import EffectKind
from tests.ut.core.backend.tile_op_costmodel.test_triton import write_synthetic_calibration
from tilesim import predict_ttir


def lower(text, grid):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579),
                                           costmodel=CostModelSelection(suite=CostModelSuite.TRITON)))
    module = build_mir_from_ttir(text, TTIRExtraParam(grid=grid), backend)
    validate_module(module)
    body = module.funcs[0].body[0].body
    return body[0].then_body if grid else body


@pytest.mark.parametrize('grid', [None, [1]])
def test_copy_effects_retain_each_access(grid):
    text = '''module { tt.func public @copy(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
      %r = tt.make_range {start=0 : i32, end=64 : i32} : tensor<64xi32>
      %xs = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %ys = tt.splat %y : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %xp = tt.addptr %xs, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %yp = tt.addptr %ys, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %v = tt.load %xp : tensor<64x!tt.ptr<f32>>
      tt.store %yp, %v : tensor<64x!tt.ptr<f32>>
      %n = arith.constant dense<64> : tensor<64xi32>
      %next = tt.addptr %yp, %n : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      tt.store %next, %v : tensor<64x!tt.ptr<f32>>
      tt.return
    }}'''
    ops = lower(text, grid)
    accesses = [(effect.kind, effect.region.attrs['gm_allocation'], effect.region.attrs['gm_byte_offset'])
                for op in ops for effect in op.effects if 'gm_allocation' in effect.region.attrs]
    assert accesses == [(EffectKind.READ, 'x', 0), (EffectKind.WRITE, 'y', 0), (EffectKind.WRITE, 'y', 256)]
    assert ops[0].outputs[0].name == ops[1].inputs[0].name == ops[2].inputs[0].name


@pytest.mark.parametrize('store_prefix', [None, 32, 48, 56])
def test_store_uses_its_own_mask_after_padded_load(tmp_path, store_prefix):
    mask = ', %store_mask' if store_prefix is not None else ''
    path = tmp_path / 'padded_copy.ttir'
    path.write_text(f'''module {{ tt.func public @copy(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {{
      %r = tt.make_range {{start=0 : i32, end=64 : i32}} : tensor<64xi32>
      %n = arith.constant dense<48> : tensor<64xi32>
      %k = arith.constant dense<{store_prefix or 64}> : tensor<64xi32>
      %zero = arith.constant dense<0.0> : tensor<64xf32>
      %load_mask = arith.cmpi slt, %r, %n : tensor<64xi32>
      %store_mask = arith.cmpi slt, %r, %k : tensor<64xi32>
      %xs = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %ys = tt.splat %y : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %xp = tt.addptr %xs, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %yp = tt.addptr %ys, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %v = tt.load %xp, %load_mask, %zero : tensor<64x!tt.ptr<f32>>
      tt.store %yp, %v{mask} : tensor<64x!tt.ptr<f32>>
      tt.return
    }}}}''')
    write_synthetic_calibration(tmp_path)
    for grid in (None, [1]):
        result = predict_ttir(path, data_dir=tmp_path, grid=grid)
        written = store_prefix or 64
        expected_bytes = {'GM_2_UB': 192, 'UB_2_GM': written * 4}
        if grid and written > 48:
            fill, = result['missing'].values()
            assert fill['op'] == 'fill' and fill['attrs']['value'] == 0
            write_synthetic_calibration(tmp_path, [fill])
            result = predict_ttir(path, data_dir=tmp_path, grid=grid)
            expected_bytes['UB_2_UB'] = 192
            load, padding, copy, store = result['events']
            assert max(load['end'], padding['end']) <= copy['start'] and copy['end'] <= store['start']
        else:
            load, store = result['events']
            assert store['start'] >= load['end']
        assert result['data_transfer_bytes'] == expected_bytes


@pytest.mark.parametrize('offset', ['%idx', '%constant'])
def test_block_pointer_preserves_runtime_address_producer(tmp_path, offset):
    path = tmp_path / 'block_ptr.ttir'
    path.write_text(f'''module {{ tt.func public @copy(%x: !tt.ptr<f32>, %index: !tt.ptr<i32>, %y: !tt.ptr<f32>) {{
      %r = tt.make_range {{start=0 : i32, end=4 : i32}} : tensor<4xi32>
      %xs = tt.splat %x : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
      %xp = tt.addptr %xs, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
      %v = tt.load %xp : tensor<4x!tt.ptr<f32>>
      %idx = tt.load %index : !tt.ptr<i32>
      %constant = arith.constant 2 : i32
      %size = arith.constant 32 : i64
      %stride = arith.constant 1 : i64
      %p = tt.make_tensor_ptr %y, [%size], [%stride], [{offset}] {{order = array<i32: 0>}} : <tensor<4xf32>>
      tt.store %p, %v : !tt.ptr<tensor<4xf32>>
      tt.return
    }}}}''')
    write_synthetic_calibration(tmp_path)
    result = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs={'index': [2]})
    assert result['data_transfer_bytes'] == {'GM_2_UB': 20, 'UB_2_GM': 16}
    data, index, store = result['events']
    expected = [data, index] if offset == '%idx' else [data]
    assert {p['event_id'] for p in store['predecessors'] if p['kind'] == 'raw'} == {e['event_id'] for e in expected}
    assert store['start'] >= max(e['end'] for e in expected)


def test_constant_store_requires_the_same_fill_with_or_without_grid(tmp_path):
    text = '''module { tt.func public @fill(%x: !tt.ptr<f32>) {
      %r = tt.make_range {start=0 : i32, end=64 : i32} : tensor<64xi32>
      %base = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %p = tt.addptr %base, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %value = arith.constant dense<7.0> : tensor<64xf32>
      tt.store %p, %value : tensor<64x!tt.ptr<f32>>
      tt.return
    }}'''
    path = tmp_path / 'fill.ttir'
    path.write_text(text)
    write_synthetic_calibration(tmp_path)
    missing = []
    for grid in (None, [1]):
        fill, store = lower(text, grid)
        assert fill.outputs[0].name == store.inputs[0].name
        result = predict_ttir(path, data_dir=tmp_path, grid=grid)
        assert result['status'] == 'missing_calibration' and result['predicted_us'] is None
        packet, = result['missing'].values()
        assert packet['op'] == 'fill' and packet['attrs'] == {'value': 7.0}
        missing.append(packet)
    assert missing[0] == missing[1]
    write_synthetic_calibration(tmp_path, [missing[0]])
    for grid in (None, [1]):
        result = predict_ttir(path, data_dir=tmp_path, grid=grid)
        fill, store = result['events']
        assert result['status'] == 'approximation'
        assert store['start'] >= fill['end']
        assert result['data_transfer_bytes'] == {'UB_2_GM': 256}


@pytest.mark.parametrize('pointer_op, pointer_type', [
    ('tt.addptr %base, %zero : !tt.ptr<i32>, i32', '!tt.ptr<i32>'),
    ('tt.make_tensor_ptr %base, [%one], [%one], [%zero] {order = array<i32: 0>} : <tensor<1xi32>>',
     '!tt.ptr<tensor<1xi32>>'),
])
@pytest.mark.parametrize('address', ['%loaded', '%constant'])
def test_int_to_ptr_retains_address_dependency(tmp_path, pointer_op, pointer_type, address):
    if pointer_type == '!tt.ptr<i32>':
        read_data = '%value = tt.load %x : !tt.ptr<i32>'
    else:
        read_data = '''%xs = tt.splat %x : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
        %value = tt.load %xs : tensor<1x!tt.ptr<i32>>'''
    path = tmp_path / 'indirect_store.ttir'
    path.write_text(f'''module {{ tt.func public @copy(%x: !tt.ptr<i32>, %addr: !tt.ptr<i64>, %y: !tt.ptr<i32>) {{
        {read_data}
        %loaded = tt.load %addr : !tt.ptr<i64>
        %constant = arith.constant 1024 : i64
        %base = tt.int_to_ptr {address} : i64 -> !tt.ptr<i32>
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i64
        %dest = {pointer_op}
        tt.store %dest, %value : {pointer_type}
        tt.return
    }}}}''')
    write_synthetic_calibration(tmp_path)
    result = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs={
        'addr': [1024], 'y': {'pointer': 1024, 'dtype': 'torch.int32', 'shape': [1]},
    })
    data_load, address_load, store = result['events']
    expected = [data_load, address_load] if address == '%loaded' else [data_load]
    assert {p['event_id'] for p in store['predecessors'] if p['kind'] == 'raw'} == {e['event_id'] for e in expected}
    assert store['start'] >= max(e['end'] for e in expected)


@pytest.mark.parametrize('dtype,count', [('torch.int8', 128), ('torch.float32', 32), ('bfloat16', 64)])
def test_int_to_ptr_uses_backing_allocation_byte_extent(tmp_path, dtype, count):
    path = tmp_path / 'indirect.ttir'
    path.write_text('''module { tt.func public @copy(%x: !tt.ptr<i32>, %addr: !tt.ptr<i64>, %y: !tt.ptr<i32>) {
        %v = tt.load %x : !tt.ptr<i32>
        %a = tt.load %addr : !tt.ptr<i64>
        %p = tt.int_to_ptr %a : i64 -> !tt.ptr<i32>
        tt.store %p, %v : !tt.ptr<i32>
        tt.return
    }}''')
    write_synthetic_calibration(tmp_path)
    inputs = {'addr': [10124], 'y': {'pointer': 10000, 'dtype': dtype, 'shape': [count]}}
    launch = dict(data_dir=tmp_path, grid=[1], tensor_inputs=inputs)
    result = predict_ttir(path, **launch)
    assert result['status'] == 'approximation', result
    assert result['data_transfer_bytes'] == {'GM_2_UB': 12, 'UB_2_GM': 4}
    inputs['addr'] = [10128]
    outside = predict_ttir(path, **launch)
    assert outside['status'] == 'unsupported_structure' and 'backing allocation' in outside['reason']


@pytest.mark.parametrize('predicate, mixed_store_bytes', [('slt', 4), ('sge', 3)])
def test_masked_load_uses_each_other_lane(tmp_path, predicate, mixed_store_bytes):
    path = tmp_path / 'masked_load.ttir'
    text = f'''module {{ tt.func public @copy(%x: !tt.ptr<i1>, %other: !tt.ptr<i1>, %y: !tt.ptr<i1>) {{
        %r = tt.make_range {{start=0 : i32, end=4 : i32}} : tensor<4xi32>
        %two = arith.constant dense<2> : tensor<4xi32>
        %mask = arith.cmpi {predicate}, %r, %two : tensor<4xi32>
        %xs = tt.splat %x : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
        %os = tt.splat %other : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
        %ys = tt.splat %y : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
        %xp = tt.addptr %xs, %r : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
        %op = tt.addptr %os, %r : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
        %yp = tt.addptr %ys, %r : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
        %fallback = tt.load %op : tensor<4x!tt.ptr<i1>>
        %true = arith.constant dense<true> : tensor<4xi1>
        %value = tt.load %xp, %mask, %fallback : tensor<4x!tt.ptr<i1>>
        tt.store %yp, %fallback, %value : tensor<4x!tt.ptr<i1>>
        tt.return
    }}}}'''
    write_synthetic_calibration(tmp_path)
    path.write_text(text)
    static = predict_ttir(path, data_dir=tmp_path)
    assert static['status'] == 'unsupported_structure' and 'runtime other' in static['reason']
    inputs = {'x': [True] * 4}
    unknown = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs=inputs)
    assert unknown['status'] == 'unsupported_structure' and 'other' in unknown['reason']
    inputs['other'] = [True, False, True, True]
    mixed = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs=inputs)
    assert mixed['data_transfer_bytes']['UB_2_GM'] == mixed_store_bytes

    inputs['other'] = [True] * 4
    uniform = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs=inputs)
    path.write_text(text.replace('%xp, %mask, %fallback', '%xp, %mask, %true'))
    constant = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs=inputs)
    if constant['status'] == 'missing_calibration':
        write_synthetic_calibration(tmp_path, constant['missing'].values())
        constant = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs=inputs)
    assert constant['data_transfer_bytes'] == {'GM_2_UB': 6, 'UB_2_GM': 4}
    # A runtime other is copied to the resident result before overlaying active lanes.
    assert uniform['data_transfer_bytes'] == {**constant['data_transfer_bytes'], 'UB_2_UB': 4}


def write_masked_f32_copy(path, *, limit=2, fallback='%fallback = tt.load %op : tensor<4x!tt.ptr<f32>>',
                          compare_store=False, body=None):
    store = 'tt.store %yp, %value : tensor<4x!tt.ptr<f32>>'
    if compare_store:
        store = ('%keep = arith.cmpf oge, %value, %fallback : tensor<4xf32>\n'
                 '    tt.store %yp, %value, %keep : tensor<4x!tt.ptr<f32>>')
    if body is None:
        body = '%value = tt.load %xp, %mask, %fallback : tensor<4x!tt.ptr<f32>>\n' + store
    path.write_text(f'''module {{ tt.func public @copy(%x: !tt.ptr<f32>, %other: !tt.ptr<f32>, %y: !tt.ptr<f32>) {{
        %r = tt.make_range {{start=0 : i32, end=4 : i32}} : tensor<4xi32>
        %limit = arith.constant dense<{limit}> : tensor<4xi32>
        %mask = arith.cmpi slt, %r, %limit : tensor<4xi32>
        %xs = tt.splat %x : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %os = tt.splat %other : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %ys = tt.splat %y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %xp = tt.addptr %xs, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %op = tt.addptr %os, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %yp = tt.addptr %ys, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        {fallback}
        {body}
        tt.return
    }}}}''')


@pytest.mark.parametrize('limit, expand', [(1, False), (0, False), (0, True), (1, True)])
def test_chained_masked_load_uses_full_padded_fallback(tmp_path, limit, expand):
    path = tmp_path / 'chained.ttir'
    fallback = '''%two = arith.constant dense<2> : tensor<4xi32>
        %inner_mask = arith.cmpi slt, %r, %two : tensor<4xi32>
        %half = arith.constant dense<0.5> : tensor<4xf32>
        %fallback = tt.load %op, %inner_mask, %half : tensor<4x!tt.ptr<f32>>'''
    body = None
    if expand:
        body = '''%wide = tt.expand_dims %fallback {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
        %xp2 = tt.expand_dims %xp {axis = 0 : i32} : tensor<4x!tt.ptr<f32>> -> tensor<1x4x!tt.ptr<f32>>
        %yp2 = tt.expand_dims %yp {axis = 0 : i32} : tensor<4x!tt.ptr<f32>> -> tensor<1x4x!tt.ptr<f32>>
        %mask2 = tt.expand_dims %mask {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
        %value = tt.load %xp2, %mask2, %wide : tensor<1x4x!tt.ptr<f32>>
        tt.store %yp2, %value : tensor<1x4x!tt.ptr<f32>>'''
    write_masked_f32_copy(path, limit=limit, fallback=fallback, body=body)
    write_synthetic_calibration(tmp_path)
    inputs = {'x': [1.0], 'other': [2.0, 3.0]} if limit else {}
    launch = dict(data_dir=tmp_path, grid=[1], tensor_inputs=inputs)
    missing = predict_ttir(path, **launch)
    assert missing['status'] == 'missing_calibration', missing
    fill, = missing['missing'].values()
    assert fill['op'] == 'fill' and fill['attrs']['value'] == 0.5
    write_synthetic_calibration(tmp_path, [fill])
    result = predict_ttir(path, **launch)
    assert result['status'] == 'approximation'
    assert result['data_transfer_bytes'] == {'GM_2_UB': 8 + 4 * limit, 'UB_2_UB': 8, 'UB_2_GM': 16}
    inner, padding, prefix_copy, *consumers = result['events']
    assert padding['op'] == 'vec_dup'
    assert max(inner['end'], padding['end']) <= prefix_copy['start']
    if expand:
        view = consumers.pop(0)
        assert view['op'] == 'broadcast' and view['start'] == view['end']
        assert prefix_copy['event_id'] in {p['event_id'] for p in view['predecessors'] if p['kind'] == 'raw'}
    previous = view if expand else prefix_copy
    assert len(consumers) == limit + 1
    for event, dependency in zip(consumers, ['waw'] * limit + ['raw']):
        assert event['op'] == 'copy'
        assert previous['event_id'] in {p['event_id'] for p in event['predecessors'] if p['kind'] == dependency}
        assert event['start'] >= previous['end']
        previous = event


def test_chained_masked_load_copies_full_resident_fallback(tmp_path):
    path = tmp_path / 'chained.ttir'
    write_masked_f32_copy(path, limit=1)
    write_synthetic_calibration(tmp_path)
    full = predict_ttir(path, grid=[1], data_dir=tmp_path, tensor_inputs={'other': [2.0, 3.0, 0.5, 0.5]})
    assert full['status'] == 'approximation'
    assert full['data_transfer_bytes'] == {'GM_2_UB': 20, 'UB_2_UB': 16, 'UB_2_GM': 16}


def test_masked_load_preserves_fractional_other_for_integer_json_inputs(tmp_path):
    path = tmp_path / 'fractional_other.ttir'
    write_masked_f32_copy(path, compare_store=True)
    write_synthetic_calibration(tmp_path)
    inputs = {'x': [1.0] * 4, 'other': [0.5] * 4}
    launch = dict(data_dir=tmp_path, grid=[1], tensor_inputs=inputs)
    missing = predict_ttir(path, **launch)
    compare, = missing['missing'].values()
    assert compare['op'] == 'compare'
    write_synthetic_calibration(tmp_path, [compare])
    for one in (1, 1.0):
        inputs['x'] = [one] * 4
        result = predict_ttir(path, **launch)
        assert result['data_transfer_bytes']['UB_2_GM'] == 16


@pytest.mark.parametrize('fallback, operation, input_type, input_block', [
    ('''%scalar = tt.load %other : !tt.ptr<f32>
        %fallback = tt.splat %scalar : f32 -> tensor<4xf32>''', 'tt.splat', 'f32', []),
    ('''%ptr = tt.splat %other : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
        %one = tt.load %ptr : tensor<1x!tt.ptr<f32>>
        %fallback = tt.broadcast %one : tensor<1xf32> -> tensor<4xf32>''', 'tt.broadcast', 'tensor<1xf32>', [1]),
])
def test_masked_load_initializes_other_from_broadcast(tmp_path, fallback, operation, input_type, input_block):
    path = tmp_path / 'splat_other.ttir'
    write_masked_f32_copy(path, fallback=fallback)
    write_synthetic_calibration(tmp_path)
    launch = dict(data_dir=tmp_path, grid=[1], tensor_inputs={'other': [0.5]})
    missing = predict_ttir(path, **launch)
    assert missing['status'] == 'missing_calibration', missing
    broadcast, = missing['missing'].values()
    assert broadcast['op'] == 'broadcast'
    assert broadcast['inputs'][0]['block_shape'] == input_block and broadcast['output']['block_shape'] == [4]
    assert broadcast['signature']['operation'] == operation
    assert broadcast['signature']['inputs'] == [input_type]
    write_synthetic_calibration(tmp_path, [broadcast])
    result = predict_ttir(path, **launch)
    assert result['data_transfer_bytes'] == {'GM_2_UB': 12, 'UB_2_GM': 16}
    source, init, overlay, store = result['events']
    assert init['op'] == 'broadcast'
    assert source['end'] <= init['start'] and init['end'] <= overlay['start'] and overlay['end'] <= store['start']
    write_masked_f32_copy(path, limit=0, fallback=fallback)
    all_masked = predict_ttir(path, **launch)
    assert all_masked['status'] == 'approximation', all_masked
    source, init, store = all_masked['events']
    assert init['costmodel']['packet']['key'] == broadcast['key']
    assert source['end'] <= init['start'] and init['end'] <= store['start']
    assert all_masked['data_transfer_bytes'] == {'GM_2_UB': 4, 'UB_2_GM': 16}


def test_all_masked_load_reuses_resident_other_without_concrete_values(tmp_path):
    path = tmp_path / 'all_masked.ttir'
    write_masked_f32_copy(path, limit=0)
    write_synthetic_calibration(tmp_path)
    result = predict_ttir(path, data_dir=tmp_path, grid=[1])
    assert result['status'] == 'approximation', result
    assert result['data_transfer_bytes'] == {'GM_2_UB': 16, 'UB_2_GM': 16}
    load, store = result['events']
    assert load['event_id'] in {p['event_id'] for p in store['predecessors'] if p['kind'] == 'raw'}


@pytest.mark.parametrize('limit', [0, 1])
def test_masked_load_shares_one_splat_across_stores(tmp_path, limit):
    path = tmp_path / 'shared_splat.ttir'
    write_masked_f32_copy(path, limit=limit, fallback='''%zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %two = arith.constant 2 : i32''', body='''scf.for %i = %zero to %two step %one : i32 {
            %p = tt.addptr %other, %i : !tt.ptr<f32>, i32
            %scalar = tt.load %p : !tt.ptr<f32>
            %fallback = tt.splat %scalar : f32 -> tensor<4xf32>
            %value = tt.load %xp, %mask, %fallback : tensor<4x!tt.ptr<f32>>
            tt.store %yp, %value : tensor<4x!tt.ptr<f32>>
            tt.store %xp, %value : tensor<4x!tt.ptr<f32>>
        }''')
    write_synthetic_calibration(tmp_path)
    launch = dict(data_dir=tmp_path, grid=[1], tensor_inputs={'other': [0.5, 1.5]})
    missing = predict_ttir(path, **launch)
    broadcast, = missing['missing'].values()
    assert broadcast['signature']['operation'] == 'tt.splat'
    write_synthetic_calibration(tmp_path, [broadcast])
    result = predict_ttir(path, **launch)
    assert result['status'] == 'approximation'
    assert result['data_transfer_bytes'] == {'GM_2_UB': 8 + 8 * limit, 'UB_2_GM': 64}
    events = sorted(result['events'], key=lambda event: event['event_id'])
    per_iteration = 4 + limit
    assert len(events) == 2 * per_iteration
    for iteration in (events[:per_iteration], events[per_iteration:]):
        source, splat, *overlay, first_store, second_store = iteration
        assert splat['op'] == 'broadcast' and splat['start'] >= source['end']
        assert source['event_id'] in {p['event_id'] for p in splat['predecessors'] if p['kind'] == 'raw'}
        producer = overlay[0] if limit else splat
        for store in (first_store, second_store):
            assert store['op'] == 'copy'
            assert producer['event_id'] in {p['event_id'] for p in store['predecessors'] if p['kind'] == 'raw'}
            assert store['start'] >= producer['end']


def test_all_masked_load_keeps_runtime_mask_and_branch_dependencies(tmp_path):
    path = tmp_path / 'runtime_mask.ttir'
    path.write_text('''module { tt.func public @copy(%x: !tt.ptr<f32>, %other: !tt.ptr<f32>,
        %y: !tt.ptr<f32>, %guard: !tt.ptr<i1>, %mask: !tt.ptr<i1>) {
        %g = tt.load %guard : !tt.ptr<i1>
        %m = tt.load %mask : !tt.ptr<i1>
        %fallback = tt.load %other : !tt.ptr<f32>
        scf.if %g {
            %value = tt.load %x, %m, %fallback : !tt.ptr<f32>
            tt.store %y, %value : !tt.ptr<f32>
        }
        tt.return
    }}''')
    write_synthetic_calibration(tmp_path)
    result = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs={'guard': [True], 'mask': [False]})
    assert result['data_transfer_bytes'] == {'GM_2_UB': 6, 'UB_2_GM': 4}
    guard, mask, fallback, store = result['events']
    assert {p['event_id'] for p in store['predecessors'] if p['kind'] == 'raw'} == {
        guard['event_id'], mask['event_id'], fallback['event_id']}


def test_missing_scalar_binding_identifies_loop_bound(tmp_path):
    path = tmp_path / 'loop.ttir'
    path.write_text('''module { tt.func public @loop(%batch_size: i32, %x: !tt.ptr<i32>, %y: !tt.ptr<i32>) {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        scf.for %i = %zero to %batch_size step %one : i32 {
            %v = tt.load %x : !tt.ptr<i32>
            tt.store %y, %v : !tt.ptr<i32>
        }
        tt.return
    }}''')
    write_synthetic_calibration(tmp_path)
    result = predict_ttir(path, data_dir=tmp_path, grid=[1])
    assert result['status'] == 'unsupported_structure' and '%batch_size' in result['reason']
    assert "'canonical_line': 4" in result['reason']
    bound = predict_ttir(path, data_dir=tmp_path, grid=[1], bindings={'batch_size': 4})
    assert bound['status'] == 'approximation'


def test_store_requires_a_resident_producer():
    text = '''module { tt.func public @store(%x: !tt.ptr<f32>, %v: tensor<64xf32>) {
      %r = tt.make_range {start=0 : i32, end=64 : i32} : tensor<64xi32>
      %base = tt.splat %x : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %p = tt.addptr %base, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      tt.store %p, %v : tensor<64x!tt.ptr<f32>>
      tt.return
    }}'''
    with pytest.raises(ValueError, match='resident COPY source'):
        lower(text, None)


@pytest.mark.parametrize('flag', [True, False])
def test_branch_and_yielded_value_wait_for_flag(tmp_path, flag):
    path = tmp_path / 'branch.ttir'
    path.write_text('''module { tt.func public @branch(%x: !tt.ptr<f32>, %flag: !tt.ptr<i1>, %y: !tt.ptr<f32>) {
      %d = tt.load %x : !tt.ptr<f32>
      %f = tt.load %flag : !tt.ptr<i1>
      %v = scf.if %f -> (f32) {
        tt.store %x, %d : !tt.ptr<f32>
        scf.yield %d : f32
      } else {
        scf.yield %d : f32
      }
      tt.store %y, %v : !tt.ptr<f32>
      tt.return
    }}''')
    write_synthetic_calibration(tmp_path)
    result = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs={'flag': [flag]})
    assert result['status'] == 'approximation'
    _, condition, *stores = result['events']
    assert len(stores) == (2 if flag else 1)
    for store in stores:
        assert condition['event_id'] in {p['event_id'] for p in store['predecessors'] if p['kind'] == 'raw'}
        assert store['start'] >= condition['end']


def test_guarded_fill_has_a_dependency_but_no_compute_operands(tmp_path):
    path = tmp_path / 'guarded_fill.ttir'
    path.write_text('''module { tt.func public @fill(%flag: !tt.ptr<i1>, %y: !tt.ptr<i32>) {
      %f = tt.load %flag : !tt.ptr<i1>
      scf.if %f {
        %v = arith.constant 7 : i32
        tt.store %y, %v : !tt.ptr<i32>
      }
      tt.return
    }}''')
    write_synthetic_calibration(tmp_path)
    launch = dict(data_dir=tmp_path, grid=[1], tensor_inputs={'flag': [True]})
    missing = predict_ttir(path, **launch)
    packet, = missing['missing'].values()
    assert packet['op'] == 'fill' and packet['inputs'] == []
    write_synthetic_calibration(tmp_path, [packet])
    condition, fill, store = predict_ttir(path, **launch)['events']
    assert condition['end'] <= fill['start'] and fill['end'] <= store['start']


@pytest.mark.parametrize('address', [
    '%q = tt.addptr %x, %one : !tt.ptr<i32>, i32\n%b = tt.bitcast %q : !tt.ptr<i32> -> !tt.ptr<i8>',
    '%q = tt.bitcast %x : !tt.ptr<i32> -> !tt.ptr<i8>\n%b = tt.addptr %q, %four : !tt.ptr<i8>, i32',
])
def test_pointer_cast_retains_byte_address(address):
    text = '''module { tt.func public @offset(%x: !tt.ptr<i32>) {
      %one = arith.constant 1 : i32
      %four = arith.constant 4 : i32
    ''' + address + '''
      %v = tt.load %b : !tt.ptr<i8>
      tt.store %b, %v : !tt.ptr<i8>
      tt.return
    }}'''
    load, store = lower(text, [1])
    for value in (load.inputs[0], store.outputs[0]):
        region = value.attrs['region']['attrs']
        assert (region['gm_allocation'], region['gm_byte_offset']) == ('x', 4)
