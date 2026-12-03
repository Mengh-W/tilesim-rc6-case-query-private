"""Address specialization must not eliminate integer data or its RAW edges."""
import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, CostModelSelection, CostModelSuite, resolve_backend
from core.common.entity import DType
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam
from tests.ut.core.backend.tile_op_costmodel.test_triton import write_synthetic_calibration
from tilesim import predict_ttir


def source(*, vector_index=False, store_index=False, nonlinear=False):
    index = '''
    %xp = tt.splat %x : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %xr = tt.addptr %xp, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %base = tt.load %xr : tensor<4x!tt.ptr<i32>>
''' if vector_index else '''
    %n = tt.load %x : !tt.ptr<i32>
    %base = tt.splat %n : i32 -> tensor<4xi32>
'''
    return '''module { tt.func public @test(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %z: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
''' + index + '''
    %off = arith.addi %base, %r : tensor<4xi32>
''' + ('    %square = arith.muli %off, %off : tensor<4xi32>\n' if nonlinear else '') + '''
    %yp = tt.splat %y : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptr = tt.addptr %yp, OFFSET : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %ptr : tensor<4x!tt.ptr<i32>>
    %one = arith.constant 1 : i32
    %ones = tt.splat %one : i32 -> tensor<4xi32>
    %result = arith.addi %v, %ones : tensor<4xi32>
    %zp = tt.splat %z : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %out = tt.addptr %zp, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %out, DATA : tensor<4x!tt.ptr<i32>>
    tt.return
}}'''.replace('OFFSET', '%square' if nonlinear else '%off').replace('DATA', '%off' if store_index else '%result')


TENSOR_INPUTS = {'x': [2, 2, 2, 2], 'y': list(range(64))}


def lower(text):
    backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579),
        costmodel=CostModelSelection(suite=CostModelSuite.TRITON)))
    module = build_mir_from_ttir(text, TTIRExtraParam(grid=[1], tensor_inputs=TENSOR_INPUTS), backend)
    return module.funcs[0].body[0].body[0].then_body


def test_scalar_base_plus_range_is_not_a_vector_add():
    ops = lower(source())
    assert [op.op for op in ops] == ['ts.copy', 'ts.copy', 'ts.adds', 'ts.copy']
    y, = ops[1].inputs
    assert y.origin_name == 'gm_y'
    assert y.attrs['region']['offsets'] == [0, 2]
    assert y.attrs['shape'] == [1, 4]
    z, = ops[-1].outputs
    assert z.origin_name == 'gm_z' and z.attrs['shape'] == [1, 4] and z.attrs['dtype'] is DType.INT32


@pytest.mark.parametrize('options', [dict(vector_index=True), dict(store_index=True), dict(nonlinear=True)])
def test_data_uses_and_non_affine_indices_retain_integer_compute(options):
    ops = lower(source(**options))
    assert any(op.op == 'ts.add' and op.outputs[0].attrs['dtype'] is DType.INT32 for op in ops)
    if options.get('nonlinear'):
        assert any(op.op == 'ts.mul' for op in ops)


def test_narrowing_runtime_address_is_not_assumed_affine():
    text = source().replace('    %yp =', '''
    %narrow = arith.trunci %off : tensor<4xi32> to tensor<4xi8>
    %wide = arith.extsi %narrow : tensor<4xi8> to tensor<4xi32>
    %yp =''').replace('tt.addptr %yp, %off', 'tt.addptr %yp, %wide')
    operations = [op.op for op in lower(text)]
    assert 'ts.add' in operations
    assert operations.count('ts.cast') == 2


@pytest.mark.parametrize('options', [dict(), dict(vector_index=True), dict(store_index=True)])
def test_address_reads_reach_shared_scheduler_without_extra_copy_bytes(tmp_path, options):
    text = source(**options)
    path = tmp_path/'address.ttir'
    path.write_text(text)
    # Supply the exact costs requested by the public prediction path.
    packets = {}
    while True:
        write_synthetic_calibration(tmp_path, packets.values())
        result = predict_ttir(path, data_dir=tmp_path, grid=[1], tensor_inputs=TENSOR_INPUTS)
        if result['status'] != 'missing_calibration':
            break
        assert result['missing'].keys() - packets.keys()
        packets.update(result['missing'])
    assert result['status'] == 'approximation', result
    events = result['events']
    # There is no data-value path from the x load to the y load. It must be an
    # explicit address dependency, even after the offset vector is folded.
    loads = [e for e in events if e['resource'] == 'aiv_mte2']
    assert len(loads) == 2
    address_load = loads[1]
    predecessors = {p['event_id'] for p in address_load['predecessors'] if p['kind'] == 'raw'}
    assert predecessors
    if not options:
        assert loads[0]['event_id'] in predecessors
        assert address_load['start'] >= loads[0]['end']
    by_id = {e['event_id']:e for e in events}
    for e in events:
        for pred in e['predecessors']:
            if pred['kind'] == 'raw':
                assert e['start'] >= by_id[pred['event_id']]['end']
    assert sum(e['data_transfer']['GM_2_UB'] for e in loads) == (32 if options.get('vector_index') else 20)
