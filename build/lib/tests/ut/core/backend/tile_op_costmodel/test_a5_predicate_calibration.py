"""Regressions grounded in the FP16/FP32 dav-c310 predicate compiler audit."""
import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def _ub(name, dtype, n):
    return TileEntity(name, dtype, MemLoc.UB, [n])


def _context():
    return TileOpContext(load_arc_config("950PR_9599"), 1, False, False)


@pytest.mark.parametrize("opcode,nloads", [(TileOpCode.COMPARE, 2), (TileOpCode.COMPARE_SCALAR, 1)])
@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
@pytest.mark.parametrize("overload", ["count", "mask"])
def test_count_compare_uses_unmasked_contiguous_load_without_changing_level0(opcode, nloads, dtype, overload):
    lanes = 256 // dtype.size
    count = 4 * lanes
    inputs = [_ub("src" + str(i), dtype, count) for i in range(nloads)]
    attrs = {"overload": overload, "count": count, "repeat_time": 4,
             "mask": lanes, "scalar": .5, "compare_mode": "GT"}
    op = TileOpEntity("predicate_load_audit", opcode, inputs,
                      [_ub("dst", DType.UINT8, count // 8)], _context(), attrs=attrs)
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1).cce_list[0].vf_entity
    loop = next(node for node in segment.body if hasattr(node, "body"))
    loads = [node for node in loop.body if node.attrs.get("source_api") == "Reg::LoadAlign"]
    assert loop.count == 4
    assert len(loads) == nloads
    for load in loads:
        assert load.name == "VLDS"
        assert load.attrs["load_dist"] == "DIST_NORM"
        # Addressing advances a complete 256-byte vector in both tested dtypes.
        assert load.attrs["post_update_stride"] * dtype.size == 256
        assert segment.values[load.src[0]].storage.value == "UB"
        assert len(load.src) == (1 if overload == "count" else 2)
        assert load.attrs["data_copy_mode"] == (None if overload == "count" else "DATA_BLOCK_COPY")
        assert load.attrs["block_stride"] == (None if overload == "count" else 1)
    compare = next(node for node in loop.body if node.attrs.get("source_api") in {"Reg::Compare", "Reg::CompareScalar"})
    assert all(load.dst[0] in compare.src for load in loads)


@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
def test_bytes_mask_initial_unmasked_broadcast_uses_supported_vbr(dtype):
    n = 256 // dtype.size
    op = TileOpEntity("byte_mask_broadcast_audit", TileOpCode.SELECT_WITH_BYTES_MASK,
                      [_ub("src", dtype, n), _ub("mask", DType.UINT8, n), _ub("workspace", DType.UINT8, 4096)],
                      [_ub("dst", dtype, n)], _context(),
                      attrs={"scalar": .5, "scalar_side": "src1", "first_axis": 1,
                             "src_last_axis": n, "mask_last_axis": n})
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1).cce_list[0].vf_entity
    broadcast = segment.body[0]
    assert broadcast.name == "VBR"
    assert broadcast.attrs["source_op"] == "VBR"
    assert broadcast.attrs["mask_merge_mode"] == "IMPLICIT_ALL"
    assert len(broadcast.src) == len(broadcast.dst) == 1
    select = next(node for node in next(n for n in segment.body[1].body if hasattr(n, "body")).body if node.name == "VSEL")
    assert broadcast.dst[0] in select.src


@pytest.mark.parametrize("opcode,nloads", [(TileOpCode.COMPARE, 2), (TileOpCode.COMPARE_SCALAR, 1)])
@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
@pytest.mark.parametrize("rank", [1, 2])
def test_compare_count_submits_loop_bound_canonical_memory_addresses(opcode, nloads, dtype, rank):
    from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program
    from vfsimulator.api.tilesim.adapter import program_to_canonical
    from vfsimulator.core.execution.prepare import CoreLoweringPass

    lanes = 256 // dtype.size
    count = 4 * lanes
    inputs = [TileEntity("source" + str(i), dtype, MemLoc.UB,
                         [count] if rank == 1 else [1, count]) for i in range(nloads)]
    op = TileOpEntity("predicate_address_audit", opcode, inputs,
                      [_ub("dst", DType.UINT8, count // 8)], _context(),
                      attrs={"overload": "count", "count": count,
                             "scalar": .5, "compare_mode": "GT"})
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1).cce_list[0].vf_entity
    # Follow the same typed-program and canonical adapters used by real predict.
    program = vf_ir_to_vfsim_program(segment)
    canonical = program_to_canonical(program)
    loop = canonical.context[0]
    assert loop.count == 4
    variable = loop.induction.variable_id
    assert variable == ("CompareImpl_repeat" if nloads == 2 else "CompareScalarImpl_repeat")
    payload = CoreLoweringPass().lower(canonical)
    loads = [node for node in payload["program"][0]["body"] if node.get("op") == "VLDS"]
    assert len(loads) == nloads
    for i, load in enumerate(loads):
        access, = load["memory_accesses"]
        assert access["base_object_id"] == inputs[i].magic
        assert access["access_kind"] == "read"
        offset = access["offset"]
        assert offset["terms"] == [{"variable_id": variable, "coefficient": lanes}]
        # Evaluate canonical memory access under the real loop induction values.
        positions = [offset["constant"] + sum(term["coefficient"] * iteration
                     for term in offset["terms"]) for iteration in range(loop.count)]
        assert positions == [0, lanes, 2 * lanes, 3 * lanes]
        assert [position * dtype.size for position in positions] == [0, 256, 512, 768]
        assert program.values[segment.body[0].body[1+i].src[0]].offsets


@pytest.mark.parametrize('opcode,nloads', [(TileOpCode.COMPARE, 2), (TileOpCode.COMPARE_SCALAR, 1)])
@pytest.mark.parametrize('dtype', [DType.FP16, DType.FP32])
def test_compare_executes_predicate_update_compute_and_packed_store(opcode, nloads, dtype, tmp_path):
    import json
    from vfsimulator import predict_from_program
    from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program
    lanes = 256 // dtype.size
    op = TileOpEntity('complete_compare', opcode,
        [_ub(f'x{i}', dtype, 2 * lanes) for i in range(nloads)],
        [_ub('out', DType.UINT8, lanes // 4)], _context(),
        attrs={'overload': 'count', 'count': 2 * lanes, 'scalar': 0.5, 'compare_mode': 'GT'})
    entity = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1).cce_list[0].vf_entity
    program = vf_ir_to_vfsim_program(entity)
    result = predict_from_program(program, out_dir=tmp_path)
    assert result['cycles'] > 0
    rows = [json.loads(line) for line in (tmp_path / 'start_by_cycle.json').read_text().splitlines()]
    ops = [row['op'] for row in rows]
    assert ops.count('PLT') == ops.count('PSTU') == 2
    assert ops.count('VCMP_GT' if nloads == 2 else 'VCMPS_GT') == 2
    assert ops.count('VSTAS') == 1
    assert not any(n.op == 'VPLACEHOLDER' for n in program.body[0].body)

    from vfsimulator.api.tilesim.adapter import program_to_canonical
    from vfsimulator.core.execution.prepare import CoreLoweringPass
    canonical = program_to_canonical(program)
    payload = CoreLoweringPass().lower(canonical)
    store = next(n for n in payload['program'][0]['body'] if n.get('op') == 'PSTU')
    access, = store['memory_accesses']
    delta = 16 if dtype is DType.FP16 else 8
    assert access['offset']['terms'] == [
        {'variable_id': canonical.context[0].induction.variable_id, 'coefficient': delta // dtype.size}]
    assert access['span'] * dtype.size == delta
