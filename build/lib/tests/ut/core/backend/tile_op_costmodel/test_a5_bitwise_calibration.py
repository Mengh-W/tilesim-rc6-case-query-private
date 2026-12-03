"""Regressions from compiled 950PR_9579 And/Or/Not count kernels."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import vfsimulator

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import (
    reset_tile_op_cache, tile_op_dispatch, tile_op_dispatch_cce,
)
from core.backend.vf_costmodel.vf_program import predict_vf_latency, vf_ir_to_vfsim_program
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def make_op(api="And", dtype=DType.INT16, count=129):
    inputs = [TileEntity("a", dtype, MemLoc.UB, [1, 4096 // dtype.size])]
    if api != "Not":
        inputs.append(TileEntity("b", dtype, MemLoc.UB, [1, 4096 // dtype.size], start_addr=4096))
    reset_tile_op_cache()
    return TileOpEntity("bitwise", getattr(TileOpCode, "BITWISE_" + api.upper()), inputs,
                        [TileEntity("out", dtype, MemLoc.UB, [1, 4096 // dtype.size], start_addr=8192)],
                        TileOpContext(load_arc_config("950PR_9599"), 1, False, False),
                        attrs={"overload": "count", "count": count})


@pytest.mark.parametrize("api", ["And", "Or", "Not"])
@pytest.mark.parametrize("dtype", [DType.INT16, DType.INT32])
@pytest.mark.parametrize("geometry", ["one", "vector", "tail", "multi"])
def test_compiled_count_loop_memory_and_dependencies(api, dtype, geometry):
    lanes = 256 // dtype.size
    count = {"one": 1, "vector": lanes, "tail": lanes + 1, "multi": 4 * lanes}[geometry]
    op = make_op(api, dtype, count)
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=0)
    assert result.cycles == 0 and len(result.cce_list) == 1
    seg = result.cce_list[0].vf_entity
    assert seg is not None  # Old arithmetic proxy had no VF or memory operands.
    loop, = seg.body
    assert loop.count == (count + lanes - 1) // lanes
    assert seg.attrs["tail_elements"] == count % lanes
    mask, *loads, compute, store = loop.body
    assert [x.name for x in loads] == (["VLDS"] if api == "Not" else ["VLDS", "VLDS"])
    assert mask.attrs["source_op"] == f"PLT_B{dtype.size * 8}"
    assert mask.src[0] == mask.dst[1]
    assert seg.attrs["scalar_value_" + mask.src[0]] == count
    assert (compute.attrs.get("source_op") or compute.name) == "V" + api.upper()
    assert compute.src[:-1] == [x.dst[0] for x in loads]
    assert compute.src[-1] == mask.dst[0] == store.src[-1]
    assert store.src[0] == compute.dst[0] and store.name == "VSTS"
    assert len(set(x.dst[0] for x in loads)) == len(loads)
    memory_ids = [x.src[0] for x in loads] + store.dst
    assert {seg.values[x].storage_object_id for x in memory_ids} == ({"a", "out"} if api == "Not" else {"a", "b", "out"})
    for value in [seg.values[x] for x in memory_ids]:
        assert value.offsets == (f"{loop.name} * {lanes}",)
        assert value.shape == (lanes,) and value.storage_shape == (4096 // dtype.size,)
    program = vf_ir_to_vfsim_program(seg)
    assert all(x.form == f"b{dtype.size * 8}" for x in program.body[0].body)
    assert all(v.dtype == dtype.desc.lower() for v in program.values.values() if v.storage.value == "UB")


@pytest.mark.parametrize("api", ["And", "Or", "Not"])
@pytest.mark.parametrize("dtype", [DType.INT16, DType.INT32])
def test_complete_api_does_not_return_proxy_or_execute_missing_producer(api, dtype):
    with patch.object(vfsimulator, "predict_from_program", side_effect=AssertionError("incomplete program executed")):
        with pytest.raises(NotImplementedError, match="arithmetic profile proxy removed"):
            tile_op_dispatch(make_op(api, dtype), TileOpType.ASCEND_C_API, version=0)


@pytest.mark.parametrize("dtype", [DType.INT16, DType.INT32])
def test_and_diagnostic_submits_bit_forms_without_numeric_cast(dtype, tmp_path):
    op = make_op("And", dtype, 256 // dtype.size + 1)
    seg = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=0).cce_list[0].vf_entity
    # Deliberately incomplete diagnostic: PLT remains a placeholder. This test
    # checks adapter compatibility and actual VAND submission, not API cycles.
    original = vfsimulator.predict_from_program
    captured = []
    def trace(program, **kwargs):
        captured.append(program)
        return original(program, **kwargs)
    with patch.object(vfsimulator, "predict_from_program", trace):
        result = predict_vf_latency(seg, op.context.arc_config, out_dir=tmp_path)
    assert result.cycles > 0 and len(captured) == 1
    assert [x.op for x in captured[0].body[0].body] == ["VLDS", "VLDS", "VAND", "VSTS"]


@pytest.mark.parametrize("api", ["And", "Or", "Not"])
def test_unclosed_dtype_and_mask_overload_do_not_fall_back(api):
    with pytest.raises(NotImplementedError, match="does not support"):
        tile_op_dispatch_cce(make_op(api, DType.INT64), TileOpType.ASCEND_C_API, version=0)
    op = make_op(api)
    with pytest.raises(NotImplementedError):
        tile_op_dispatch_cce(replace(op, attrs={"overload": "mask"}), TileOpType.ASCEND_C_API, version=0)


def test_implicit_broadcast_is_not_treated_as_contiguous_source():
    op = make_op()
    op = replace(op, i_operand=[TileEntity("a", DType.INT16, MemLoc.UB, [1, 1]), op.i_operand[1]])
    with pytest.raises(ValueError, match="broadcasting is not supported"):
        tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=0)


def test_zero_count_has_no_data_loop_but_not_a_hardware_zero_cost_claim():
    op = make_op(count=0)
    assert not tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=0).cce_list
    with pytest.raises(NotImplementedError):
        tile_op_dispatch(op, TileOpType.ASCEND_C_API, version=0)
