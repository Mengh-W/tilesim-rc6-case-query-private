import math
from types import SimpleNamespace

import pytest

from core.backend.tile_op_costmodel.plain_ops.vec_overhead import estimate_tiles_per_core
from core.backend.tile_op_costmodel.entity import (
    TileEntity,
    TileOpContext,
    TileOpEntity,
)
from core.backend.tile_op_costmodel.tile_op_registry import reset_tile_op_cache, tile_op_dispatch
from core.common.entity import CycleType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


class _ArcConfig:
    spec_name = "tile-overhead-test"
    clock_freq = 1000
    aiv_clock_freq = 1000
    bw_coeff = 1.0
    local_mem = {MemLoc.UB: 192 * 1024}
    vec_config = SimpleNamespace(
        vec_size_single_repeat={dtype: 256 for dtype in DType}
    )

    class _Perf:
        @staticmethod
        def predict_vector(req):
            if req.cycle_type == CycleType.COMPLETION_CYCLES:
                return SimpleNamespace(cycles=11 + 2 * req.repeat)
            base = {
                CycleType.COMPUTING_CYCLES: 2,
                CycleType.HEAD_CYCLES: 7,
            }[req.cycle_type]
            return SimpleNamespace(cycles=base * getattr(req, "repeat", 1))

    performance = _Perf()


def _tensor(name, shape, dtype):
    return TileEntity(
        magic=name,
        data_type_str=dtype,
        buffer_type=MemLoc.GM,
        shape=list(shape),
    )


def _op(opcode, shape, input_dtype=DType.FP32, output_dtype=DType.FP32,
        output_shape=None, core_num=5, barrier=True, include_head=True):
    return TileOpEntity(
        magic=opcode.name,
        opcode=opcode,
        i_operand=[_tensor("input", shape, input_dtype)],
        o_operand=[_tensor("output", output_shape or shape, output_dtype)],
        context=TileOpContext(
            arc_config=_ArcConfig(),
            core_num=core_num,
            barrier=barrier,
            enable_small_pkt_bw=False,
            include_head=include_head,
        ),
    )


def setup_function():
    reset_tile_op_cache()


def test_tile_count_uses_half_ub_and_busiest_core():
    one_tile_per_core_elements = (5 * 96 * 1024) // DType.FP32.size
    op = _op(TileOpCode.ADD, (one_tile_per_core_elements + 1,))

    assert estimate_tiles_per_core(op) == 2


def test_cast_uses_larger_fp32_operand_for_tile_count():
    one_tile_per_core_elements = (5 * 96 * 1024) // DType.FP32.size
    op = _op(
        TileOpCode.CAST,
        (one_tile_per_core_elements + 1,),
        input_dtype=DType.FP16,
        output_dtype=DType.FP32,
    )

    assert estimate_tiles_per_core(op) == 2


def test_axis_aware_softmax_stages_share_tile_count():
    elements = (5 * 96 * 1024) // DType.FP32.size + 1
    full_shape = (elements, 9, 1)
    stat_shape = (1, 9, 1)
    stages = [
        _op(TileOpCode.CAST, full_shape, DType.FP16, DType.FP32),
        _op(TileOpCode.REDUCE_MAX, full_shape, output_shape=stat_shape),
        _op(TileOpCode.BROADCAST, stat_shape, output_shape=full_shape),
        _op(TileOpCode.SUB, full_shape),
        _op(TileOpCode.EXP, full_shape),
        _op(TileOpCode.REDUCE_SUM, full_shape, output_shape=stat_shape),
        _op(TileOpCode.BROADCAST, stat_shape, output_shape=full_shape),
        _op(TileOpCode.DIV, full_shape),
        _op(TileOpCode.CAST, full_shape, DType.FP32, DType.FP16),
    ]

    assert len({estimate_tiles_per_core(stage) for stage in stages}) == 1


def test_tile_count_is_one_at_exact_half_ub_boundary():
    one_tile_per_core_elements = (5 * 96 * 1024) // DType.FP32.size
    op = _op(TileOpCode.ADD, (one_tile_per_core_elements,))

    assert estimate_tiles_per_core(op) == 1


def test_include_head_is_part_of_context_identity():
    with_head = _op(TileOpCode.ADD, (256,))
    without_head = _op(TileOpCode.ADD, (256,), include_head=False)

    assert with_head.context != without_head.context
    assert hash(with_head.context) != hash(without_head.context)


def test_simple_vec_head_is_once_per_core_and_interval_is_per_tile():
    elements = (5 * 96 * 1024) // DType.FP32.size + 1
    op = _op(TileOpCode.ADD, (elements,))
    result = tile_op_dispatch(op, TileOpType.PLAIN)

    repeats = math.ceil(elements * DType.FP32.size / 256)
    expected_cycles = repeats * 2 + 2 * 5 * 11 + 5 * 7
    assert result.cycles == expected_cycles


def test_reduce_head_is_not_multiplied_by_tile_count():
    elements = (5 * 96 * 1024) // DType.FP32.size + 1
    with_overhead = _op(TileOpCode.REDUCE_SUM, (elements,))
    without_overhead = _op(
        TileOpCode.REDUCE_SUM,
        (elements,),
        barrier=False,
        include_head=False,
    )

    overhead_cycles = (
        tile_op_dispatch(with_overhead, TileOpType.PLAIN).cycles
        - tile_op_dispatch(without_overhead, TileOpType.PLAIN).cycles
    )
    assert overhead_cycles == 2 * 5 * 11 + 5 * 7


@pytest.mark.parametrize(
    "opcode",
    [
        TileOpCode.RANGE,
        TileOpCode.RANDOM_UNIFORM,
        TileOpCode.BITSORT,
        TileOpCode.VEC_DUP,
        TileOpCode.ROUND,
        TileOpCode.CUMSUM,
        TileOpCode.POW,
    ],
)
def test_dedicated_vec_handlers_use_shared_tile_overhead(opcode):
    elements = (5 * 96 * 1024) // DType.FP32.size + 1
    with_overhead = _op(opcode, (elements,))
    without_overhead = _op(opcode, (elements,), barrier=False, include_head=False)

    overhead_cycles = (
        tile_op_dispatch(with_overhead, TileOpType.PLAIN).cycles
        - tile_op_dispatch(without_overhead, TileOpType.PLAIN).cycles
    )
    assert overhead_cycles == 2 * 5 * 11 + 5 * 7
