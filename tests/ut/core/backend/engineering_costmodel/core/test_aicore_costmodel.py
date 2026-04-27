import math
from types import SimpleNamespace

import pytest

from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.vector_op import VectorBasicOp
from core.common.entity import Cube, CycleType, DType, MemLoc, TensorData, VecOpType


class DummyArcConfig:
    def __init__(self):
        self.clock_freq = 2.0
        self.cube_config = SimpleNamespace(
            cube_throughput={DType.BF16: (16, 16, 16)},
            cube_repeat_cycles={DType.BF16: 8.0},
        )
        self.vec_config = SimpleNamespace(vec_size_single_repeat={DType.BF16: 256.0})
        self._bw = {
            (MemLoc.L1, MemLoc.L0A): 200.0,
            (MemLoc.L1, MemLoc.L0B): 100.0,
            (MemLoc.L0C, MemLoc.GM): 50.0,
            (MemLoc.GM, MemLoc.L1): 40.0,
            (MemLoc.GM, MemLoc.L0B): 20.0,
            (MemLoc.L2, MemLoc.L1): 80.0,
            (MemLoc.GM, MemLoc.UB): 25.0,
            (MemLoc.L2, MemLoc.UB): 100.0,
            (MemLoc.UB, MemLoc.GM): 20.0,
            (MemLoc.UB, MemLoc.L2): 50.0,
            (MemLoc.UB, MemLoc.SHM): 10.0,
        }

    def lookup_bw(self, src_mem, dst_mem, core_num=-1):
        return self._bw[(src_mem, dst_mem)], False

    def lookup_vec_cycle(self, _op_type, _dtype, cycle_type):
        if cycle_type == CycleType.HEAD_CYCLES:
            return 5
        if cycle_type == CycleType.COMPUTING_CYCLES:
            return 2
        if cycle_type == CycleType.INTERVAL_CYCLES:
            return 3
        raise AssertionError("unexpected cycle type")


def _make_tile(size, op_name="MatMul", input_bias=0, l1_hit=0, l2_hit=0.0):
    return SimpleNamespace(
        size=size,
        precision=DType.BF16,
        op_name=op_name,
        input_bias=input_bias,
        l1_hit=l1_hit,
        l2_hit=l2_hit,
    )


def test_time_mte1_respects_conv2d_bias_shortcut():
    model = AICoreCostModel(DummyArcConfig())
    cube = Cube(8, 16, 4, DType.BF16)

    t_no_bias = model.time_mte1(cube, _make_tile(1, op_name="MatMul", input_bias=0))
    t_bias = model.time_mte1(cube, _make_tile(1, op_name="Conv2D", input_bias=1))

    assert math.isclose(t_no_bias, 2.562, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(t_bias, 1.281, rel_tol=0, abs_tol=1e-9)


def test_time_cube_computes_repeat_and_rejects_unknown_precision():
    model = AICoreCostModel(DummyArcConfig())
    cube = Cube(8, 16, 4, DType.BF16)
    assert math.isclose(model.time_cube(cube), 4.0, rel_tol=0, abs_tol=1e-9)

    with pytest.raises(ValueError, match="not right precision type"):
        model.time_cube(Cube(8, 16, 4, DType.FP16))


def test_time_fixpipe_switch_and_formula():
    model = AICoreCostModel(DummyArcConfig(), fixpipe_calculate=1)
    assert math.isclose(model.time_fixpipe(8, 4, DType.BF16, core_num=1), 1.294, rel_tol=0, abs_tol=1e-9)

    disabled = AICoreCostModel(DummyArcConfig(), fixpipe_calculate=0)
    assert disabled.time_fixpipe(8, 4, DType.BF16, core_num=1) == 0


def test_time_mte2_aic_handles_l1_and_l2_hit_mix():
    model = AICoreCostModel(DummyArcConfig())

    assert model.time_mte2_aic(_make_tile(32, l1_hit=1), core_num=1) == 0

    tile = _make_tile(32, l1_hit=0, l2_hit=0.25)
    got = model.time_mte2_aic(tile, core_num=1)
    miss = 14e-3 + 64 / 40
    hit = 3e-3 + 64 / 80
    expected = hit * 0.25 + miss * 0.75
    assert math.isclose(got, expected, rel_tol=0, abs_tol=1e-9)


def test_time_mte2_aiv_small_pack_penalty_and_hit_rate():
    model = AICoreCostModel(DummyArcConfig())
    data_volumes = [50.0, 100.0]

    no_small_pack = model.time_mte2_aiv(data_volumes, hit_rate=0.2, core_num=1, small_pack=False)
    expected = sum((dv / 100) * 0.2 + (dv / 25) * 0.8 for dv in data_volumes)
    assert math.isclose(no_small_pack, expected, rel_tol=0, abs_tol=1e-9)

    with_small_pack = model.time_mte2_aiv(data_volumes, hit_rate=0.2, core_num=1, small_pack=True)
    assert with_small_pack > no_small_pack


def test_time_mte3_and_time_mte3_load():
    model = AICoreCostModel(DummyArcConfig())
    data_volumes = [40.0, 60.0]

    t = model.time_mte3(data_volumes, hit_rate=0.5, core_num=1, small_pack=False)
    expected = 0
    for dv in data_volumes:
        miss = 1e-3 + dv / 20
        hit = 141e-3 + dv / 50
        expected += hit * 0.5 + miss * 0.5
    assert math.isclose(t, expected, rel_tol=0, abs_tol=1e-9)

    t_load = model.time_mte3_load(data_volumes)
    assert math.isclose(t_load, (40 / 10 + 50) + (60 / 10 + 50), rel_tol=0, abs_tol=1e-9)


def test_time_vec_handles_empty_and_cycle_aggregation():
    model = AICoreCostModel(DummyArcConfig())
    assert model.time_vec([], {}) == (0, 0)

    x = TensorData("x", DType.BF16, [1], MemLoc.UB)
    y = TensorData("y", DType.BF16, [1], MemLoc.UB)
    z = TensorData("z", DType.BF16, [1], MemLoc.UB)
    w = TensorData("w", DType.BF16, [1], MemLoc.UB)

    op1 = VectorBasicOp(VecOpType.VADD, [x, y], [z], pipe_barrier=True)
    op2 = VectorBasicOp(VecOpType.VADD, [z, y], [w], pipe_barrier=False)

    element_cnt_map = {op1.id: 256, op2.id: 100}
    time_us, total_cycles = model.time_vec([op1, op2], element_cnt_map)

    assert total_cycles == 14  # head(5) + op1(2*2 + 3) + op2(2*1)
    assert math.isclose(time_us, 7.0, rel_tol=0, abs_tol=1e-9)
