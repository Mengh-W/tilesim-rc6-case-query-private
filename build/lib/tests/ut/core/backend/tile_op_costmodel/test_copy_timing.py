"""Ascend C transfers share COPY timing without losing their physical extent."""

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("910B1")


@pytest.mark.parametrize("core_count", [1, 24])
@pytest.mark.parametrize("rows", [16, 256])
@pytest.mark.parametrize("opcode,src_mem,dst_mem", [
    (TileOpCode.DATA_COPY, MemLoc.GM, MemLoc.UB),
    (TileOpCode.DATA_COPY, MemLoc.UB, MemLoc.GM),
    (TileOpCode.DATA_COPY, MemLoc.GM, MemLoc.L1),
    (TileOpCode.DATA_COPY, MemLoc.UB, MemLoc.UB),
    (TileOpCode.DATA_COPY_PAD, MemLoc.GM, MemLoc.UB),
    (TileOpCode.LOAD_DATA, MemLoc.L1, MemLoc.L0A),
    (TileOpCode.LOAD_DATA, MemLoc.L1, MemLoc.L0B),
    (TileOpCode.FIXPIPE, MemLoc.L0C, MemLoc.GM),
    (TileOpCode.FIXPIPE, MemLoc.L0C, MemLoc.L1),
])
def test_api_transfer_matches_plain_copy(arc, core_count, rows, opcode, src_mem, dst_mem):
    context = TileOpContext(arc, core_num=core_count, barrier=False, enable_small_pkt_bw=False)
    src = TileEntity("src", DType.FP32 if opcode is TileOpCode.FIXPIPE else DType.FP16,
                     src_mem, [rows, 16])
    dst = TileEntity("dst", DType.FP16, dst_mem, [rows, 16])
    attrs = {"repeat_time": rows // 16} if opcode is TileOpCode.LOAD_DATA else {}
    if opcode is TileOpCode.FIXPIPE:
        attrs = {"n_size": 16, "m_size": rows, "src_stride": rows, "dst_stride": rows,
                 "quant_pre": "F322F16", "format": "NZ"}
    api = TileOpEntity("api", opcode, [src], [dst], context, attrs=attrs)
    copy = TileOpEntity("copy", TileOpCode.COPY, [src], [dst], context)
    expected = tile_op_dispatch(copy, TileOpType.PLAIN)
    actual = tile_op_dispatch(api, TileOpType.ASCEND_C_API)
    assert actual.latency == pytest.approx(expected.latency)
    assert actual.cycles == pytest.approx(expected.cycles)
    assert actual.data_transfer == expected.data_transfer == {(src_mem, dst_mem): rows * 32}
    assert actual.cce_list  # The API still lowers to its original instructions.


@pytest.mark.parametrize("dst_mem", [MemLoc.UB, MemLoc.L1])
@pytest.mark.parametrize("hit_probability", [0.0, 0.3, 1.0])
def test_api_copy_preserves_per_transfer_l2_probability(arc, dst_mem, hit_probability):
    context = TileOpContext(arc, core_num=24, barrier=False, enable_small_pkt_bw=False,
                            l2_probabilities=(hit_probability,))
    src = TileEntity("src", DType.FP16, MemLoc.GM, [128, 64])
    dst = TileEntity("dst", DType.FP16, dst_mem, [128, 64])
    attrs = {"overload": "nd2nz", "n_value": 128, "d_value": 64} if dst_mem is MemLoc.L1 else {}
    api = TileOpEntity("api", TileOpCode.DATA_COPY, [src], [dst], context, attrs=attrs)
    copy = TileOpEntity("copy", TileOpCode.COPY, [src], [dst], context)
    expected = tile_op_dispatch(copy, TileOpType.PLAIN)
    actual = tile_op_dispatch(api, TileOpType.ASCEND_C_API)
    assert actual.latency == pytest.approx(expected.latency)
    assert actual.data_transfer == expected.data_transfer


def test_data_copy_pad_prices_transferred_bytes_not_padded_allocation(arc):
    context = TileOpContext(arc, core_num=24, barrier=False, enable_small_pkt_bw=False)
    src = TileEntity("src", DType.FP16, MemLoc.GM, [16, 15])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [16, 16])
    api = TileOpEntity("pad", TileOpCode.DATA_COPY_PAD, [src], [dst], context,
                       attrs={"block_count": 16, "block_len": 30, "is_pad": True, "right_padding": 1})
    extent = TileEntity("extent", DType.FP16, MemLoc.UB, [16, 15])
    copy = TileOpEntity("copy", TileOpCode.COPY, [src], [extent], context)
    expected = tile_op_dispatch(copy, TileOpType.PLAIN)
    actual = tile_op_dispatch(api, TileOpType.ASCEND_C_API)
    assert actual.latency == pytest.approx(expected.latency)
    assert actual.data_transfer == {(MemLoc.GM, MemLoc.UB): 480}


@pytest.mark.parametrize('destination', [MemLoc.GM, MemLoc.UB])
@pytest.mark.parametrize('cores', [1, 28])
def test_plain_fixpipe_core_count_depends_on_memory_endpoints(destination, cores):
    from core.arch.performance import BandwidthRequest
    from core.common.entity import CoreType
    arch = load_arc_config('950PR_9579')
    context = TileOpContext(arch, core_num=cores, barrier=False, enable_small_pkt_bw=False, collect_l2_transfers=True)
    src = TileEntity('src', DType.FP16, MemLoc.L0C, [128,128])
    dst = TileEntity('dst', DType.FP16, destination, [128,128])
    actual = tile_op_dispatch(TileOpEntity('fix',TileOpCode.FIXPIPE,[src],[dst],context),TileOpType.PLAIN)
    count = cores if destination is MemLoc.GM else 1
    prediction = arch.performance.predict_bandwidth(BandwidthRequest(
        burst=128,burst_len=256,src_mem=MemLoc.L0C,dst_mem=destination,
        core_type=CoreType.AIC,core_count=count))
    assert actual.latency == pytest.approx(prediction.latency)
    assert actual.data_transfer == {(MemLoc.L0C,destination):32768}
    if destination is MemLoc.GM:
        assert actual.metadata['transfer_instructions'][0]['core_count'] == cores
