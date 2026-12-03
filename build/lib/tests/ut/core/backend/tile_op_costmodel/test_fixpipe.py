# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Tests for the dav_c220/A2A3 Fixpipe TileOp costmodel."""

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.arch.loader import load_arc_config
from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.backend_config import (
    BackendConfig,
    CostModelSelection,
    CostModelSuite,
    EvalConfig,
    resolve_backend,
)
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CcePipe, VInst
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, ResourceId


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("910B3")


def _fixpipe_op(
    arc,
    *,
    dst_mem=MemLoc.GM,
    n_size=128,
    m_size=16,
    quant_pre="NoQuant",
    fmt="NZ",
    workspace=False,
    src_dtype=DType.FP32,
    dst_dtype=DType.FP16,
    **extra_attrs,
):
    src = TileEntity("src", src_dtype, MemLoc.L0C, [m_size, n_size])
    inputs = [src]
    if workspace:
        inputs.append(TileEntity("workspace", DType.UINT64, MemLoc.L1, [n_size]))
    dst = TileEntity("dst", dst_dtype, dst_mem, [m_size, n_size])
    context = TileOpContext(arc, core_num=1, barrier=False, enable_small_pkt_bw=False)
    attrs = {
        "format": fmt,
        "n_size": n_size,
        "m_size": m_size,
        "src_stride": m_size,
        "dst_stride": m_size,
        "quant_pre": quant_pre,
        **extra_attrs,
    }
    return TileOpEntity("fixpipe", TileOpCode.FIXPIPE, inputs, [dst], context, attrs=attrs)


def _insts(tile_op):
    result = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)
    return result, [item.inst for item in result.cce_list]


def test_fixpipe_public_attrs_select_gm_and_preserve_src_dst_dtype(arc):
    result, insts = _insts(_fixpipe_op(arc))

    assert insts == [VInst.PIPE_BARRIER, VInst.COPY_MTX_CC_TO_GM]
    copy = result.cce_list[-1]
    assert copy.dtype is DType.FP16
    assert copy.args["src_dtype"] is DType.FP32
    assert copy.args["cal_n"] == 128
    assert copy.args["m_size"] == 16
    assert copy.args["src_mem"] is MemLoc.L0C
    assert copy.args["dst_mem"] is MemLoc.GM


def test_fixpipe_l0c_to_l1_uses_output_mem_location(arc):
    result, insts = _insts(_fixpipe_op(arc, dst_mem=MemLoc.L1))

    assert insts == [VInst.COPY_MTX_CC_TO_CBUF]
    assert result.cce_list[0].args["dst_mem"] is MemLoc.L1


def test_fixpipe_scalar_quant_matches_source_order(arc):
    _, insts = _insts(
        _fixpipe_op(arc, quant_pre="DEQF16", deq_scalar=2.0)
    )

    assert insts == [
        VInst.SET_QUANT_PRE,
        VInst.PIPE_BARRIER,
        VInst.COPY_MTX_CC_TO_GM,
    ]


def test_fixpipe_vector_quant_l1_matches_source_order_and_uint64_size(arc):
    result, insts = _insts(
        _fixpipe_op(
            arc,
            dst_mem=MemLoc.L1,
            quant_pre="VDEQF16",
            workspace=True,
        )
    )

    assert insts == [
        VInst.COPY_CBUF_TO_FBUF,
        VInst.SET_FPC,
        VInst.PIPE_BARRIER,
        VInst.COPY_MTX_CC_TO_CBUF,
    ]
    assert result.cce_list[0].dtype is DType.UINT64
    assert result.cce_list[0].args["bytes"] == 1024
    assert result.cce_list[2].args["cce_args"] == [CcePipe.PIPE_FIX.value]


def test_fixpipe_vector_quant_gm_emits_tail_chunks(arc):
    _, insts = _insts(
        _fixpipe_op(
            arc,
            n_size=400,
            quant_pre="VDEQF16",
            workspace=True,
        )
    )

    body = [
        VInst.COPY_CBUF_TO_FBUF,
        VInst.SET_FPC,
        VInst.PIPE_BARRIER,
        VInst.COPY_MTX_CC_TO_GM,
    ]
    assert insts == body * 4


def test_fixpipe_row_major_emits_nd_configuration(arc):
    result, insts = _insts(
        _fixpipe_op(
            arc,
            fmt="ROW_MAJOR",
            nd_num=3,
            src_nd_stride=2,
            dst_nd_stride=4,
        )
    )

    assert insts[0] is VInst.SET_ND_PARA
    assert result.cce_list[0].args["nd_para"] == (4 << 32) | (2 << 16) | 3
    assert result.cce_list[-1].args["nz2nd_en"] is True


def test_fixpipe_vector_quant_requires_workspace(arc):
    with pytest.raises(ValueError, match="requires an L1 uint64 workspace"):
        tile_op_dispatch_cce(
            _fixpipe_op(arc, quant_pre="VDEQF16"),
            TileOpType.ASCEND_C_API,
        )


def test_fixpipe_workspace_rejects_scalar_quant(arc):
    with pytest.raises(ValueError, match="only supports vector quant"):
        tile_op_dispatch_cce(
            _fixpipe_op(
                arc,
                quant_pre="DEQF16",
                workspace=True,
                deq_scalar=1.0,
            ),
            TileOpType.ASCEND_C_API,
        )


def test_fixpipe_rejects_ub_on_a2a3(arc):
    with pytest.raises(NotImplementedError, match="UB destination"):
        tile_op_dispatch_cce(
            _fixpipe_op(arc, dst_mem=MemLoc.UB),
            TileOpType.ASCEND_C_API,
        )


def test_a5_fixpipe_l0c_to_ub_uses_dav_c310_intrinsic():
    a5 = load_arc_config("950PR_9599")
    result, insts = _insts(
        _fixpipe_op(
            a5,
            dst_mem=MemLoc.UB,
            is_to_ub=True,
            dual_dst_ctl=2,
            sub_block_id=1,
        )
    )

    assert insts == [VInst.COPY_MTX_CC_TO_UB]
    copy = result.cce_list[0]
    assert copy.args["dual_dst_ctl"] == 2
    assert copy.args["sub_block_id"] == 1
    assert copy.args["nz2dn_en"] is False
    assert result.metadata["source_impl"] == "FixpipeL0cToUB"


def test_a5_fixpipe_column_major_sets_nz2dn():
    a5 = load_arc_config("950PR_9599")
    result, insts = _insts(
        _fixpipe_op(a5, dst_mem=MemLoc.L1, fmt="COLUMN_MAJOR")
    )

    assert insts == [VInst.COPY_MTX_CC_TO_CBUF]
    assert result.cce_list[0].args["nz2dn_en"] is True
    assert result.cce_list[0].args["nz2nd_en"] is False


def test_fixpipe_dispatch_returns_positive_aic_fixpipe_cycles(arc):
    result = tile_op_dispatch(_fixpipe_op(arc), TileOpType.ASCEND_C_API)

    assert result.cycles > 0
    assert result.latency > 0
    assert CoreUnit.AIC_FIXPIPE in result.unit_latency


def test_fixpipe_dispatch_cce_is_lowering_only(arc):
    result = tile_op_dispatch_cce(_fixpipe_op(arc), TileOpType.ASCEND_C_API)

    assert result.cycles == 0
    assert result.latency == 0
    assert result.unit_latency == {}
    assert result.cce_list
    assert all(
        not {"name", "source", "row"}.intersection(item.args)
        for item in result.cce_list
    )


def test_fixpipe_event_adapter_preserves_public_attrs():
    provider = MirCostModelDurationProvider(
        resolve_backend(
            BackendConfig(
                target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=1),
                costmodel=CostModelSelection(suite=CostModelSuite.ASCEND_C_API),
                eval_config=EvalConfig(),
            )
        )
    )
    src = TensorRegion("src", (0, 0), (16, 128), MemLoc.L0C, DType.FP32)
    dst = TensorRegion("dst", (0, 0), (16, 128), MemLoc.GM, DType.FP16)
    event = Event(
        id=1,
        op_code=TileOpCode.FIXPIPE,
        resource=ResourceId(CoreUnit.AIC_FIXPIPE),
        reads=[src],
        writes=[dst],
        attrs={
            "format": "NZ",
            "n_size": 128,
            "m_size": 16,
            "src_stride": 16,
            "dst_stride": 16,
            "quant_pre": "NoQuant",
        },
    )

    result = provider.estimate(event)

    assert result.cycles > 0
    assert result.unit_latency[CoreUnit.AIC_FIXPIPE] > 0
