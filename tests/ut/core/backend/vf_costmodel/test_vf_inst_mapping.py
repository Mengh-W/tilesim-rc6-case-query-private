# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from dataclasses import dataclass

from core.backend.vf_costmodel.vf_costmodel import VFInfo, VFInst, predict_vf_cycles, map_tileop_to_vf_insts
from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpContext
from core.common.tile_op_enum import TileOpCode
from core.common.entity import DType
from core.config.arc_spec import load_arc_config


@dataclass
class _T:
    dtype: DType
    shape: list[int]


def _ctx() -> TileOpContext:
    arc = load_arc_config("core/config/arc_config/davidV100/davidV100.yaml")
    return TileOpContext(arc_config=arc, core_num=1, barrier=False, enable_small_pkt_bw=True)


def test_vf_cast_maps_by_dtype_to_conv_inst():
    insts = map_tileop_to_vf_insts(
        TileOpCode.CAST,
        src=[_T(DType.FP32, [256])],
        dst=[_T(DType.FP16, [256])],
    )
    assert len(insts) == 1
    assert insts[0].name == "CONV_F322F16"

    info = VFInfo(context=_ctx(), loops=insts, has_barrier=False, unroll=1)
    lat = predict_vf_cycles(info)
    assert lat.cycles > 0
    assert "CONV_F322F16" in lat.inst_counts


def test_vf_reduce_sum_is_not_supported_in_vf_mapping():
    insts = map_tileop_to_vf_insts(
        TileOpCode.REDUCE_SUM,
        src=[_T(DType.FP16, [8192])],
        dst=[_T(DType.FP16, [1])],
    )
    assert insts == []
