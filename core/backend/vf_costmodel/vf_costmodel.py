# Copyright (c) Huawei Technologies Co., Ltd. 2026- 2026. All rights reserved.
from dataclasses import dataclass

from core.backend.backend_entity.backend_entity import TensorEntity
from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpContext


@dataclass
class VFLoop:
    count: int
    body: list['VFLoop | VFInst | MemBar']


@dataclass
class MemBar:
    name: str = "VST_VLD"


@dataclass
class VFInst:
    name: str
    src: list[TensorEntity]
    dst: list[TensorEntity]
    mode: str = "NORM"


@dataclass
class VFInfo:
    context: TileOpContext
    loops: list[VFLoop | VFInst | MemBar]
    has_barrier: bool = True
    unroll: int = 1


@dataclass
class VFLatency:
    cycles: int
    inst_counts: dict[str, int]
    inst_cycles: dict[str, int]


def predict_vf_cycles(vf_info: VFInfo) -> VFLatency:
    pass
