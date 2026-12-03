# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from ._state import memory_operand
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.MMAD, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_mmad(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_mmad` 的职责。"""
    if len(tile_op.i_operand) < 2:
        raise ValueError("Mmad requires L0A and L0B inputs")
    if len(tile_op.o_operand) != 1 or tile_op.o_operand[0].buffer_type is not MemLoc.L0C:
        raise ValueError("Mmad requires one L0C output")
    a = next((item for item in tile_op.i_operand if item.buffer_type is MemLoc.L0A), None)
    b = next((item for item in tile_op.i_operand if item.buffer_type is MemLoc.L0B), None)
    if a is None or b is None:
        # Preserve the direct two-input API form used by existing callers that
        # do not annotate the physical L0A/L0B positions.
        a, b = tile_op.i_operand[-2:]
    has_legacy_acc_input = tile_op.i_operand[0].buffer_type is MemLoc.L0C
    bias_index = 3 if has_legacy_acc_input else 2
    bias = tile_op.i_operand[bias_index] if len(tile_op.i_operand) > bias_index else None
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError("Mmad inputs must be two-dimensional")
    m, k = (int(dim) for dim in a.shape)
    kb, n = (int(dim) for dim in b.shape)
    if kb != k:
        n, kb = (int(dim) for dim in b.shape)
    if kb != k:
        raise ValueError(f"Mmad K mismatch: {k} != {kb}")
    cmatrix_init = tile_op.attrs.get("cmatrix_init_val")
    if cmatrix_init is None:
        cmatrix_init = not bool(tile_op.attrs["accumulate"]) if "accumulate" in tile_op.attrs else True
    args = {
        "m": tile_op.attrs.get("m", m),
        "k": tile_op.attrs.get("k", k),
        "n": tile_op.attrs.get("n", n),
        "unitFlag": tile_op.attrs.get("unit_flag", 0),
        "kDirectionAlign": tile_op.attrs.get("k_direction_align", False),
        "cmatrixSource": tile_op.attrs.get("cmatrix_source", False),
        "cmatrixInitVal": bool(cmatrix_init) and bias is None,
        "disableGemv": bool(tile_op.attrs.get("disable_gemv", False)),
        "isBias": bias is not None,
    }
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        args["operands"] = {"dst": memory_operand(tile_op.o_operand[0]),
                            "src0": memory_operand(a), "src1": memory_operand(b)}
    if bias is not None:
        if bias.buffer_type is not MemLoc.L0C:
            raise ValueError("Mmad bias must use the L0C/BIAS-table memory representation")
        args.update(bias_dtype=bias.data_type_str, bias_magic=bias.magic)
        if tile_op.context.arc_config.arch_family is ArchFamily.A5:
            args["operands"]["bias"] = memory_operand(bias)
    return evaluate_cce_latency(
        tile_op,
        [CceInst(VInst.MAD, dtype=a.data_type_str, repeat=1, args=args)],
    )


__all__ = ["ascend_c_api_mmad"]
