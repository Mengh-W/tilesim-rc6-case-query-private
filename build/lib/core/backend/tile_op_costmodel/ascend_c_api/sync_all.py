# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CcePipe
from core.common.entity import CoreType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.SYNC_ALL, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_sync_all(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_sync_all` 的职责。"""
    if tile_op.i_operand or tile_op.o_operand:
        raise ValueError("SyncAll must not have tensor operands")
    is_aiv_only = tile_op.attrs.get("is_aiv_only", True)
    if not isinstance(is_aiv_only, bool):
        raise TypeError("SyncAll is_aiv_only must be bool")
    core_type = tile_op.attrs.get("core_type", CoreType.AIV)
    if isinstance(core_type, str):
        core_type = CoreType[core_type.upper()]
    trigger_pipe = CcePipe.from_value(tile_op.attrs.get("trigger_pipe", CcePipe.PIPE_ALL))
    wait_pipe = CcePipe.from_value(tile_op.attrs.get("wait_pipe", CcePipe.PIPE_ALL))
    if trigger_pipe not in {CcePipe.PIPE_ALL, CcePipe.PIPE_MTE2, CcePipe.PIPE_MTE3}:
        raise ValueError("A5 SyncAll trigger_pipe must be PIPE_ALL, PIPE_MTE2, or PIPE_MTE3")
    if wait_pipe not in {CcePipe.PIPE_ALL, CcePipe.PIPE_MTE2, CcePipe.PIPE_MTE3}:
        raise ValueError("A5 SyncAll wait_pipe must be PIPE_ALL, PIPE_MTE2, or PIPE_MTE3")

    barrier_pipe = trigger_pipe if is_aiv_only else CcePipe.PIPE_ALL
    cce_list = list(lower_child(tile_op, TileOpCode.PIPE_BARRIER,
                                attrs={"pipe": barrier_pipe, "core_type": core_type}).cce_list)
    if is_aiv_only:
        sync_pipe = CcePipe.PIPE_MTE3 if trigger_pipe is CcePipe.PIPE_ALL else trigger_pipe
        wait_dev_pipe = CcePipe.PIPE_S if wait_pipe is CcePipe.PIPE_ALL else wait_pipe
        cce_list.extend([
            CceInst(VInst.FFTS_CROSS_CORE_SYNC,
                    args={"pipe": sync_pipe, "mode": "SYNC_AIV_ONLY_ALL", "flag": 0}),
            CceInst(VInst.WAIT_FLAG_DEV,
                    args={"pipe": wait_dev_pipe, "flag": "SYNC_AIV_ONLY_ALL"}),
        ])
    elif bool(tile_op.attrs.get("mix_core_aic_ratio_one", True)) and core_type is CoreType.AIC:
        cce_list.extend([
            CceInst(VInst.WAIT_FLAG_DEV, args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIV_FLAG"}),
            CceInst(VInst.FFTS_CROSS_CORE_SYNC,
                    args={"pipe": CcePipe.PIPE_FIX, "mode": "SYNC_AIC_FLAG", "flag": 0}),
            CceInst(VInst.WAIT_FLAG_DEV, args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIC_FLAG"}),
            CceInst(VInst.FFTS_CROSS_CORE_SYNC,
                    args={"pipe": CcePipe.PIPE_MTE3, "mode": "SYNC_AIC_AIV_FLAG", "flag": 2}),
        ])
    elif bool(tile_op.attrs.get("mix_core_aic_ratio_one", True)) and core_type is CoreType.AIV:
        cce_list.extend([
            CceInst(VInst.FFTS_CROSS_CORE_SYNC,
                    args={"pipe": CcePipe.PIPE_MTE3, "mode": "SYNC_AIV_FLAG", "flag": 2}),
            CceInst(VInst.WAIT_FLAG_DEV,
                    args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIC_AIV_FLAG"}),
        ])
    elif core_type is CoreType.AIC:
        cce_list.extend([
            CceInst(VInst.WAIT_INTRA_BLOCK,
                    args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIV_FLAG"}),
            CceInst(VInst.WAIT_INTRA_BLOCK,
                    args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIV_FLAG+SYNC_FLAG_ID_MAX"}),
            CceInst(VInst.FFTS_CROSS_CORE_SYNC,
                    args={"pipe": CcePipe.PIPE_FIX, "mode": "SYNC_AIC_FLAG", "flag": 0}),
            CceInst(VInst.WAIT_FLAG_DEV,
                    args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIC_FLAG"}),
            CceInst(VInst.SET_INTRA_BLOCK,
                    args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIC_AIV_FLAG"}),
            CceInst(VInst.SET_INTRA_BLOCK,
                    args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIC_AIV_FLAG+SYNC_FLAG_ID_MAX"}),
        ])
    elif core_type is CoreType.AIV:
        cce_list.extend([
            CceInst(VInst.SET_INTRA_BLOCK,
                    args={"pipe": CcePipe.PIPE_MTE3, "flag": "SYNC_AIV_FLAG"}),
            CceInst(VInst.WAIT_INTRA_BLOCK,
                    args={"pipe": CcePipe.PIPE_S, "flag": "SYNC_AIC_AIV_FLAG"}),
        ])
    else:
        raise ValueError("SyncAll requires AIC or AIV core_type")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        flag_ids = {"SYNC_AIV_ONLY_ALL": 14, "SYNC_AIV_FLAG": 12,
                    "SYNC_AIC_FLAG": 11, "SYNC_AIC_AIV_FLAG": 13}
        for inst in cce_list:
            if inst.inst is VInst.FFTS_CROSS_CORE_SYNC:
                flag, mode = flag_ids[inst.args["mode"]], inst.args["flag"]
                inst.args.update(flag=flag, mode=mode, message=1 | (mode << 4) | (flag << 8))
            elif isinstance(inst.args.get("flag"), str):
                name = inst.args["flag"]
                if name in flag_ids:
                    inst.args["flag"] = flag_ids[name]
                elif name.endswith("+SYNC_FLAG_ID_MAX"):
                    inst.args["flag"] = flag_ids[name.split("+")[0]] + 16
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_sync_all"]
