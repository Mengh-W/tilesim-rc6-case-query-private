# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CceHardEvent
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


def _state_only(tile_op: TileOpEntity, state: str) -> TileOpLatency:
    """处理 `_state_only` 的职责。"""
    result = evaluate_cce_latency(tile_op, [])
    result.metadata.update({"model_status": "matmul_state", "state": state})
    return result


def _tensor_state(tile_op: TileOpEntity, name: str) -> TileOpLatency:
    """处理 `_tensor_state` 的职责。"""
    if len(tile_op.i_operand) != 1:
        raise ValueError(f"Matmul.{name} requires one tensor operand")
    return _state_only(tile_op, name)


@tile_op_handler(
    TileOpCode.MATMUL_SET_TENSOR_A,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A2_A3, ArchFamily.A5],
)
def ascend_c_api_matmul_set_tensor_a(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_set_tensor_a` 的职责。"""
    return _tensor_state(tile_op, "SetTensorA")


@tile_op_handler(
    TileOpCode.MATMUL_SET_TENSOR_B,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A2_A3, ArchFamily.A5],
)
def ascend_c_api_matmul_set_tensor_b(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_set_tensor_b` 的职责。"""
    return _tensor_state(tile_op, "SetTensorB")


@tile_op_handler(
    TileOpCode.MATMUL_SET_BIAS,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A2_A3, ArchFamily.A5],
)
def ascend_c_api_matmul_set_bias(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_set_bias` 的职责。"""
    return _tensor_state(tile_op, "SetBias")


@tile_op_handler(TileOpCode.MATMUL_SET_ORG_SHAPE, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_matmul_set_org_shape(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_set_org_shape` 的职责。"""
    for name in ("org_m", "org_n", "org_ka", "org_kb"):
        value = tile_op.attrs.get(name)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"Matmul.SetOrgShape {name} must be positive")
    return _state_only(tile_op, "SetOrgShape")


@tile_op_handler(TileOpCode.MATMUL_SET_SINGLE_SHAPE, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_matmul_set_single_shape(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_set_single_shape` 的职责。"""
    for name in ("single_m", "single_n", "single_k"):
        value = tile_op.attrs.get(name)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"Matmul.SetSingleShape {name} must be positive")
    return _state_only(tile_op, "SetSingleShape")


def _matmul_dims(tile_op: TileOpEntity) -> tuple[int, int, int]:
    """处理 `_matmul_dims` 的职责。"""
    if len(tile_op.i_operand) < 3:
        raise ValueError("Matmul.Iterate requires explicit A, B, and accumulator operands")
    a, b, acc = tile_op.i_operand[:3]
    if a.buffer_type is not MemLoc.L0A or b.buffer_type is not MemLoc.L0B or acc.buffer_type is not MemLoc.L0C:
        raise NotImplementedError(
            "Matmul.Iterate currently models the source-closed L0A/L0B -> L0C MAD stage; "
            "GM/L1 input scheduling requires Matmul policy/tiling details"
        )
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError("Matmul A and B operands must be two-dimensional")
    inferred_m, inferred_k = (int(x) for x in a.shape)
    bk, inferred_n = (int(x) for x in b.shape)
    if bk != inferred_k:
        inferred_n, bk = bk, inferred_n
    m = tile_op.attrs.get("m") or inferred_m
    n = tile_op.attrs.get("n") or inferred_n
    k = tile_op.attrs.get("k") or inferred_k
    if bk != inferred_k or min(m, n, k) <= 0:
        raise ValueError("Matmul.Iterate received inconsistent M/N/K")
    return int(m), int(n), int(k)


def _mad(tile_op: TileOpEntity) -> CceInst:
    """处理 `_mad` 的职责。"""
    m, n, k = _matmul_dims(tile_op)
    return CceInst(VInst.MAD, dtype=tile_op.i_operand[0].data_type_str, args={
        "m": m, "n": n, "k": k,
        "unitFlag": int(tile_op.attrs.get("unit_flag", 0)),
        "cmatrixInitVal": not bool(tile_op.attrs.get("en_partial_sum", False)),
    })


@tile_op_handler(TileOpCode.MATMUL_ITERATE, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_matmul_iterate(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_iterate` 的职责。"""
    result = evaluate_cce_latency(tile_op, [_mad(tile_op)])
    result.metadata["model_scope"] = "ScheduleOnce L0A/L0B MAD stage"
    return result


def _get_tensor_c_inst(tile_op: TileOpEntity, acc, dst) -> CceInst:
    """获取tensor c inst相关内容。"""
    if acc.buffer_type is not MemLoc.L0C:
        raise ValueError("Matmul.GetTensorC accumulator must be L0C")
    path = {
        MemLoc.GM: VInst.COPY_MTX_CC_TO_GM,
        MemLoc.L1: VInst.COPY_MTX_CC_TO_CBUF,
        MemLoc.UB: VInst.COPY_MTX_CC_TO_UB,
    }
    inst = path.get(dst.buffer_type)
    if inst is None:
        raise NotImplementedError(f"Matmul.GetTensorC does not model L0C -> {dst.buffer_type.value}")
    byte_count = math.prod(int(dim) for dim in dst.shape) * dst.data_type_str.size
    return CceInst(inst, dtype=dst.data_type_str, args={
        "bytes": byte_count, "src_mem": MemLoc.L0C, "dst_mem": dst.buffer_type,
        "core_type": CoreType.AIC, "core_count": tile_op.context.core_num,
        "enAtomic": tile_op.attrs.get("en_atomic", 0),
        "enSequentialWrite": tile_op.attrs.get("en_sequential_write", False),
    })


@tile_op_handler(TileOpCode.MATMUL_GET_TENSOR_C, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_matmul_get_tensor_c(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_get_tensor_c` 的职责。"""
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("Matmul.GetTensorC requires accumulator and destination")
    acc, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if (tile_op.context.arc_config.arch_family is ArchFamily.A5
            and acc.buffer_type is MemLoc.L0C and dst.buffer_type is MemLoc.GM
            and acc.data_type_str is DType.FP32 and dst.data_type_str is DType.FP32
            and len(dst.shape) == 2):
        m, n = map(int, dst.shape)
        child = lower_child(tile_op, TileOpCode.FIXPIPE, version=1, attrs={
            "m_size": m, "n_size": n, "src_stride": m, "dst_stride": n,
            "nd_num": 1, "src_nd_stride": 0, "dst_nd_stride": 0,
            "format": "ROW_MAJOR", "quant_pre": "NoQuant",
        })
        result = evaluate_cce_latency(tile_op, child.cce_list)
        result.metadata.update(model_scope="GetResult FP32 L0C->GM ROW_MAJOR Fixpipe",
            remaining_gap="Matmul scheduler/L0C ownership and policy state must be resolved by caller")
        return result
    result = evaluate_cce_latency(tile_op, [_get_tensor_c_inst(tile_op, tile_op.i_operand[0], tile_op.o_operand[0])])
    result.metadata["model_scope"] = "GetResult matrix-copy leaf"
    return result


@tile_op_handler(TileOpCode.MATMUL_ITERATE_ALL, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_matmul_iterate_all(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_iterate_all` 的职责。"""
    if len(tile_op.o_operand) != 1:
        raise ValueError("Matmul.IterateAll requires one destination")
    count = tile_op.attrs.get("iterate_count", 1)
    if not isinstance(count, int) or count <= 0:
        raise ValueError("Matmul.IterateAll iterate_count must be positive")
    cce_list = []
    for _ in range(count):
        cce_list.append(_mad(tile_op))
        cce_list.append(_get_tensor_c_inst(tile_op, tile_op.i_operand[2], tile_op.o_operand[0]))
    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata["model_scope"] = "explicit iterate_count of MAD + GetResult leaves"
    return result


@tile_op_handler(TileOpCode.MATMUL_WAIT_ITERATE_ALL, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_matmul_wait_iterate_all(tile_op: TileOpEntity) -> TileOpLatency:
    # MatmulClient::WaitIterateAll in matmul_client_impl_aicore.h fences the
    # outstanding FIX result before MTE2 can continue. KFC/cross-core client
    # variants require resolved MM_CFG/policy state and remain documented as
    # unsupported rather than being folded into this local AICore path.
    """处理 `ascend_c_api_matmul_wait_iterate_all` 的职责。"""
    attrs = {"event": CceHardEvent.FIX_MTE2, "event_id": 0}
    cce_list = list(lower_child(tile_op, TileOpCode.SET_FLAG, attrs=attrs).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.WAIT_FLAG, attrs=attrs).cce_list)
    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata.update({
        "model_scope": "MatmulClient AICore FIX_MTE2 wait path",
        "remaining_gap": "KFC/cross-core wait paths require resolved MM_CFG and policy state",
    })
    return result


@tile_op_handler(TileOpCode.MATMUL_END, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_matmul_end(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_matmul_end` 的职责。"""
    return _state_only(tile_op, "End")


__all__ = [
    "ascend_c_api_matmul_end",
    "ascend_c_api_matmul_get_tensor_c",
    "ascend_c_api_matmul_iterate",
    "ascend_c_api_matmul_iterate_all",
    "ascend_c_api_matmul_set_bias",
    "ascend_c_api_matmul_set_org_shape",
    "ascend_c_api_matmul_set_single_shape",
    "ascend_c_api_matmul_set_tensor_a",
    "ascend_c_api_matmul_set_tensor_b",
    "ascend_c_api_matmul_wait_iterate_all",
]
