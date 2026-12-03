# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Cube-side model FLOPs counting for the pytorch-theo chain.

口径（对齐昇腾官方 operator_mfu 的分子）：
MFU 的分子只统计语义必需的 cube 矩阵乘法 FLOPs——GEMM/MMAD/Conv 的
2*M*K*N（与 dtype 无关）；vec/elementwise/norm/softmax 等一律不计入
分子（它们只出现在分母的 kernel 耗时里）。分母是硬件峰值算力 × kernel
耗时，不在此模块。

* cube_flops：精确 2*M*K*N，从逻辑图形状直接推出；
* cube_macs：对应的 MAC 数（= cube_flops / 2）；
* cube_fractal_work_units：真实 tiling predictor 的 fractal 工作量
  （含 fractal padding），用于对照"逻辑 FLOPs vs 实际执行工作量"的
  折损（padding / 掩码冗余），不是分子的一部分。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from core.arch.performance import CubeRequest
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode


@dataclass
class GraphFlopsReport:
    tileop_count: int = 0
    cube_flops: float = 0.0
    cube_macs: float = 0.0
    cube_fractal_work_units: float = 0.0
    dispatch_errors: list[str] = field(default_factory=list)


NON_COMPUTE = {
    TileOpCode.ALLOC, TileOpCode.VIEW, TileOpCode.COPY, TileOpCode.STORE,
    TileOpCode.LOAD, TileOpCode.BARRIER, TileOpCode.NULL_OP,
    TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG, TileOpCode.PIPE_BARRIER,
    TileOpCode.VF_BEGIN, TileOpCode.VF_END, TileOpCode.ASSEMBLE,
}
CUBE_OPS = {
    TileOpCode.GEMM, TileOpCode.MMAD, TileOpCode.CONV2D, TileOpCode.CONV3D,
    TileOpCode.CONV_TRANSPOSE2D,
}


def _prod(shape) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def _gemm_flops(op) -> tuple[float, float]:
    """Return (flops, macs) for GEMM/MMAD, exact 2*M*K*N."""
    semantic_macs = (op.attrs or {}).get("semantic_macs")
    if semantic_macs is not None:
        macs = float(semantic_macs)
        if macs < 0:
            raise ValueError(f"semantic_macs must be non-negative, got {macs}")
        return 2.0 * macs, macs
    a, b = op.inputs[:2]
    m, k = _prod(a.shape[:-1]), int(a.shape[-1])
    kb = int(b.shape[-2]) if len(b.shape) >= 2 else int(b.shape[0])
    n = int(b.shape[-1])
    if k != kb:
        kb, n = int(b.shape[-1]), int(b.shape[-2])
    macs = m * k * n
    return 2.0 * macs, float(macs)


def _conv_flops(op) -> tuple[float, float]:
    """im2col-equivalent MACs for conv2d/conv3d/conv_transpose2d.

    conv:          [N,Ci,H,W] x [Co,Ci/g,kh,kw] -> [N,Co,H',W']
    conv_transpose [N,Ci,H,W] x [Ci,Co/g,kh,kw] -> [N,Co,H',W']
    Both reduce to  N * Co * (Ci/g) * kh*kw * spatial.
    """
    inp, wt = op.inputs[:2]
    out = op.outputs[0]
    spatial_out = _prod(out.shape[2:])
    if op.op_code == TileOpCode.CONV_TRANSPOSE2D:
        c_in = int(inp.shape[1])
        c_out = int(out.shape[1])
        groups = c_out // int(wt.shape[1])
        macs = int(inp.shape[0]) * c_out * (c_in // groups) * _prod(wt.shape[2:]) * spatial_out
    else:
        c_in = int(inp.shape[1])
        c_out = int(out.shape[1])
        groups = c_in // int(wt.shape[1])
        macs = int(inp.shape[0]) * c_out * (c_in // groups) * _prod(wt.shape[2:]) * spatial_out
    return 2.0 * macs, float(macs)


def _cube_request_dtype(op, producers) -> DType:
    """Recover the hardware input dtype hidden by CPU quantization emulation.

    Some CPU goldens implement INT8 GEMM with ``int8 -> int64 -> matmul`` so
    PyTorch can accumulate exactly on the host.  Ascend Cube does not have an
    INT64-input mode; the hardware operation is INT8-in/INT32-accumulate.  Only
    normalize when both GEMM operands are immediate INT8-to-INT64 CAST results,
    leaving genuine INT64 GEMMs unsupported instead of inventing a hardware
    performance configuration for them.
    """
    dtype = op.inputs[0].dtype
    if dtype is not DType.INT64 or len(op.inputs) < 2:
        return dtype

    for tensor in op.inputs[:2]:
        producer = producers.get(tensor.name)
        if (
            tensor.dtype is not DType.INT64
            or producer is None
            or producer.op_code is not TileOpCode.CAST
            or not producer.inputs
            or producer.inputs[0].dtype is not DType.INT8
        ):
            return dtype
    return DType.INT8


def count_graph_flops(graph, arc) -> GraphFlopsReport:
    """Walk a LogicalOpGraph and tally exact cube FLOPs (2*M*K*N)."""
    report = GraphFlopsReport()
    producers = {
        tensor.name: op
        for op in graph.ops
        for tensor in op.outputs
    }

    for op in graph.ops:
        code = op.op_code
        report.tileop_count += 1
        if code in NON_COMPUTE or code == TileOpCode.SPARSE_CUBE_LOAD:
            continue
        if code not in CUBE_OPS:
            # 非 cube 逻辑算子（vec/elementwise/copy 等）不产生分子 FLOPs。
            continue

        try:
            if code in (TileOpCode.GEMM, TileOpCode.MMAD):
                flops, macs = _gemm_flops(op)
            else:
                flops, macs = _conv_flops(op)
            report.cube_flops += flops
            report.cube_macs += macs
            if code in (TileOpCode.GEMM, TileOpCode.MMAD):
                m, k = _prod(op.inputs[0].shape[:-1]), int(op.inputs[0].shape[-1])
                n = int(op.outputs[0].shape[-1])
                prediction = arc.performance.predict_cube(
                    CubeRequest(m, k, n, _cube_request_dtype(op, producers))
                )
                report.cube_fractal_work_units += prediction.work_units
        except Exception as exc:
            report.dispatch_errors.append(f"cube/{code.value}: {type(exc).__name__}: {exc}")

    return report
