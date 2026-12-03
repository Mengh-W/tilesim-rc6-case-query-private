# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from core.backend.theoretical_costmodel.logical_graph import mir_to_logical_graph
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir


m, n, k, dtype = T.define_symbol(4)


@T.prim_func
def add_theo(src1: T.Tensor((m,), dtype),
             src2: T.Tensor((m,), dtype),
             dst: T.Tensor((m,), dtype)):
    dst_ub = T.compute.add(src1, src2)
    T.copy(dst_ub, dst)


@T.prim_func
def matmul_theo(src1: T.Tensor((m, k), dtype),
                src2: T.Tensor((k, n), dtype),
                dst: T.Tensor((m, n), dtype)):
    acc = T.compute.gemm(src1, src2, shape=(m, n), dtype=dtype)
    T.copy(acc, dst)


def test_mir_to_logical_graph_maps_compute_and_output_copy():
    module = dsl_to_mir(add_theo, {"m": 1024, "dtype": DType.FP16})
    graph = mir_to_logical_graph(module)

    assert [op.op_code for op in graph.ops] == [TileOpCode.ADD, TileOpCode.COPY]
    assert graph.ops[0].core_type is None
    assert graph.ops[0].outputs[0].shape == [1024]
    assert graph.ops[1].outputs[0].is_func_arg


def test_mir_to_logical_graph_keeps_gemm_shape_and_core_type():
    module = dsl_to_mir(matmul_theo, {"m": 128, "n": 256, "k": 512, "dtype": DType.FP16})
    graph = mir_to_logical_graph(module)

    gemm_ops = [op for op in graph.ops if op.op_code == TileOpCode.GEMM]
    assert len(gemm_ops) == 1
    assert gemm_ops[0].core_type is None
    assert gemm_ops[0].inputs[0].shape == [128, 512]
    assert gemm_ops[0].inputs[1].shape == [512, 256]
    assert gemm_ops[0].outputs[0].shape == [128, 256]
