from types import SimpleNamespace

from core.backend.theoretical_costmodel.logical_graph.graph import (
    LogicalOp,
    LogicalOpGraph,
    LogicalTensor,
)
from core.backend.tile_op_costmodel.flops import count_graph_flops
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode


class _Int8OnlyPerformance:
    def __init__(self):
        self.requests = []

    def predict_cube(self, request):
        self.requests.append(request)
        if request.dtype is not DType.INT8:
            raise KeyError(f"unsupported dtype {request.dtype.desc}")
        return SimpleNamespace(work_units=17)


def _tensor(name, shape, dtype):
    return LogicalTensor(name=name, shape=list(shape), dtype=dtype)


def test_int8_to_int64_cpu_emulation_uses_int8_cube_request():
    x8 = _tensor("x8", (4, 8), DType.INT8)
    w8 = _tensor("w8", (8, 16), DType.INT8)
    x64 = _tensor("x64", (4, 8), DType.INT64)
    w64 = _tensor("w64", (8, 16), DType.INT64)
    out = _tensor("out", (4, 16), DType.INT64)
    graph = LogicalOpGraph(
        name="quantized_ffn",
        ops=[
            LogicalOp("cast_x", TileOpCode.CAST, [x8], [x64]),
            LogicalOp("cast_w", TileOpCode.CAST, [w8], [w64]),
            LogicalOp("gemm", TileOpCode.GEMM, [x64, w64], [out]),
        ],
    )
    performance = _Int8OnlyPerformance()

    report = count_graph_flops(graph, SimpleNamespace(performance=performance))

    assert report.cube_flops == 2 * 4 * 8 * 16
    assert report.cube_fractal_work_units == 17
    assert report.dispatch_errors == []
    assert [request.dtype for request in performance.requests] == [DType.INT8]


def test_genuine_int64_gemm_remains_unsupported():
    x64 = _tensor("x64", (4, 8), DType.INT64)
    w64 = _tensor("w64", (8, 16), DType.INT64)
    out = _tensor("out", (4, 16), DType.INT64)
    graph = LogicalOpGraph(
        name="int64_gemm",
        ops=[LogicalOp("gemm", TileOpCode.GEMM, [x64, w64], [out])],
    )
    performance = _Int8OnlyPerformance()

    report = count_graph_flops(graph, SimpleNamespace(performance=performance))

    assert report.cube_flops == 2 * 4 * 8 * 16
    assert report.cube_fractal_work_units == 0
    assert len(report.dispatch_errors) == 1
    assert [request.dtype for request in performance.requests] == [DType.INT64]


def test_gemm_semantic_macs_overrides_rectangular_flops_only():
    x = _tensor("x", (8, 16), DType.INT8)
    w = _tensor("w", (16, 32), DType.INT8)
    out = _tensor("out", (8, 32), DType.INT32)
    graph = LogicalOpGraph(
        name="sparse_proxy",
        ops=[LogicalOp(
            "gemm", TileOpCode.GEMM, [x, w], [out],
            attrs={"semantic_macs": 1234},
        )],
    )
    performance = _Int8OnlyPerformance()

    report = count_graph_flops(graph, SimpleNamespace(performance=performance))

    assert report.cube_flops == 2 * 1234
    assert report.cube_macs == 1234
    # Execution work remains shape/padding based rather than semantic-FLOPs based.
    assert report.cube_fractal_work_units == 17
