"""Native Torch integer matmul must remain INT8-in / INT32-out in MIR."""
import pytest

torch = pytest.importorskip("torch")

from core.arch.loader import load_arc_config
from core.backend.theoretical_costmodel.logical_graph.mir_to_logical_graph import mir_to_logical_graph
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode
from core.frontend.adaptor.pytorch.pipeline import TheoFrontendConfig, pt_to_mir, count_mir_flops


class IntMM(torch.nn.Module):
    def forward(self, a, b):
        return torch._int_mm(a, b)


@pytest.mark.parametrize("frontend", ["export", "legacy_fx"])
@pytest.mark.parametrize("shape", [(3, 17, 5), (16, 32, 16), (256, 2048, 4096)])
def test_int_mm_dtype_shape_and_flops(frontend, shape):
    m, k, n = shape
    args = [torch.empty(m, k, dtype=torch.int8, device="meta"),
            torch.empty(k, n, dtype=torch.int8, device="meta")]
    mir = pt_to_mir(IntMM(), args, theo_frontend_config=TheoFrontendConfig(
        strict=True, frontend=frontend, fallback_to_legacy_fx=False, loop_handling="off"))
    graph = mir_to_logical_graph(mir.module)
    gemms = [op for op in graph.ops if op.op_code == TileOpCode.GEMM]
    assert len(gemms) == 1
    gemm = gemms[0]
    assert [operand.dtype for operand in gemm.inputs] == [DType.INT8, DType.INT8]
    assert gemm.outputs[0].dtype == DType.INT32
    assert list(gemm.outputs[0].shape) == [m, n]
    assert not any(op.op_code == TileOpCode.CAST for op in graph.ops)
    report = count_mir_flops(mir, load_arc_config("910B1"))
    assert report.cube_flops == 2*m*k*n
    assert not report.dispatch_errors
