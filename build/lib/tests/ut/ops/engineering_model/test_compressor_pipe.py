import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.compressor.a2a3.operator import EngCompressor


@pytest.mark.parametrize("vllm", [False, True])
@pytest.mark.parametrize("out_rows, readers", [(1, 1), (129, 2)])
def test_compressor_vec2_reader_count(vllm, out_rows, readers):
    cache = [1, 16, 64]
    inputs = [[out_rows * 4, 64], [64, 64], [64, 64], cache]
    dtypes = [DType.FP16] * 3 + [DType.FP32]
    outputs = [[out_rows, 64], cache]
    if not vllm:
        inputs.append(cache)
        dtypes.append(DType.FP32)
        outputs.append(cache)
    inputs.extend([[4, 64], [64], [out_rows, 16], [out_rows, 16], [1, 1], [1, 1], [1], [1]])
    dtypes.extend([DType.FP32] * 2 + [DType.FP16] * 2 + [DType.INT32] * 4)
    if not vllm:
        inputs.append([1])
        dtypes.append(DType.INT32)
    op = EngCompressor(OperatorInput(
        target=BuiltinHardwareTarget(ArchName.N910B3, aic_core_num=1, aiv_core_num=2),
        input_shapes=inputs, input_dtypes=dtypes, output_shapes=outputs,
        output_dtypes=[DType.FP16] + [DType.FP32] * (len(outputs) - 1), param=OperatorExtraParam(),
    ))
    result = op.run()
    assert len({e["subtask_id"] for e in result.trace if e["task_id"] == "compressor_vec2"}) == readers
