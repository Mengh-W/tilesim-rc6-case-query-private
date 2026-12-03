# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from core.arch import ArchName, BuiltinHardwareTarget
from core.common import BackendType, DType, OpType, op_registry
from core.common.op_registry import init_registry
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput

ARC_CONFIG = BuiltinHardwareTarget(
    ArchName.N910B1, aic_core_num=4, aiv_core_num=8
)


def _get_operator(op_type: OpType):
    init_registry()
    return op_registry.get_handler(op_type, BackendType.THEO)


def test_theoretical_add_runs_through_dsl_path():
    op_cls = _get_operator(OpType.Add)
    operator = op_cls(
        OperatorInput(
            target=ARC_CONFIG,
            input_shapes=[[4096]],
            output_shapes=[[4096]],
            input_dtypes=[DType.FP16, DType.FP16],
            output_dtypes=[DType.FP16],
        )
    )

    result = operator.run()

    assert result.latency > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0


def test_theoretical_matmul_runs_through_dsl_path():
    op_cls = _get_operator(OpType.MatMul)
    operator = op_cls(
        OperatorInput(
            target=ARC_CONFIG,
            input_shapes=[[128, 512], [512, 256]],
            output_shapes=[[128, 256]],
            input_dtypes=[DType.FP16, DType.FP16],
            output_dtypes=[DType.FP16],
        )
    )

    result = operator.run()

    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_mte2_time > 0
    assert result.aic_fixpipe_time > 0


def test_theoretical_basic_unary_vec_ops_run_through_dsl_path():
    for op_type in [OpType.Abs, OpType.Relu, OpType.Sqrt]:
        op_cls = _get_operator(op_type)
        operator = op_cls(
            OperatorInput(
                target=ARC_CONFIG,
                input_shapes=[[4096]],
                output_shapes=[[4096]],
                input_dtypes=[DType.FP16],
                output_dtypes=[DType.FP16],
            )
        )

        result = operator.run()

        assert result.latency > 0
        assert result.aiv_vec_time > 0
        assert result.aiv_mte2_time > 0
        assert result.aiv_mte3_time > 0


def test_theoretical_basic_binary_vec_ops_run_through_dsl_path():
    for op_type in [OpType.Div, OpType.Max, OpType.Min, OpType.Mul]:
        op_cls = _get_operator(op_type)
        operator = op_cls(
            OperatorInput(
                target=ARC_CONFIG,
                input_shapes=[[4096], [4096]],
                output_shapes=[[4096]],
                input_dtypes=[DType.FP16, DType.FP16],
                output_dtypes=[DType.FP16],
            )
        )

        result = operator.run()

        assert result.latency > 0
        assert result.aiv_vec_time > 0
        assert result.aiv_mte2_time > 0
        assert result.aiv_mte3_time > 0


def test_theoretical_cast_runs_through_dsl_path():
    op_cls = _get_operator(OpType.Cast)
    operator = op_cls(
        OperatorInput(
            target=ARC_CONFIG,
            input_shapes=[[4096]],
            output_shapes=[[4096]],
            input_dtypes=[DType.FP16],
            output_dtypes=[DType.FP32],
        )
    )

    result = operator.run()

    assert result.latency > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0


def test_theoretical_batch_matmul_runs_through_dsl_path():
    op_cls = _get_operator(OpType.BatchMatMul)
    operator = op_cls(
        OperatorInput(
            target=ARC_CONFIG,
            input_shapes=[[2, 64, 128], [2, 128, 32]],
            output_shapes=[[2, 64, 32]],
            input_dtypes=[DType.FP16, DType.FP16],
            output_dtypes=[DType.FP16],
        )
    )

    result = operator.run()

    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_mte2_time > 0
    assert result.aic_fixpipe_time > 0


def test_theoretical_reduce_ops_run_through_dsl_path():
    from ops.theo.common.reduce_max import ReduceExtraParam

    for op_type in [OpType.ReduceSum, OpType.ReduceMax, OpType.ReduceMin]:
        op_cls = _get_operator(op_type)
        operator = op_cls(
            OperatorInput(
                target=ARC_CONFIG,
                input_shapes=[[64, 128]],
                output_shapes=[[64, 1]],
                input_dtypes=[DType.FP16],
                output_dtypes=[DType.FP16],
                param=ReduceExtraParam(reduce_axis=[-1]),
            )
        )

        result = operator.run()

        assert result.latency > 0
        assert result.aiv_vec_time > 0
        assert result.aiv_mte2_time > 0
        assert result.aiv_mte3_time > 0


def test_theoretical_softmax_runs_through_dsl_path():
    op_cls = _get_operator(OpType.Softmax)
    operator = op_cls(
        OperatorInput(
            target=ARC_CONFIG,
            input_shapes=[[64, 128]],
            output_shapes=[[64, 128]],
            input_dtypes=[DType.FP16],
            output_dtypes=[DType.FP16],
        )
    )

    result = operator.run()

    assert result.latency > 0
    assert result.aiv_vec_time > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0


def test_theoretical_common_vector_fused_ops_run_through_dsl_path():
    cases = [
        (OpType.Sigmoid, [[4096]], [[4096]], [DType.FP16], [DType.FP16]),
        (OpType.Swish, [[64, 128]], [[64, 128]], [DType.FP16], [DType.FP16]),
        (OpType.Swiglu, [[64, 256]], [[64, 128]], [DType.FP16], [DType.FP16]),
        (OpType.Gelu, [[64, 128]], [[64, 128]], [DType.FP16], [DType.FP16]),
        (OpType.ClipByValueV2, [[64, 128]], [[64, 128]], [DType.FP16], [DType.FP16]),
        (OpType.Transpose, [[64, 128]], [[128, 64]], [DType.FP16], [DType.FP16]),
    ]
    for op_type, input_shapes, output_shapes, input_dtypes, output_dtypes in cases:
        op_cls = _get_operator(op_type)
        operator = op_cls(
            OperatorInput(
                target=ARC_CONFIG,
                input_shapes=input_shapes,
                output_shapes=output_shapes,
                input_dtypes=input_dtypes,
                output_dtypes=output_dtypes,
            )
        )

        result = operator.run()

        assert result.latency > 0
        assert result.aiv_mte2_time > 0
        assert result.aiv_mte3_time > 0


def test_theoretical_view_copy_runs_through_dsl_path():
    op_cls = _get_operator(OpType.ViewCopy)
    operator = op_cls(
        OperatorInput(
            target=ARC_CONFIG,
            input_shapes=[[4096], [4096]],
            output_shapes=[[4096]],
            input_dtypes=[DType.FP16, DType.FP16],
            output_dtypes=[DType.FP16],
        )
    )

    result = operator.run()

    assert result.latency > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0


def test_theoretical_norm_vector_fused_ops_run_through_dsl_path():
    cases = [
        (
            OpType.RmsNorm,
            [[64, 128], [64], [1]],
            [[64, 128], [64, 1]],
            [DType.FP16, DType.FP16, DType.FP32],
            [DType.FP16, DType.FP32],
        ),
        (
            OpType.LayerNorm,
            [[64, 128], [64, 128], [64, 128]],
            [[64, 128]],
            [DType.FP16, DType.FP16, DType.FP16],
            [DType.FP16],
        ),
        (
            OpType.AddRmsNorm,
            [[1, 128], [1, 128], [128]],
            [[1, 128]],
            [DType.FP16, DType.FP16, DType.FP16],
            [DType.FP16],
        ),
        (
            OpType.HcPreInvRms,
            [[16, 4, 128]],
            [[16, 1]],
            [DType.FP16],
            [DType.FP16],
        ),
    ]
    for op_type, input_shapes, output_shapes, input_dtypes, output_dtypes in cases:
        op_cls = _get_operator(op_type)
        operator = op_cls(
            OperatorInput(
                target=ARC_CONFIG,
                input_shapes=input_shapes,
                output_shapes=output_shapes,
                input_dtypes=input_dtypes,
                output_dtypes=output_dtypes,
            )
        )

        result = operator.run()

        assert result.latency > 0
        assert result.aiv_mte2_time > 0
        assert result.aiv_mte3_time > 0


def test_theoretical_remaining_vector_fused_ops_run_through_dsl_path():
    cases = [
        (
            OpType.RotaryPositionEmbedding,
            [[8, 64], [64], [64]],
            [[8, 64]],
            [DType.FP16, DType.FP16, DType.FP16],
            [DType.FP16],
        ),
        (OpType.Equal, [[64, 128]], [[64, 128]], [DType.FP32], [DType.INT8]),
        (OpType.GreaterEqual, [[64, 128]], [[64, 128]], [DType.FP32], [DType.INT8]),
        (OpType.Triu, [[64, 128]], [[64, 128]], [DType.FP16], [DType.FP16]),
        (
            OpType.Index,
            [[1024], [1], [1], [128]],
            [[64]],
            [DType.FP16, DType.INT32, DType.INT32, DType.INT32],
            [DType.FP16],
        ),
        (OpType.ConcatD, [[32, 64], [32, 64]], [[32, 128]], [DType.FP16, DType.FP16], [DType.FP16]),
        (
            OpType.ScatterNdUpdate,
            [[128], [2], [3, 4]],
            [[128]],
            [DType.FP16, DType.INT32, DType.FP16],
            [DType.FP16],
        ),
        (OpType.SelectV2, [[1, 64]], [[32, 64]], [DType.FP16], [DType.FP16]),
        (
            OpType.DequantSwigluQuant,
            [[32, 128], [1], [1], [1], [1], [1], [1]],
            [[32, 64], [32, 64]],
            [DType.INT8, DType.FP32, DType.FP32, DType.FP32, DType.FP32, DType.FP32, DType.INT32],
            [DType.INT8, DType.FP32],
        ),
    ]
    for op_type, input_shapes, output_shapes, input_dtypes, output_dtypes in cases:
        op_cls = _get_operator(op_type)
        operator = op_cls(
            OperatorInput(
                target=ARC_CONFIG,
                input_shapes=input_shapes,
                output_shapes=output_shapes,
                input_dtypes=input_dtypes,
                output_dtypes=output_dtypes,
            )
        )

        result = operator.run()

        assert result.latency > 0
        assert result.aiv_mte2_time > 0
        assert result.aiv_mte3_time > 0


def test_theoretical_cv_fused_ops_run_through_dsl_path():
    from ops.theo.common.compressor import CompressorExtraParam

    cases = [
        (
            OpType.AddMM,
            [[32, 64], [32, 128], [128, 64]],
            [[32, 64]],
            [DType.FP16, DType.FP16, DType.FP16],
            [DType.FP16],
            None,
        ),
        (
            OpType.FfnSwiglu,
            [[32, 64], [64, 128], [64, 128], [128, 64]],
            [[32, 64]],
            [DType.FP16, DType.FP16, DType.FP16, DType.FP16],
            [DType.FP16],
            None,
        ),
        (
            OpType.FlashAttention,
            [[32, 64], [64, 32], [32, 80]],
            [[32, 80]],
            [DType.FP16, DType.FP16, DType.FP16],
            [DType.FP16],
            None,
        ),
        (
            OpType.FlashAttentionGrad,
            [[32, 80], [32, 80], [32, 64], [64, 32], [80, 32]],
            [[32, 80]],
            [DType.FP16, DType.FP16, DType.FP16, DType.FP16, DType.FP16],
            [DType.FP16],
            None,
        ),
        (
            OpType.HstuDenseForwardFuxi,
            [[32, 1, 64], [32, 32], [1, 32, 80]],
            [[32, 80]],
            [DType.FP16, DType.FP16, DType.FP16],
            [DType.FP16],
            None,
        ),
        (
            OpType.Compressor,
            [[1, 4, 64], [64, 64], [64, 64], [4, 64], [1], [32]],
            [[1, 32], [1, 8, 32], [1, 8, 32]],
            [DType.FP16, DType.FP16, DType.FP16, DType.FP32, DType.FP32, DType.FP32],
            [DType.FP32, DType.FP32, DType.FP32],
            CompressorExtraParam(compress_ratio=4, coff=2, head_dim=32, rope_dim=16, cur_seq_len=3),
        ),
    ]
    for op_type, input_shapes, output_shapes, input_dtypes, output_dtypes, param in cases:
        op_cls = _get_operator(op_type)
        operator = op_cls(
            OperatorInput(
                target=ARC_CONFIG,
                input_shapes=input_shapes,
                output_shapes=output_shapes,
                input_dtypes=input_dtypes,
                output_dtypes=output_dtypes,
                param=param,
            )
        )

        result = operator.run()

        assert result.latency > 0


def test_theoretical_hc_pre_sinkhorn_runs_through_dsl_path():
    op_cls = _get_operator(OpType.HcPreSinkhorn)
    operator = op_cls(
        OperatorInput(
            target=ARC_CONFIG,
            input_shapes=[[4, 8], [4, 1], [3], [8], [4, 2, 8]],
            output_shapes=[[4, 8], [4, 2], [4, 2, 2]],
            input_dtypes=[DType.FP32, DType.FP32, DType.FP32, DType.FP32, DType.FP16],
            output_dtypes=[DType.FP16, DType.FP32, DType.FP32],
        )
    )

    result = operator.run()

    assert result.latency > 0
    assert result.aiv_vec_time > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0


def test_theoretical_scalar_placeholder_ops_run_through_dsl_path():
    for op_type in [OpType.FloorDiv, OpType.PadV3, OpType.ScatterElements, OpType.SparseAttnSharedkvMetadata]:
        op_cls = _get_operator(op_type)
        operator = op_cls(
            OperatorInput(
                target=ARC_CONFIG,
                input_shapes=[],
                output_shapes=[],
                input_dtypes=[],
                output_dtypes=[],
                param=OperatorExtraParam(enable_fit=True),
            )
        )

        result = operator.run()

        assert result.latency > 0
