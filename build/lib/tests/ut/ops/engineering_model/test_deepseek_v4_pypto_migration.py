# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek V4 pypto 迁移算子回归测试。

覆盖 5 个 pypto 迁移算子的基础生命线：
  1. registry 不覆盖（3 个 attention OpType 各自独立，FusedInferAttentionScore 不被覆盖）
  2. OpType.from_str 能识别 PascalCase / snake_case 风格别名
  3. 五个算子都能 run，且 latency > 0
  4. hc_pre 不再报 dtype mismatch
  5. 尾块 case 能跑（t 不是 tm_seq 的整数倍）
  6. 近似模型标注（CFA / Sliding / Sparse / MLA RoPE 的 docstring 顶部标注 [近似模型]）

精度不在本测试范围内，仅保证“能构图、能 eval、能返回结果”。

TODO: 本测试文件导入的算子（cfa_attention / hc_pre / mla_prolog_quant /
sliding_window_attention / sparse_compress_flash_attention）尚未迁移到新的
ops/eng/<op>/a2a3/ 结构。迁移完成后需要更新下列 import 路径，并恢复测试运行。
"""

from __future__ import annotations

import inspect
import warnings

import pytest

from core.arch import ArchName, BuiltinHardwareTarget

pytest.skip(
    "DeepSeek V4 pypto migration test still references five operators that have "
    "not been migrated into the new ops/eng/<op>/a2a3 layout.",
    allow_module_level=True,
)

from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from ops.engineering_model.cv_fused_op.cfa_attention import EngCfaAttention
from ops.engineering_model.cv_fused_op.hc_pre import EngHcPre
from ops.engineering_model.cv_fused_op.mla_prolog_quant import EngMlaPrologQuant
from ops.engineering_model.cv_fused_op.sliding_window_attention import EngSlidingWindowAttention
from ops.engineering_model.cv_fused_op.sparse_compress_flash_attention import (
    EngSparseCompressFlashAttention,
)
from ops.engineering_model.dsl_kernels.deepseek_v4.cfa_attention import cfa_attention
from ops.engineering_model.dsl_kernels.deepseek_v4.hc_pre import hc_pre
from ops.engineering_model.dsl_kernels.deepseek_v4.mla_prolog_quant import mla_prolog_quant
from ops.engineering_model.dsl_kernels.deepseek_v4.sliding_window_attention import (
    sliding_window_attention_dsl,
)
from ops.engineering_model.dsl_kernels.deepseek_v4.sparse_compress_flash_attention import (
    sparse_compress_flash_attention_dsl,
)

ARC_CONFIG = BuiltinHardwareTarget(ArchName.N910B1)

# 近似模型算子清单：key=算子名, value=近似原因
# 后续做精度对齐时，这些算子需要单独评估搬运量/指令数量差异。
APPROXIMATION_OPS = {
    "cfa_attention": "paged gather 简化为连续 copy 等价",
    "sliding_window_attention": "block table 与 3-case 分支简化为连续 copy",
    "sparse_compress_flash_attention": "window/topk gather 简化为连续 copy 等价",
    "mla_prolog_quant": "RoPE 仅实现 rotate_half 核心语义，reshape/transpose 路径未建模",
}


# ---------------------------------------------------------------------------
# 1. Registry 不覆盖：3 个 attention OpType 各自独立
# ---------------------------------------------------------------------------
def test_registry_attention_optypes_do_not_override():
    """3 个 DeepSeek V4 attention 算子注册到各自专用 OpType，互不覆盖。"""
    assert op_registry.get_handler(OpType.CompressedFlashAttention, BackendType.ENG) is EngCfaAttention
    assert op_registry.get_handler(OpType.SlidingWindowAttention, BackendType.ENG) is EngSlidingWindowAttention
    assert (
        op_registry.get_handler(OpType.SparseCompressFlashAttention, BackendType.ENG)
        is EngSparseCompressFlashAttention
    )


def test_registry_mla_and_hc_pre_mappings():
    """MLA / hc_pre 也注册到对应 OpType。"""
    assert op_registry.get_handler(OpType.MultiHeadLatentAttention, BackendType.ENG) is EngMlaPrologQuant
    assert op_registry.get_handler(OpType.HcPre, BackendType.ENG) is EngHcPre


# ---------------------------------------------------------------------------
# 2. OpType.from_str 识别 PascalCase / snake_case 别名
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name,expected",
    [
        # CompressedFlashAttention alias
        ("CompressedFlashAttention", OpType.CompressedFlashAttention),
        ("NpuCfaAttention", OpType.CompressedFlashAttention),
        ("CfaAttention", OpType.CompressedFlashAttention),
        ("npu_cfa_attention", OpType.CompressedFlashAttention),
        ("cfa_attention", OpType.CompressedFlashAttention),
        # SlidingWindowAttention alias
        ("SlidingWindowAttention", OpType.SlidingWindowAttention),
        ("WinAttention", OpType.SlidingWindowAttention),
        ("sliding_window_attention", OpType.SlidingWindowAttention),
        ("win_attention", OpType.SlidingWindowAttention),
        # SparseCompressFlashAttention alias
        ("SparseCompressFlashAttention", OpType.SparseCompressFlashAttention),
        ("sparse_compress_flash_attention", OpType.SparseCompressFlashAttention),
    ],
)
def test_optype_from_str_supports_pascal_and_snake_case_aliases(name, expected):
    """OpType.from_str 同时支持 PascalCase 类名风格与历史 snake_case 名称。"""
    assert OpType.from_str(name) is expected


# ---------------------------------------------------------------------------
# 3. 五个算子都能 run，且 latency > 0
# ---------------------------------------------------------------------------
def _make_op_input(input_shapes, output_shapes, input_dtypes, output_dtypes, t_seq, tm_seq):
    return {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(
            ARC_CONFIG.arch, aic_core_num=24, aiv_core_num=24
        ),
        "input_dict": {"t": t_seq, "tm_seq": tm_seq},
    }


def _run_eng_op(cls, t_seq, tm_seq, in_shapes, out_shapes, dtypes_in=None, dtypes_out=None):
    in_dtypes = dtypes_in or [DType.BF16.name] * len(in_shapes)
    out_dtypes = dtypes_out or [DType.BF16.name] * len(out_shapes)
    op_input = _make_op_input(in_shapes, out_shapes, in_dtypes, out_dtypes, t_seq, tm_seq)
    op_input_obj = cls.op_input_convert(op_input)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = cls(op_input_obj).run()
    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    return result


def test_eng_hc_pre_runs_and_returns_positive_latency():
    """hc_pre 不再报 dtype mismatch，能返回 latency。"""
    result = _run_eng_op(
        EngHcPre,
        t_seq=128,
        tm_seq=128,
        in_shapes=[[128, 4, 4096]],
        out_shapes=[[128, 4096], [128, 4], [128, 4, 4]],
        dtypes_in=[DType.BF16.name, DType.FP32.name, DType.FP32.name, DType.FP32.name],
        dtypes_out=[DType.BF16.name, DType.FP32.name, DType.FP32.name],
    )
    assert result.latency > 0


def test_eng_mla_prolog_quant_runs_and_returns_positive_latency():
    result = _run_eng_op(
        EngMlaPrologQuant,
        t_seq=128,
        tm_seq=128,
        in_shapes=[[128, 4096]],
        out_shapes=[[128, 64, 512], [128, 512], [128, 1024], [128, 1]],
    )
    assert result.latency > 0


def test_eng_cfa_attention_runs_and_returns_positive_latency():
    result = _run_eng_op(
        EngCfaAttention,
        t_seq=128,
        tm_seq=128,
        in_shapes=[[128, 64, 512]],
        out_shapes=[[128, 64, 512]],
    )
    assert result.latency > 0


def test_eng_sliding_window_attention_runs_and_returns_positive_latency():
    result = _run_eng_op(
        EngSlidingWindowAttention,
        t_seq=128,
        tm_seq=128,
        in_shapes=[[128, 64, 512]],
        out_shapes=[[128, 64, 512]],
    )
    assert result.latency > 0


def test_eng_sparse_compress_flash_attention_runs_and_returns_positive_latency():
    result = _run_eng_op(
        EngSparseCompressFlashAttention,
        t_seq=128,
        tm_seq=128,
        in_shapes=[[128, 64, 512]],
        out_shapes=[[128, 64, 512]],
    )
    assert result.latency > 0


# ---------------------------------------------------------------------------
# 4. 尾块 case 能跑（t 不是 tm_seq 的整数倍）
# ---------------------------------------------------------------------------
def test_attention_ops_handle_tail_block_case():
    """3 个 attention 算子在 t 不是 tm_seq 整数倍时也能跑通（尾块处理）。"""
    # t=5, tm_seq=4 会产生尾块 t_len=1
    for cls, name in [
        (EngCfaAttention, "cfa"),
        (EngSlidingWindowAttention, "sliding"),
        (EngSparseCompressFlashAttention, "sparse"),
    ]:
        result = _run_eng_op(
            cls,
            t_seq=5,
            tm_seq=4,
            in_shapes=[[5, 64, 512]],
            out_shapes=[[5, 64, 512]],
        )
        assert result.latency > 0, f"{name} tail block case failed"


def test_mla_and_hc_pre_handle_tail_block_case():
    """mla_prolog_quant / hc_pre 在尾块也能跑。"""
    mla_result = _run_eng_op(
        EngMlaPrologQuant,
        t_seq=5,
        tm_seq=4,
        in_shapes=[[5, 4096]],
        out_shapes=[[5, 64, 512], [5, 512], [5, 1024], [5, 1]],
    )
    assert mla_result.latency > 0

    hc_result = _run_eng_op(
        EngHcPre,
        t_seq=5,
        tm_seq=4,
        in_shapes=[[5, 4, 4096]],
        out_shapes=[[5, 4096], [5, 4], [5, 4, 4]],
        dtypes_in=[DType.BF16.name, DType.FP32.name, DType.FP32.name, DType.FP32.name],
        dtypes_out=[DType.BF16.name, DType.FP32.name, DType.FP32.name],
    )
    assert hc_result.latency > 0


# ---------------------------------------------------------------------------
# 5. _set_mapping_config 不再残留（新 EngineeringOperator.run() 使用 core_mapping property）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "cls",
    [
        EngMlaPrologQuant,
        EngHcPre,
        EngCfaAttention,
        EngSlidingWindowAttention,
        EngSparseCompressFlashAttention,
    ],
)
def test_no_set_mapping_config_residue(cls):
    """5 个 pypto 迁移算子都不再定义 _set_mapping_config（旧接口残留）。"""
    assert not hasattr(cls, "_set_mapping_config"), (
        f"{cls.__name__} 仍残留 _set_mapping_config，新 EngineeringOperator.run() 只读 core_mapping property"
    )


# ---------------------------------------------------------------------------
# 6. 近似模型标注：DSL kernel docstring 顶部有 [近似模型] 标识
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dsl_func,op_name",
    [
        (cfa_attention, "cfa_attention"),
        (sliding_window_attention_dsl, "sliding_window_attention"),
        (sparse_compress_flash_attention_dsl, "sparse_compress_flash_attention"),
        (mla_prolog_quant, "mla_prolog_quant"),
    ],
)
def test_approximation_ops_have_docstring_marker(dsl_func, op_name):
    """近似模型算子的 DSL kernel 模块级 docstring 必须包含 [近似模型] 标识。

    避免后续做精度对齐时误把它当成已精确迁移版本。
    """
    module = inspect.getmodule(dsl_func)
    assert module is not None, f"cannot find module for {dsl_func.__name__}"
    docstring = inspect.getdoc(module) or ""
    assert "[近似模型]" in docstring, (
        f"{dsl_func.__name__} ({op_name}) 是近似模型，"
        f"DSL kernel 模块级 docstring 顶部必须标注 [近似模型]，"
        f"原因: {APPROXIMATION_OPS[op_name]}"
    )
