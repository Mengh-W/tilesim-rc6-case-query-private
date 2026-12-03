"""
PyTorch op -> tilesim mapping registry.

Single source of truth for:
  - Op classification: metadata / direct / composite / frontend_only
  - Direct mapping: PyTorch op name -> TileOpCode
  - Composite expansion: decompose into sub-ops (TileOpCode tuples)
  - aten alias: aten op name -> canonical name

STRICT MODE: Any op not in the registry will raise ValueError.
To support a new op, add it to DIRECT_MAP (direct) or EXPANSIONS (composite).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.common.log_format import logging

logger = logging.getLogger(__name__)


# ── Op Classification ──

class OpKind(Enum):
    METADATA = "metadata"     # Shape-only, no compute
    DIRECT = "direct"         # Maps to single TileOpCode
    COMPOSITE = "composite"   # Needs expansion into sub-ops
    FRONTEND_ONLY = "frontend_only"  # Recognized, but backend is not implemented


# Ops that only change shape/layout, no actual compute.
METADATA_OPS = frozenset({
    "view", "view_as", "reshape", "flatten", "faltten", "contiguous",
    "identity", "dropout", "alias", "lift_fresh_copy", "lift_fresh",
    # shape / layout / allocation without fill
    "chunk", "meshgrid", "select", "split", "split_with_sizes", "unsafe_split", "squeeze", "unsqueeze",
    "empty", "empty_like", "new_empty", "getitem",
    "unbind",  # split tensor along dim (data rearrangement, 0 compute)
    "scalar_tensor",
    # tensor utility — no compute
    "detach", "detach_", "slice", "diagonal",
    # complex view 家族：把最后维(2,实/虚)重解释为复数 / 反向展开，纯 view 无数据变换
    "view_as_complex", "view_as_real", "view_as_complex_copy", "view_as_real_copy",
})

# Ops recognized by the PyTorch frontend but not supported by the current THEO backend.
# NOTE: master 把 conv3d 归为 FRONTEND_ONLY（其 DIRECT_MAP 无 conv3d）；dev_zzh 侧有
# CONV3D 直接映射 + conv_op.py costmodel（im2col+GEMM proxy），支持更全，故 conv3d
# 不进 FRONTEND_ONLY，保留 DIRECT_MAP 的 "conv3d": TileOpCode.CONV3D。
FRONTEND_ONLY_OPS = frozenset()

APPROX_DIRECT_OPS = {
    "eye": "A2/A3 zero-fill plus diagonal scalar writes; latency models the full zero-fill and reports omitted scatter overhead",
    "arange": "A2/A3 range recurrence; integer latency uses explicit FP32 vector-profile proxies",
    "leaky_relu": "latency approximation: compare/select class",
    "relu6": "latency approximation: clamp(x,0,6); CANN arch35 kernel is VMAXS then VMINS (two VEC passes), billed as one RELU pass (slightly undercounted)",
    "rrelu_with_noise": "latency approximation: randomized leaky_relu",
    "log1p": "latency approximation: same instruction family as log",
    "log2": "latency approximation: same instruction family as log",
    "log10": "latency approximation: same instruction family as log",
    "cos": "Cos semantics; A2/A3 polynomial chain uses VADD profile proxies for RINT/FLOOR casts",
    "isinf": "latency approximation: elementwise predicate",
    "gt": "coarse model: strict greater as compare pass (VCMPV_GE proxy); value semantics (> vs >=) not distinguished in cost",
    "lt": "coarse model: strict less as compare pass (VCMPV_GE proxy, lt ≡ gt with swapped operands); value semantics (< vs <=) not distinguished in cost",
    "logical_and": "latency approximation: bool multiply proxy",
    "logical_or": "BOOL LogicalOr uses VOR semantics; latency uses the uncalibrated VADD vector-profile proxy",
    "nonzero": "latency approximation: non-zero index extraction (AICPU semantics) as one SELECT/VSEL pass over the input mask; output contraction K<=N not billed separately",
    "bitwise_and": "VAND semantics; latency uses the uncalibrated VMUL vector-profile proxy",
    "bitwise_and_": "VAND semantics; latency uses the uncalibrated VMUL vector-profile proxy; inplace self alias is preserved",
    "mul_": "inplace multiply; latency same as mul (elementwise pass)",
    "bitwise_not": "VNOT semantics; latency uses the uncalibrated VABS vector-profile proxy",
    "bitwise_or": "VOR semantics; latency uses the uncalibrated VADD vector-profile proxy",
    "bitwise_or_": "VOR semantics; latency uses the uncalibrated VADD vector-profile proxy; inplace self alias is preserved",
    "tril": "coarse model: tril as mask+select one pass (VSEL); mask index-compare generation pass not modeled separately",
    "triu": "coarse model: triu as upper-triangle mask+select one pass (VSEL); mask index-compare generation pass not modeled separately",
    "masked_fill_": "SELECT proxy for CANN Compare+Select+CopyOut; scalar-fill inplace cases preserve the self alias, but generic tensor-value broadcasting is not fully represented",
    "reflection_pad1d": "latency approximation: pad-like movement",
    "reflection_pad2d": "latency approximation: pad-like movement",
    "replication_pad1d": "latency approximation: pad-like movement",
    "replication_pad2d": "latency approximation: pad-like movement",
    "index": "approximation: advanced indexing as gather/data movement; does not model index broadcast, metadata, negative-index normalization, or bool/AICPU branches",
    "roll": "latency approximation: indexed movement",
    "median": "latency approximation: order statistic",
    "nanmedian": "latency approximation: order statistic",
    "kthvalue": "latency approximation: order statistic",
    "argsort": "coarse model: full sort with indices as SORT_INDICES radix counting loop (repeats*VCGADD/VSEL cycles, 趟数倍乘因子=dtype 字节数); dim carried explicitly; scatter 搬运未建模",
    "argmax": "coarse model: argmax as max-with-index single pass, cost data-volume driven (REDUCE_MAX); index side-channel cost not modeled separately",
    "linalg_solve_triangular": "coarse model: triangular solve as GEMM proxy (M=rows, K=n, N=rhs cols, FLOPs O(n²m)); real impl is AICPU sequential back-substitution, core/parallelism difference not modeled",
    "topk": "coarse model: top-k selection as TOPK; k/dim/largest/sorted carried explicitly in TileOp attrs; models AICore TopKV2 radix counting loop as repeats*VCGADD cycles (循环次数倍乘因子=dtype 字节数) plus sorted winner compare-swap; Histogram/Scatter 指令成本近似; AICPU 兜底按决策不建模",
    "sort": "coarse model: sort values and indices as SORT_INDICES",
    "cummin": "latency approximation: prefix min has cumsum-like scan structure",
    "floor": "latency approximation: same vector class as round",
    "adaptive_avg_pool2d": "latency approximation: windowed average as reduction",
    "adaptive_max_pool2d": "latency approximation: adaptive windowed max as reduction; exact per-window bounds and optional indices are not modeled",
    "max_pool3d": "latency approximation: windowed max as reduction",
    "adaptive_max_pool3d": "latency approximation: windowed max as reduction",
    "native_group_norm": "coarse model: group reduction + affine",
    "glu": "coarse model: split + sigmoid + multiply",
    "_pdist_forward": "latency approximation: pairwise distance elementwise core",
    "_linalg_slogdet": "latency approximation: determinant/log scalar core",
}

# FX graph ops to resolve through (their output is the same tensor).
RESOLVE_THROUGH_OPS = frozenset({"getattr"})

# aten op name -> canonical name (only ops whose aten name differs).
ATEN_ALIASES = {
    "relu_": "relu",
    "t": "transpose",
    "numpy_T": "transpose",
    "numpy_t": "transpose",
    "_unsafe_view": "view",
    "view_as": "view",
    "faltten": "flatten",
    "_softmax": "softmax",
    "_to_copy": "to",
    "lstm.input": "lstm",
    "lstm.data": "lstm",
    # Linux CPU inference may lower aten::lstm to this oneDNN-specific
    # implementation detail.  Keep the theoretical model backend-agnostic by
    # routing it through the same coarse LSTM expansion.
    "mkldnn_rnn_layer": "lstm",
    "rsub": "sub",
    "add_": "add",
    "multiply": "mul",
    "__and__": "bitwise_and",
    "__or__": "bitwise_or",
    "log2_": "log2",
    "copy": "clone",
    "diagonal_copy": "diagonal",
    "zero_": "zero",
    "detach_": "detach",
    "index_copy_": "index_copy",
    "index_add_": "index_add",
    # P0: pooling aten aliases
    "_adaptive_avg_pool2d": "adaptive_avg_pool2d",
    "_native_batch_norm_legit_no_training": "batch_norm",
    "_native_batch_norm_legit_functional": "batch_norm",
    "native_batch_norm": "batch_norm",
    "max_pool3d_with_indices": "max_pool3d",
    "adaptive_max_pool3d_with_indices": "max_pool3d",
    "cross_entropy": "cross_entropy_loss",
    "crossentropyloss": "cross_entropy_loss",
    "cross_entropy_loss_backward": "cross_entropy_loss_grad",
    "crossentropylossgrad": "cross_entropy_loss_grad",
    "MoeTokenUnpermute": "moe_token_unpermute",
    "aclnnMoeTokenUnpermute": "moe_token_unpermute",
    "moetokenunpermute": "moe_token_unpermute",
    "aclnnmoetokenunpermute": "moe_token_unpermute",
    "aclnn_moe_token_unpermute": "moe_token_unpermute",
    "MoeTokenUnpermuteGrad": "moe_token_unpermute_grad",
    "aclnnMoeTokenUnpermuteGrad": "moe_token_unpermute_grad",
    "moetokenunpermutegrad": "moe_token_unpermute_grad",
    "aclnnmoetokenunpermutegrad": "moe_token_unpermute_grad",
    "aclnn_moe_token_unpermute_grad": "moe_token_unpermute_grad",
    "MoeTokenPermuteGrad": "moe_token_permute_grad",
    "aclnnMoeTokenPermuteGrad": "moe_token_permute_grad",
    "moetokenpermutegrad": "moe_token_permute_grad",
    "aclnnmoetokenpermutegrad": "moe_token_permute_grad",
    "aclnn_moe_token_permute_grad": "moe_token_permute_grad",
    "QuantConvolution": "quant_convolution",
    "aclnnQuantConvolution": "quant_convolution",
    "quantconvolution": "quant_convolution",
    "aclnnquantconvolution": "quant_convolution",
    "aclnn_quant_convolution": "quant_convolution",
    "RepeatInterleave": "repeat_interleave",
    "RepeatInterLeave": "repeat_interleave",
    "aclnnRepeatInterleave": "repeat_interleave",
    "aclnnRepeatInterLeave": "repeat_interleave",
    "repeatinterleave": "repeat_interleave",
    "repeatinterleaveint": "repeat_interleave",
    "aclnnrepeatinterleave": "repeat_interleave",
    "aclnnrepeatinterleaveint": "repeat_interleave",
    "aclnn_repeat_interleave": "repeat_interleave",
    "aclnn_repeat_inter_leave": "repeat_interleave",
    "Scatter": "scatter",
    "aclnnScatter": "scatter",
    "scatter_": "scatter",
    "aclnnscatter": "scatter",
    "aclnn_scatter": "scatter",
    "InplaceScatter": "scatter",
    "aclnnInplaceScatter": "scatter",
    "aclnninplacescatter": "scatter",
    "aclnn_inplace_scatter": "scatter",
    "ScatterAdd": "scatter_add",
    "aclnnScatterAdd": "scatter_add",
    "scatter_add_": "scatter_add",
    "scatteradd": "scatter_add",
    "aclnnscatteradd": "scatter_add",
    "aclnn_scatter_add": "scatter_add",
    "SwiGluQuant": "swi_glu_quant",
    "aclnnSwiGluQuant": "swi_glu_quant",
    "swigluquant": "swi_glu_quant",
    "aclnnswigluquant": "swi_glu_quant",
    "aclnn_swi_glu_quant": "swi_glu_quant",
    "SwiGluQuantV2": "swi_glu_quant_v2",
    "aclnnSwiGluQuantV2": "swi_glu_quant_v2",
    "swigluquantv2": "swi_glu_quant_v2",
    "aclnnswigluquantv2": "swi_glu_quant_v2",
    "aclnn_swi_glu_quant_v2": "swi_glu_quant_v2",
    "Unique2": "unique2",
    "aclnnUnique2": "unique2",
    "unique2": "unique2",
    "aclnnunique2": "unique2",
    "aclnn_unique2": "unique2",
    "WeightQuantBatchMatmul": "weight_quant_batch_matmul",
    "WeightQuantBatchMamul": "weight_quant_batch_matmul",
    "WeightQuantBatchMatMul": "weight_quant_batch_matmul",
    "aclnnWeightQuantBatchMatmul": "weight_quant_batch_matmul",
    "aclnnWeightQuantBatchMamul": "weight_quant_batch_matmul",
    "aclnnWeightQuantBatchMatMul": "weight_quant_batch_matmul",
    "weightquantbatchmatmul": "weight_quant_batch_matmul",
    "weightquantbatchmamul": "weight_quant_batch_matmul",
    "aclnnweightquantbatchmatmul": "weight_quant_batch_matmul",
    "aclnnweightquantbatchmamul": "weight_quant_batch_matmul",
    "weight_quant_batch_matmul": "weight_quant_batch_matmul",
    "weight_quant_batch_mamul": "weight_quant_batch_matmul",
    "aclnn_weight_quant_batch_matmul": "weight_quant_batch_matmul",
    "aclnn_weight_quant_batch_mamul": "weight_quant_batch_matmul",
}

# ── Direct Op Mapping ──
# Maps PyTorch canonical op name -> TileOpCode

def _node_attr(node, name, pos, default=None):
    """Read an explicit attr from a traced node: keyword first, then positional
    ``_args`` (tensor positions are None placeholders)."""
    kwargs = getattr(node, "kwargs", {}) or {}
    if name in kwargs:
        return kwargs[name]
    args = kwargs.get("_args") or []
    if pos < len(args):
        return args[pos]
    return default


def _topk_attrs(node) -> dict:
    """topk 接口参数：k/dim/largest/sorted，显式携带进 TileOp attrs。"""
    k = _node_attr(node, "k", 1, default=None)
    dim = _node_attr(node, "dim", 2, default=-1)
    largest = _node_attr(node, "largest", 3, default=True)
    sorted_ = _node_attr(node, "sorted", 4, default=True)
    return {
        "k": k,
        "dim": dim,
        "largest": bool(largest) if largest is not None else True,
        "sorted": bool(sorted_) if sorted_ is not None else True,
    }


def _argsort_attrs(node) -> dict:
    """argsort 接口参数：dim/descending/stable，显式携带进 TileOp attrs。

    torch.argsort(input, dim=-1, descending=False, stable=False)：dim 决定
    行/内维划分（参与成本），descending/stable 为语义分支（成本中性）。
    """
    dim = _node_attr(node, "dim", 1, default=-1)
    descending = _node_attr(node, "descending", 2, default=False)
    stable = _node_attr(node, "stable", 3, default=False)
    return {
        "dim": dim,
        "descending": bool(descending) if descending is not None else False,
        "stable": bool(stable) if stable is not None else False,
    }


def _all_attrs(node) -> dict:
    """BOOL all 接口参数：单个 dim/keepdim，并按独立归约计费。"""
    kwargs = getattr(node, "kwargs", {}) or {}
    scalar_args = [arg for arg in (kwargs.get("_args") or []) if arg is not None]
    dim = kwargs.get("dim", scalar_args[0] if scalar_args else None)
    keepdim = kwargs.get(
        "keepdim",
        scalar_args[1] if len(scalar_args) > 1 else False,
    )
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise ValueError(
            f"aten.all modeling currently requires one integer dim, got {dim!r}"
        )
    return {
        "axis": dim,
        "keepdim": bool(keepdim),
        "independent_reductions": True,
    }


def _triu_attrs(node) -> dict:
    """triu 接口参数：上三角方向和 diagonal 偏移显式进入 MIR。"""
    diagonal = _node_attr(node, "diagonal", 1, default=0)
    if not isinstance(diagonal, int) or isinstance(diagonal, bool):
        raise ValueError(f"aten.triu requires an integer diagonal, got {diagonal!r}")
    return {"triangle": "upper", "diagonal": diagonal}


def _inplace_attrs(node) -> dict:
    return {"inplace": True}


def _masked_fill_attrs(node) -> dict:
    """Carry the fill value and inplace bit into MIR when it is scalar."""
    value = _node_attr(node, "value", 2, default=None)
    scalar = value if isinstance(value, (bool, int, float)) else None
    return {"inplace": True, "scalar": scalar}


def _fft_attrs(node, inverse) -> dict:
    """FFT/IFFT 接口参数：dim（变换轴）、s（输出长度，逆变换必需）、norm、inverse。

    dim/s 为 list（trace 给 tuple，转 list 过 AttrDef list 校验）；参与成本
    （决定蝶形趟数 Σlog2(L_i)），必须显式携带。

    aten._fft_r2c/_fft_c2r 的位置签名同为 (self, dim, normalization, last),
    其中 normalization 是 int 索引（0=backward, 1=ortho, 2=forward）。
    """
    _NORM = {0: "backward", 1: "ortho", 2: "forward"}
    dim = _node_attr(node, "dim", 1, default=None)
    norm = _node_attr(node, "norm", 2, default="backward")
    s = _node_attr(node, "s", 3, default=None) if inverse else None
    if not isinstance(norm, str):
        norm = _NORM.get(norm, "backward")
    return {
        "dim": list(dim) if isinstance(dim, (list, tuple)) else dim,
        # c2r 的 last_dim_size 是 int（仅末轴输出长度），包成单元素 list 过 AttrDef 校验
        "s": [s] if isinstance(s, int) else (list(s) if isinstance(s, (list, tuple)) else s),
        "norm": norm,
        "inverse": bool(inverse),
    }


def _elu_attrs(node) -> dict:
    """ELU 接口参数：alpha/scale/input_scale，显式携带进 TileOp attrs。"""
    kwargs = getattr(node, "kwargs", {}) or {}
    args = list(kwargs.get("_args") or [])

    def attr(name, index, default):
        return kwargs[name] if name in kwargs else (args[index] if index < len(args) else default)

    return {
        "alpha": attr("alpha", 0, 1.0),
        "scale": attr("scale", 1, 1.0),
        "input_scale": attr("input_scale", 2, 1.0),
    }


def _floor_divide_attrs(node) -> dict:
    """floor_divide 接口参数：scalar 除数（direct 建模要求显式标量 divisor）。"""
    kwargs = getattr(node, "kwargs", {}) or {}
    other = kwargs.get("other")
    args = list(kwargs.get("_args") or [])
    if other is None and args:
        # tracer 的 _args 用 None 占位 tensor 位置（如 [None, 2]），取第一个真实标量
        other = next(
            (a for a in args if isinstance(a, (int, float)) and not isinstance(a, bool)),
            None,
        )
    if not isinstance(other, (int, float)) or isinstance(other, bool):
        raise ValueError(
            "aten.floor_divide direct modeling currently requires an explicit scalar divisor"
        )
    return {"scalar": other}


def _nan_to_num_attrs(node) -> dict:
    """nan_to_num 接口参数：nan/posinf/neginf，显式携带进 TileOp attrs。"""
    kwargs = getattr(node, "kwargs", {}) or {}
    args = list(kwargs.get("_args") or [])

    def attr(name, index, default):
        return kwargs[name] if name in kwargs else (args[index] if index < len(args) else default)

    return {
        "nan": attr("nan", 0, 0.0),
        "posinf": attr("posinf", 1, None),
        "neginf": attr("neginf", 2, None),
    }


# DIRECT_MAP 算子的显式 attrs 提取器：op_name -> (node) -> attrs dict。
# direct 路径同样支持显式接口（如 topk 的 k/dim/largest/sorted），避免为
# 单 TileOp 引入 expansion 冗余。
DIRECT_OP_ATTRS = {
    "topk": _topk_attrs,
    "argsort": _argsort_attrs,
    "all": _all_attrs,
    "triu": _triu_attrs,
    "bitwise_and_": _inplace_attrs,
    "mul_": _inplace_attrs,
    "bitwise_or_": _inplace_attrs,
    "masked_fill_": _masked_fill_attrs,
    "fft": lambda n: _fft_attrs(n, False),
    "rfft": lambda n: _fft_attrs(n, False),
    "fft2": lambda n: _fft_attrs(n, False),
    "rfft2": lambda n: _fft_attrs(n, False),
    "fftn": lambda n: _fft_attrs(n, False),
    "rfftn": lambda n: _fft_attrs(n, False),
    "fft_rfft2": lambda n: _fft_attrs(n, False),
    "_fft_r2c": lambda n: _fft_attrs(n, False),
    "ifft": lambda n: _fft_attrs(n, True),
    "irfft": lambda n: _fft_attrs(n, True),
    "ifft2": lambda n: _fft_attrs(n, True),
    "irfft2": lambda n: _fft_attrs(n, True),
    "ifftn": lambda n: _fft_attrs(n, True),
    "irfftn": lambda n: _fft_attrs(n, True),
    "fft_irfft2": lambda n: _fft_attrs(n, True),
    "_fft_c2r": lambda n: _fft_attrs(n, True),
    # 并入自 dev_zzp 的 _direct_op_attrs（原函数式分支拆成独立提取器）
    "elu": _elu_attrs,
    "floor_divide": _floor_divide_attrs,
    "nan_to_num": _nan_to_num_attrs,
}


DIRECT_MAP = {
    # Linear algebra
    "matmul": TileOpCode.GEMM,
    "mm": TileOpCode.GEMM,
    # Native Torch INT8 x INT8 -> INT32; retain operand and accumulator dtypes.
    "_int_mm": TileOpCode.GEMM,
    "bmm": TileOpCode.GEMM,
    "linear": TileOpCode.GEMM,
    "addmm": TileOpCode.GEMM,
    "conv3d": TileOpCode.CONV3D,
    "conv_transpose2d": TileOpCode.CONV_TRANSPOSE2D,
    "linalg_solve_triangular": TileOpCode.GEMM,

    # Binary elementwise
    "add": TileOpCode.ADD,
    "sub": TileOpCode.SUB,
    # mul 走 composite expansion（mul.py 携带 tensor/scalar 语义，direct 会丢 scalar 乘数）
    "div": TileOpCode.DIV,

    # Unary elementwise
    "relu": TileOpCode.RELU,
    "leaky_relu": TileOpCode.RELU,  # latency approximation: compare/select class
    "rrelu_with_noise": TileOpCode.RELU,  # latency approximation: randomized leaky_relu
    "relu6": TileOpCode.RELU,  # latency approximation: clamp(x,0,6); CANN arch35 kernel is VMAXS then VMINS (two VEC passes), billed as one RELU pass
    "abs": TileOpCode.ABS,
    "exp": TileOpCode.EXP,
    "tanh": TileOpCode.EXP,  # CCE: 非原生, 高层API=MULS(×2)+EXP+ADDS+SUB+DIV; 近似按EXP主导cycle
    "cos": TileOpCode.COS,
    "sin": TileOpCode.SIN,
    "log": TileOpCode.LOG,
    "log1p": TileOpCode.LOG,  # latency approximation: same instruction family as log
    "log2": TileOpCode.LOG,  # latency approximation: same instruction family as log
    "log10": TileOpCode.LOG,  # latency approximation: same instruction family as log
    "sqrt": TileOpCode.SQRT,
    "rsqrt": TileOpCode.RSQRT,
    "to": TileOpCode.CAST,
    "nan_to_num": TileOpCode.NAN_TO_NUM,
    "floor_divide": TileOpCode.FLOOR_DIVIDE,
    "elu": TileOpCode.ELU,

    # Comparison
    "ne": TileOpCode.NOT_EQUAL,
    "eq": TileOpCode.EQUAL,
    "ge": TileOpCode.GREATER_EQUAL,
    "gt": TileOpCode.GREATER,
    "le": TileOpCode.LESS_EQUAL,
    "lt": TileOpCode.LESS,
    "isinf": TileOpCode.NOT_EQUAL,  # latency approximation: elementwise predicate
    "logical_and": TileOpCode.MUL,  # bool latency approximation
    "logical_or": TileOpCode.BITWISE_OR,
    "logical_xor": TileOpCode.NOT_EQUAL,
    "bitwise_and": TileOpCode.BITWISE_AND,
    "bitwise_and_": TileOpCode.BITWISE_AND,
    "mul_": TileOpCode.MUL,
    "bitwise_or": TileOpCode.BITWISE_OR,
    "bitwise_or_": TileOpCode.BITWISE_OR,
    "bitwise_not": TileOpCode.BITWISE_NOT,
    "where": TileOpCode.SELECT,
    # nonzero = 非零索引提取（AICPU 语义）；latency 按 SELECT 一趟 VSEL 计费
    # （workload 取输入 shape = 掩码扫描），输出收缩 K<=N 不单独计费。
    # nonzero_numpy = torch.export 对 as_tuple=True 的分解名，语义同 nonzero。
    "nonzero": TileOpCode.SELECT,
    "nonzero_numpy": TileOpCode.SELECT,

    # Layout
    "transpose": TileOpCode.TRANSPOSE,
    "permute": TileOpCode.PERMUTE,
    "expand": TileOpCode.EXPAND,
    "repeat": TileOpCode.BROADCAST,
    # masked_fill = where(mask != 0, value, x)：CANN kernel 为 Compare+Select+CopyOut
    # 全量逐元素 pass；按 SELECT(1 趟 VSEL) 计费，与 where 同口径。
    # (dev_zzh 侧 31d229a 由 VIEW 改为 SELECT；master 仍是旧 VIEW 近似)
    # repeat_interleave 走 master 的 gather expansion(更准, 建模真实数据物化), 不在此映射.
    "masked_fill": TileOpCode.SELECT,
    # Same vector-select cost; the IR builder preserves self aliasing.
    "masked_fill_": TileOpCode.SELECT,
    "pad": TileOpCode.PAD,
    "constant_pad_nd": TileOpCode.PAD,
    "reflection_pad1d": TileOpCode.PAD,  # latency approximation
    "reflection_pad2d": TileOpCode.PAD,  # latency approximation
    "replication_pad1d": TileOpCode.PAD,  # latency approximation
    "replication_pad2d": TileOpCode.PAD,  # latency approximation
    "gather": TileOpCode.GATHER,
    "index": TileOpCode.INDEX_GATHER,
    "index_select": TileOpCode.INDEX_GATHER,
    "index_copy": TileOpCode.INDEX_PUT,
    "index_copy_": TileOpCode.INDEX_PUT,
    "index_put": TileOpCode.INDEX_PUT,
    "index_put_": TileOpCode.INDEX_PUT,
    "tril": TileOpCode.SELECT,
    "triu": TileOpCode.SELECT,
    "histc": TileOpCode.INDEX_PUT,  # CCE: TScatter (scatter-add 到 bins)
    "embedding_dense_backward": TileOpCode.INDEX_PUT,  # scatter-add grad to weight
    "argsort": TileOpCode.SORT_INDICES,
    "fft": TileOpCode.FFT,
    "rfft": TileOpCode.FFT,
    "fft2": TileOpCode.FFT,
    "rfft2": TileOpCode.FFT,
    "fftn": TileOpCode.FFT,
    "rfftn": TileOpCode.FFT,
    "fft_rfft2": TileOpCode.FFT,
    "_fft_r2c": TileOpCode.FFT,
    "ifft": TileOpCode.FFT,
    "irfft": TileOpCode.FFT,
    "ifft2": TileOpCode.FFT,
    "irfft2": TileOpCode.FFT,
    "ifftn": TileOpCode.FFT,
    "irfftn": TileOpCode.FFT,
    "fft_irfft2": TileOpCode.FFT,
    "_fft_c2r": TileOpCode.FFT,
    "sort": TileOpCode.SORT_INDICES,  # coarse model: values + indices sort
    "roll": TileOpCode.GATHER,  # latency approximation: indexed movement
    "cat": TileOpCode.ASSEMBLE,
    "stack": TileOpCode.ASSEMBLE,  # CCE: TCopy 多段拼接, 内存搬运无计算
    "diag_embed": TileOpCode.ASSEMBLE,
    "arange": TileOpCode.RANGE,
    "eye": TileOpCode.EYE,
    "range": TileOpCode.RANGE,
    "randint": TileOpCode.RANDOM_UNIFORM,
    "randperm": TileOpCode.RANDOM_UNIFORM,
    # master 增量（按合并决策保留 DIRECT 映射）：slice_scatter/zeros 走 direct。
    # 其余同名项（zeros_like/ones/ones_like/zero/zero_/multiply）仍走 composite
    # expansion（其 expansion 携带 scalar fill 值/inplace 标记，direct 会丢）。
    "slice_scatter": TileOpCode.INDEX_PUT,
    "zeros": TileOpCode.VEC_DUP,
    "full": TileOpCode.VEC_DUP,
    "full_like": TileOpCode.VEC_DUP,
    "fill": TileOpCode.VEC_DUP,

    # Reduction
    "sum": TileOpCode.REDUCE_SUM,
    "max": TileOpCode.REDUCE_MAX,
    "min": TileOpCode.REDUCE_MIN,
    "any": TileOpCode.REDUCE_MAX,  # logical OR reduce == max over bool {0,1}; dim via kwargs, cost is data-volume driven
    "all": TileOpCode.REDUCE_MIN,  # logical AND reduce == min over bool {0,1}; attrs preserve dim/keepdim and row count
    "maximum": TileOpCode.MAX,
    "minimum": TileOpCode.MIN,
    "amax": TileOpCode.REDUCE_MAX,  # reduce max along axis
    "argmax": TileOpCode.REDUCE_MAX,  # max-with-index single pass; cost data-volume driven
    "topk": TileOpCode.TOPK,
    "median": TileOpCode.TOPK,  # latency approximation: order statistic
    "nanmedian": TileOpCode.TOPK,
    "kthvalue": TileOpCode.TOPK,
    "cumsum": TileOpCode.CUMSUM,
    "cummin": TileOpCode.CUMSUM,  # latency approximation: prefix min has cumsum-like scan structure
    "round": TileOpCode.ROUND,
    "floor": TileOpCode.ROUND,  # latency approximation: same vector class
    # pow 走 composite expansion（pow.py 携带 exponent/scalar 语义）

    # P0: pooling (windowed reduction)
    "adaptive_avg_pool2d": TileOpCode.REDUCE_SUM,  # latency approximation: windowed average
    "max_pool3d": TileOpCode.REDUCE_MAX,  # latency approximation: windowed max
    "adaptive_max_pool3d": TileOpCode.REDUCE_MAX,
    "native_group_norm": TileOpCode.REDUCE_SUM,  # coarse model: group reduction + affine
    "glu": TileOpCode.MUL,  # coarse model: split + sigmoid + multiply
    "_pdist_forward": TileOpCode.SUB,  # latency approximation: pairwise distance elementwise core
    "_linalg_slogdet": TileOpCode.LOG,  # latency approximation: determinant/log scalar core
}

# ── Op Mapping Result ──

@dataclass
class OpMapping:
    """Result of mapping a single PyTorch op to tilesim constructs."""
    tile_op: Optional[TileOpCode] = None
    input_memloc: MemLoc = MemLoc.GM
    output_memloc: MemLoc = MemLoc.GM
    is_expanded: bool = False
    sub_ops: list = field(default_factory=list)
    config: dict = field(default_factory=dict)
    support_level: str = "semantic"
    approx_reason: Optional[str] = None


# ── Composite Op Expansion ──



# Import expansion registry (auto-populated by @register_expansion decorators).
from core.frontend.adaptor.pytorch.expansions import EXPANSIONS  # noqa: E402


# ── Registry API ──

def classify_op(op_name: str) -> Optional[OpKind]:
    """Classify an op by its canonical name."""
    if op_name in METADATA_OPS:
        return OpKind.METADATA
    if op_name in FRONTEND_ONLY_OPS:
        return OpKind.FRONTEND_ONLY
    if op_name in DIRECT_MAP:
        return OpKind.DIRECT
    if op_name in EXPANSIONS:
        return OpKind.COMPOSITE
    return None


def normalize_aten_name(aten_name: str) -> str:
    """Normalize an aten op name to canonical name."""
    name = str(aten_name)
    if name.startswith("aten::"):
        name = name[6:]
    if name.startswith("aten."):
        name = name[5:]
    parts = name.split(".")
    if len(parts) > 1 and parts[-1] in {"default", "Tensor", "Scalar", "out", "int", "float", "bool"}:
        name = ".".join(parts[:-1])
    return ATEN_ALIASES.get(name, name)


def _gelu_approximate(node) -> str:
    """Read aten.gelu's approximate attribute from exported or FX nodes."""
    kwargs = getattr(node, "kwargs", {}) or {}
    approximate = kwargs.get("approximate")
    if approximate is None:
        args = kwargs.get("_args") or []
        approximate = args[0] if args else "none"
    return str(approximate).lower()


def _direct_div_mapping(node, dtype_expr, input_names) -> OpMapping:
    """Resolve mutually exclusive ATen div overloads without an expansion."""
    kwargs = getattr(node, "kwargs", {}) or {}
    args = list(kwargs.get("_args") or [])
    rounding_mode = kwargs.get("rounding_mode")
    if rounding_mode not in {None, "floor"}:
        raise ValueError(
            f"Unsupported aten.div rounding_mode={rounding_mode!r}; "
            "the theoretical model supports None and 'floor'."
        )
    other = kwargs.get("other")
    if other is None and args:
        # tracer 的 _args 用 None 占位 tensor 位置（如 [None, 2]），取第一个真实标量
        other = next(
            (a for a in args if isinstance(a, (int, float)) and not isinstance(a, bool)),
            None,
        )
    scalar = other if isinstance(other, (int, float)) and not isinstance(other, bool) else None

    if rounding_mode == "floor":
        if dtype_expr != DType.INT64 or len(input_names) != 1 or scalar is None:
            raise ValueError(
                "aten.div rounding_mode='floor' direct modeling currently supports "
                "the audited INT64 tensor/scalar interface"
            )
        return OpMapping(
            tile_op=TileOpCode.FLOOR_DIVIDE,
            input_memloc=MemLoc.GM,
            output_memloc=MemLoc.GM,
            config={"scalar": scalar},
            support_level="semantic",
        )
    if len(input_names) >= 2:
        return OpMapping(
            tile_op=TileOpCode.DIV,
            input_memloc=MemLoc.GM,
            output_memloc=MemLoc.GM,
            support_level="semantic",
        )
    if len(input_names) == 1 and scalar is not None:
        return OpMapping(
            tile_op=TileOpCode.DIVS,
            input_memloc=MemLoc.GM,
            output_memloc=MemLoc.GM,
            config={"scalar": scalar},
            support_level="semantic",
        )
    raise ValueError("aten.div requires a tensor divisor or an explicit scalar divisor")


def _replicate_pad3d_padding(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    padding = kwargs.get("padding", kwargs.get("pad"))
    if padding is None:
        args = kwargs.get("_args") or []
        padding = args[0] if args else None
    if isinstance(padding, int):
        return (padding,) * 6
    if isinstance(padding, (list, tuple)) and len(padding) == 6:
        return tuple(padding)
    return None


def _is_replicate_pad3d(pt_op_name: str, node) -> bool:
    if pt_op_name == "replication_pad3d":
        return _replicate_pad3d_padding(node) is not None
    if pt_op_name != "pad":
        return False
    kwargs = getattr(node, "kwargs", {}) or {}
    mode = kwargs.get("mode")
    if mode is None:
        args = kwargs.get("_args") or []
        mode = args[1] if len(args) > 1 else None
    return mode == "replicate" and _replicate_pad3d_padding(node) is not None


def map_op(pt_op_name: str, node, dtype_expr, shape_expr, input_names, output_name,
           strict: bool = True) -> OpMapping:
    """
    Map a PyTorch operation to tilesim constructs.

    Args:
        pt_op_name: Canonical PyTorch op name.
        strict: If True (default), raises ValueError for unmapped ops.
                If False, logs a warning and returns OpMapping(tile_op=None).

    To support a new op, either:
    1. Add a direct mapping in DIRECT_MAP above, or
    2. Add a composite expansion in EXPANSIONS above.
    """
    # 1. Recognized op whose backend path is not implemented yet.
    if pt_op_name in FRONTEND_ONLY_OPS:
        hint = (
            f"PyTorch op '{pt_op_name}' is recognized by the frontend, "
            "but the tilesim THEO backend does not implement its TileOp costmodel yet. "
            "Use decomposition/custom reference when available, or add a backend model."
        )
        if strict:
            raise ValueError(hint)
        logger.warning(hint)
        return OpMapping(tile_op=None, input_memloc=MemLoc.GM, output_memloc=MemLoc.GM,
                         support_level="frontend_only")

    # 2. Specialize exported ``aten.pad(..., mode="replicate")`` 3D cases and
    # legacy ``replication_pad3d`` nodes into the semantic expansion. Generic
    # pad modes keep the direct PAD approximation below.
    if _is_replicate_pad3d(pt_op_name, node):
        sub_ops = EXPANSIONS["replication_pad3d"](node, input_names, output_name, dtype_expr, shape_expr)
        return OpMapping(is_expanded=True, sub_ops=sub_ops)

    # 3. Direct mapping
    if pt_op_name == "div":
        return _direct_div_mapping(node, dtype_expr, input_names)
    tile_op = DIRECT_MAP.get(pt_op_name)
    if tile_op is not None:
        # BOOL all is exactly a REDUCE_MIN over {0,1}.  Numeric all first needs
        # an explicit nonzero comparison, which is a different op chain.
        if pt_op_name == "all":
            input_dtypes = list(getattr(node, "input_dtypes", []) or [])
            if input_dtypes and input_dtypes[0] != DType.BOOL:
                hint = (
                    "PyTorch all with non-BOOL input requires an explicit nonzero "
                    "comparison before logical-AND reduction; only the BOOL input "
                    "path is currently modeled."
                )
                if strict:
                    raise ValueError(hint)
                logger.warning(hint)
                return OpMapping(
                    tile_op=None,
                    input_memloc=MemLoc.GM,
                    output_memloc=MemLoc.GM,
                    support_level="frontend_only",
                )
        # PyTorch logical_or accepts numeric inputs by first comparing each
        # operand with zero.  The current golden path is BOOL -> BOOL, which is
        # exactly one VOR pass; do not silently reuse bitwise semantics for the
        # longer numeric Compare+Or path.
        if pt_op_name == "logical_or":
            input_dtypes = list(getattr(node, "input_dtypes", []) or [])
            if input_dtypes and any(dtype != DType.BOOL for dtype in input_dtypes[:2]):
                hint = (
                    "PyTorch logical_or with non-BOOL inputs requires explicit "
                    "nonzero comparisons before OR; only the BOOL input path is "
                    "currently modeled."
                )
                if strict:
                    raise ValueError(hint)
                logger.warning(hint)
                return OpMapping(
                    tile_op=None,
                    input_memloc=MemLoc.GM,
                    output_memloc=MemLoc.GM,
                    support_level="frontend_only",
                )
        # aten.max 是多 overload：单输入（dim 可选）为归约 REDUCE_MAX；
        # 双张量输入（torch.max(a, b)）为逐元素 MAX，不能归约。
        if pt_op_name == "max" and len(getattr(node, "inputs", []) or []) >= 2:
            tile_op = TileOpCode.MAX
        approx_reason = APPROX_DIRECT_OPS.get(pt_op_name)
        if pt_op_name == "elu" and dtype_expr == DType.BF16:
            approx_reason = (
                "A2/A3 ELU source supports FP16/FP32; BF16 is modeled through an "
                "explicit BF16-to-FP32 profile proxy"
            )
        attrs_extractor = DIRECT_OP_ATTRS.get(pt_op_name)
        return OpMapping(
            tile_op=tile_op,
            input_memloc=MemLoc.GM,
            output_memloc=MemLoc.GM,
            support_level="approx" if approx_reason else "semantic",
            approx_reason=approx_reason,
            config=attrs_extractor(node) if attrs_extractor else {},
        )

    # 4. Composite expansion
    if pt_op_name in EXPANSIONS:
        sub_ops = EXPANSIONS[pt_op_name](node, input_names, output_name, dtype_expr, shape_expr)
        if pt_op_name == "flip":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "exact flip axis semantics with an indexed full-tensor GATHER cost proxy; "
                    "does not model the A5 ReverseV2 SIMD/SIMT/tensor-move tiling branches or "
                    "their irregular-address overhead"
                ),
            )
        if pt_op_name == "diag":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "exact aten.diag rank/offset/shape semantics; 1D DiagFlat is priced as "
                    "a fused full-output indexed write and 2D DiagV2 as an output-sized "
                    "indexed gather, without CANN tiling and irregular-address overhead"
                ),
            )
        if pt_op_name == "adaptive_avg_pool1d":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "exact adaptive 1D window-size workload and per-window normalization; "
                    "equal-size windows are reordered/grouped as a zero-cost logical view, "
                    "and CANN layout/tiling branches are not modeled"
                ),
            )
        if pt_op_name == "instance_norm":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "exact input-statistics InstanceNorm formula for the audited no-affine "
                    "golden path; latency is a two-pass reduction/elementwise proxy because "
                    "only the fused A5 full-reduce/Welford CANN source is available"
                ),
            )
        if pt_op_name == "group_norm":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "exact no-affine GroupNorm formula and explicit num_groups/eps geometry; "
                    "sum and square-sum reductions plus FP32 normalization approximate the "
                    "A2/A3 scalar/Kahan accumulation kernel without its fused scan, tiling, "
                    "or data-movement overhead"
                ),
            )
        if pt_op_name == "tanh_":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "exact tanh semantics via a stable exponential identity; latency proxy does "
                    "not model the A5 kernel's small-value polynomial, saturation, and sign branches"
                ),
            )
        if pt_op_name == "logsumexp":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "stable max+exp+sum+log expansion matches logsumexp semantics; "
                    "CANN ReduceLogSumExp is fused, so vector instruction cost is a decomposition proxy"
                ),
            )
        if pt_op_name == "remainder":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "A2/A3 INT64 remainder uses VMOD; TileSim preserves remainder semantics "
                    "and the scalar divisor but uses one FP32 VDIV vector-profile proxy because "
                    "VMOD has no calibrated profile"
                ),
            )
        if pt_op_name == "gelu":
            approximate = _gelu_approximate(node)
            if approximate not in {"none", "tanh"}:
                raise ValueError(
                    f"Unsupported aten.gelu approximate={approximate!r}; expected 'none' or 'tanh'."
                )
            if approximate == "none":
                return OpMapping(
                    is_expanded=True,
                    sub_ops=sub_ops,
                    support_level="approx",
                    approx_reason=(
                        "latency approximation: PyTorch erf GELU is modeled with the CANN tanh "
                        "instruction chain because TileSim has no ERF costmodel"
                    ),
                )
            return OpMapping(is_expanded=True, sub_ops=sub_ops, support_level="semantic")
        if pt_op_name in {"convolution", "conv1d", "conv2d"}:
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: im2col/view plus cube GEMM proxy; does not model exact "
                    "padding/dilation/groups/transposed/depthwise/layout/tiling branches"
                ),
            )
        if pt_op_name == "avg_pool3d":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: 3D pooling window reduce_sum plus divisor scaling; "
                    "does not model exact boundary divisor, layout transpose, or CANN tiling branches"
                ),
            )
        if pt_op_name == "adaptive_avg_pool2d":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: adaptive 2D pooling window reduce_sum plus representative "
                    "divisor scaling; non-uniform adaptive windows collapsed to one divisor, "
                    "boundary/tiling branches not modeled"
                ),
            )
        if pt_op_name == "adaptive_max_pool2d":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: adaptive 2D pooling window REDUCE_MAX; exact non-uniform "
                    "window bounds, argmax/index output, boundary and tiling branches not modeled"
                ),
            )
        if pt_op_name == "avg_pool3d_backward":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason="approximation: clear + scale + distribute + scatter write",
            )
        if pt_op_name == "adaptive_max_pool3d_backward":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: zero grad_input, decode indices, select grad_output, "
                    "scatter/atomic-add by max indices"
                ),
            )
        if pt_op_name == "convolution_backward":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: outputMask-aware dx/dw cube GEMM proxies plus "
                    "gradBias reduce_sum; does not model exact im2col/index/layout branches"
                ),
            )
        if pt_op_name == "quant_convolution":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: aclnnQuantConvolution as convolution GEMM proxy plus bias, "
                    "per-channel scale, optional round, and cast; does not model exact "
                    "ExtendConv2D/QuantConv3D/Conv3dV2 L0 branch selection, offsetx padding materialization, "
                    "float8/hifloat8 decode, layout transforms, or CANN tiling/fixpipe details"
                ),
            )
        if pt_op_name == "repeat_interleave":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: repeat_interleave as generated source indices plus gather; "
                    "scalar repeats uses floor-div index generation, tensor repeats records "
                    "cumsum/searchsorted semantics but does not exactly model searchsorted, "
                    "RepeatInterleaveV2 branch selection, bool cast, empty fast paths, or viewcopy shortcuts"
                ),
            )
        if pt_op_name in {"scatter", "scatter_"}:
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: aclnnScatter as copy plus INDEX_PUT; models replace/add as indexed "
                    "writes/accumulate flag but does not exactly model duplicate-index ordering, mul/max/min/mean "
                    "reductions, ScatterElementsNoTranspose/ScatterAddWithSorted/ScatterUpdate branch selection, "
                    "LinearIndex conversion, transpose routes, empty-index fast paths, or dtype cast branches"
                ),
            )
        if pt_op_name in {"scatter_add", "scatter_add_"}:
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: aclnnScatterAdd as copy plus INDEX_PUT(accumulate=True); "
                    "models torch.scatter_add/aclnnScatterAdd includeSelf=true add semantics, but does not "
                    "exactly model duplicate-index ordering/determinism, ScatterAddWithSorted/ScatterElements "
                    "branch selection, LinearIndex conversion, transpose routes, empty-index fast paths, "
                    "or dtype cast branches"
                ),
            )
        if pt_op_name in {"swi_glu_quant", "swi_glu_quant_v2"}:
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: aclnnSwiGluQuantV2 as split A/B, Swish(A)*B, smooth scale, "
                    "dynamic row_max quant or static offset quant; records activateLeft/groupListType/dstType, "
                    "but does not exactly model MoE row-to-group conversion, count-vs-cumsum prefix handling, "
                    "per-tensor/per-channel kernel templates, int4 packing, workspace tiling, or exact cast "
                    "rounding pipeline"
                ),
            )
        if pt_op_name == "unique2":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: aclnnUnique2 as flatten, sort, adjacent boundary, prefix unique id, "
                    "compact values, optional inverse scatter, and optional segment count; does not exactly "
                    "model dynamic unique output length, AICPU UniqueWithCountsAndSorting, AICore "
                    "UniqueConsecutive/AdjacentDifference details, zero/+0/-0 behavior, sorted=false "
                    "ordering differences, or shape-dependent output meaningfulness"
                ),
            )
        if pt_op_name == "weight_quant_batch_matmul":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: aclnnWeightQuantBatchMatmul as cast/dequantize x2, optional addOffset/mulScale, "
                    "GEMM or batch GEMM, optional bias, and final cast; does not exactly model deprecated API "
                    "fixpipe branch for M<=64, packed uint64 deqScale/diagonalMatrix details, MatMulNd vs "
                    "BatchMatmul branch selection, non-contiguous transpose-only handling, empty tensor fill path, "
                    "or exact output quantization/fixpipe rounding"
                ),
            )
        if pt_op_name == "lstm":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: single-layer aten.lstm.input as two full-workload gate GEMMs "
                    "plus explicit sigmoid/tanh and cell/hidden-state updates; preserves the input "
                    "dtype and all three outputs, but aggregates time-step recurrence and does not "
                    "model dropout, multi-layer/bidirectional execution, recurrence scheduling, "
                    "or exact fused CANN kernel branches"
                ),
            )
        if pt_op_name == "im2col":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: sliding-window im2col materialization as one indexed gather; "
                    "does not model exact AIV branch selection, index generation, or padding copy micro-ops"
                ),
            )
        if pt_op_name == "col2im":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: im2col backward/col2im as zero-init plus indexed scatter-add; "
                    "does not model exact overlap index generation, atomic/add scheduling, or kernel tiling branches"
                ),
            )
        if pt_op_name == "cross_entropy_loss":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: 2D logits/index-target cross entropy loss main output; "
                    "ignore_index masking, zloss/logProbOut multi-output ACLNN contract, and all CANN tiling branches "
                    "are not modeled exactly"
                ),
            )
        if pt_op_name == "cross_entropy_loss_grad":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: fused CrossEntropyLossGrad explicit route only; models "
                    "exp(log_prob) * nll_grad minus target one-hot nll_grad, but does not "
                    "alias PyTorch's decomposed nll_loss_backward/_log_softmax_backward_data path or "
                    "exact ignore_index/zloss/label_smoothing branches"
                ),
            )
        if pt_op_name in {"index_add", "index_add_"}:
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: copy self, optional source*alpha, and indexed accumulate; "
                    "does not model exact duplicate-index ordering, deterministic/sort/SIMD/SIMT branches, "
                    "AICPU fallback, or in-place aliasing side effects"
                ),
            )
        if pt_op_name == "moe_token_permute_grad":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: indexSelect + reshape + top-k reduce_sum for aclnnMoeTokenPermuteGrad; "
                    "does not model padded/out-of-range index filtering, hidden-dimension split scheduling, "
                    "dtype cast micro-ops, or CANN tiling branches"
                ),
            )
        if pt_op_name == "moe_token_unpermute":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: gather + optional probs multiply + top-k reduce_sum for aclnnMoeTokenUnpermute; "
                    "does not model paddedMode/restoreShape, out-of-range index filtering, hidden-dimension split "
                    "scheduling, dtype cast micro-ops, or CANN product-specific fallback branches"
                ),
            )
        if pt_op_name == "moe_token_unpermute_grad":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "approximation: scatter permuted token gradients and optional probsGrad hidden reduce for "
                    "aclnnMoeTokenUnpermuteGrad; does not model paddedMode/restoreShape, out-of-range index "
                    "filtering, hidden split scheduling, dtype cast micro-ops, or CANN product-specific fallback branches"
                ),
            )
        if pt_op_name == "randn":
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "A5 Philox plus Box-Muller normal-generation semantics; latency models the "
                    "Box-Muller vector chain but omits uncalibrated Philox and data-movement cost"
                ),
            )
        if pt_op_name in {"uniform", "uniform_"}:
            return OpMapping(
                is_expanded=True,
                sub_ops=sub_ops,
                support_level="approx",
                approx_reason=(
                    "continuous-uniform fill semantics with explicit from/to/generator attrs; "
                    "latency models FP32 range scaling but omits uncalibrated Philox, integer-to-float, "
                    "dtype-conversion, and data-movement cost"
                ),
            )
        return OpMapping(is_expanded=True, sub_ops=sub_ops)

    # 5. Unknown op
    hint = f"Unsupported PyTorch op: '{pt_op_name}'.\n"
    hint += f"To fix, determine which category it belongs to:\n"

    # Check if it might be an aten alias (contains dots or underscores)
    if "." in pt_op_name or pt_op_name.startswith("_"):
        hint += (f"  - Looks like an aten/internal op. "
                 f"Check ATEN_ALIASES to see if it needs an alias: {dict(ATEN_ALIASES)}\n")
    else:
        hint += (f"  - If it only changes shape/layout (no compute), "
                 f"add to METADATA_OPS: {sorted(METADATA_OPS)}\n"
                 f"  - If it's a FX graph helper (getattr/getitem), "
                 f"add to RESOLVE_THROUGH_OPS: {sorted(RESOLVE_THROUGH_OPS)}\n"
                 f"  - If it maps to a single TileOpCode, add to DIRECT_MAP\n"
                 f"  - If it needs decomposition into sub-ops, "
                 f"add @register_expansion in expansions/\n")

    hint += (f"Currently supported:\n"
             f"  Direct: {sorted(DIRECT_MAP.keys())}\n"
             f"  Composite: {sorted(EXPANSIONS.keys())}")
    logger.info(f'NOT SUPPORTED PT NAME RECORD: {pt_op_name}')

    if strict:
        raise ValueError(hint)

    # Lenient mode: skip unknown op with a warning
    logger.warning(f"Skipping unsupported op '{pt_op_name}' in lenient mode. {hint}")
    return OpMapping(tile_op=None, input_memloc=MemLoc.GM, output_memloc=MemLoc.GM,
                     support_level="unsupported")
