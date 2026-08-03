"""
PyTorch op -> tilesim mapping registry.

Single source of truth for:
  - Op classification: metadata / direct / composite
  - Direct mapping: PyTorch op name -> TileOpCode
  - Composite expansion: decompose into sub-ops (TileOpCode tuples)
  - aten alias: aten op name -> canonical name

STRICT MODE: Any op not in the registry will raise ValueError.
To support a new op, add it to DIRECT_MAP (direct) or EXPANSIONS (composite).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from core.common.entity import MemLoc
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
    "chunk", "select", "split", "split_with_sizes", "squeeze", "unsqueeze",
    "empty", "empty_like", "new_empty", "getitem",
    "scalar_tensor",
    # tensor utility — no compute
    "detach", "detach_", "slice", "diagonal",
})

# Ops recognized by the PyTorch frontend but not supported by the current THEO backend.
FRONTEND_ONLY_OPS = frozenset({
    "conv3d",
})

APPROX_DIRECT_OPS = {
    "leaky_relu": "latency approximation: compare/select class",
    "rrelu_with_noise": "latency approximation: randomized leaky_relu",
    "log1p": "latency approximation: same instruction family as log",
    "log2": "latency approximation: same instruction family as log",
    "log10": "latency approximation: same instruction family as log",
    "isinf": "latency approximation: elementwise predicate",
    "logical_and": "latency approximation: bool multiply proxy",
    "bitwise_and": "latency approximation: integer/bool multiply proxy",
    "bitwise_or": "latency approximation: integer/bool add proxy",
    "reflection_pad1d": "latency approximation: pad-like movement",
    "reflection_pad2d": "latency approximation: pad-like movement",
    "replication_pad1d": "latency approximation: pad-like movement",
    "replication_pad2d": "latency approximation: pad-like movement",
    "index": "approximation: advanced indexing as gather/data movement; does not model index broadcast, metadata, negative-index normalization, or bool/AICPU branches",
    "roll": "latency approximation: indexed movement",
    "median": "latency approximation: order statistic",
    "nanmedian": "latency approximation: order statistic",
    "kthvalue": "latency approximation: order statistic",
    "topk": "coarse model: top-k values and indices as TOPK, without dim/k/largest/sorted branch costs",
    "sort": "coarse model: sort values and indices as SORT_INDICES",
    "cummin": "latency approximation: prefix min has cumsum-like scan structure",
    "floor": "latency approximation: same vector class as round",
    "adaptive_avg_pool2d": "latency approximation: windowed average as reduction",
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
    "t": "transpose",
    "_unsafe_view": "view",
    "view_as": "view",
    "faltten": "flatten",
    "_softmax": "softmax",
    "_to_copy": "to",
    "rsub": "sub",
    "multiply": "mul",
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

DIRECT_MAP = {
    # Linear algebra
    "matmul": TileOpCode.GEMM,
    "mm": TileOpCode.GEMM,
    "bmm": TileOpCode.GEMM,
    "linear": TileOpCode.GEMM,
    "addmm": TileOpCode.GEMM,

    # Binary elementwise
    "add": TileOpCode.ADD,
    "sub": TileOpCode.SUB,
    "mul": TileOpCode.MUL,
    "multiply": TileOpCode.MUL,
    "div": TileOpCode.DIV,
    "floor_divide": TileOpCode.DIV,

    # Unary elementwise
    "relu": TileOpCode.RELU,
    "leaky_relu": TileOpCode.RELU,  # latency approximation: compare/select class
    "rrelu_with_noise": TileOpCode.RELU,  # latency approximation: randomized leaky_relu
    "abs": TileOpCode.ABS,
    "exp": TileOpCode.EXP,
    "log": TileOpCode.LOG,
    "log1p": TileOpCode.LOG,  # latency approximation: same instruction family as log
    "log2": TileOpCode.LOG,  # latency approximation: same instruction family as log
    "log10": TileOpCode.LOG,  # latency approximation: same instruction family as log
    "sqrt": TileOpCode.SQRT,
    "rsqrt": TileOpCode.RSQRT,

    # Comparison
    "ne": TileOpCode.NOT_EQUAL,
    "eq": TileOpCode.EQUAL,
    "ge": TileOpCode.GREATER_EQUAL,
    "isinf": TileOpCode.NOT_EQUAL,  # latency approximation: elementwise predicate
    "logical_and": TileOpCode.MUL,  # bool latency approximation
    "logical_xor": TileOpCode.NOT_EQUAL,
    "bitwise_and": TileOpCode.MUL,  # integer/bool latency approximation
    "bitwise_or": TileOpCode.ADD,  # integer/bool latency approximation
    "where": TileOpCode.SELECT,
    "nan_to_num": TileOpCode.SELECT,

    # Layout
    "transpose": TileOpCode.TRANSPOSE,
    "permute": TileOpCode.PERMUTE,
    "expand": TileOpCode.EXPAND,
    "repeat": TileOpCode.BROADCAST,
    # 零代价: repeat_interleave(GQA 扩KV头) 是纯数据复制, fused kernel 不物化; masked_fill 是 ~1/d GEMM 的逐元素, 可忽略. 都映射 VIEW(costmodel plain_empty=0), shape 正确传递给下游.
    "repeat_interleave": TileOpCode.VIEW,
    "masked_fill": TileOpCode.VIEW,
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
    "slice_scatter": TileOpCode.INDEX_PUT,
    "argsort": TileOpCode.SORT_INDICES,
    "sort": TileOpCode.SORT_INDICES,  # coarse model: values + indices sort
    "roll": TileOpCode.GATHER,  # latency approximation: indexed movement
    "cat": TileOpCode.ASSEMBLE,
    "diag_embed": TileOpCode.ASSEMBLE,
    "arange": TileOpCode.RANGE,
    "range": TileOpCode.RANGE,
    "randint": TileOpCode.RANDOM_UNIFORM,
    "randperm": TileOpCode.RANDOM_UNIFORM,
    "zeros": TileOpCode.VEC_DUP,
    "zeros_like": TileOpCode.VEC_DUP,
    "ones": TileOpCode.VEC_DUP,
    "ones_like": TileOpCode.VEC_DUP,
    "full": TileOpCode.VEC_DUP,
    "full_like": TileOpCode.VEC_DUP,
    "zero": TileOpCode.VEC_DUP,
    "zero_": TileOpCode.VEC_DUP,

    # Reduction
    "sum": TileOpCode.REDUCE_SUM,
    "max": TileOpCode.REDUCE_MAX,
    "min": TileOpCode.REDUCE_MIN,
    "maximum": TileOpCode.MAX,
    "minimum": TileOpCode.MIN,
    "amax": TileOpCode.REDUCE_MAX,  # reduce max along axis
    "topk": TileOpCode.TOPK,
    "median": TileOpCode.TOPK,  # latency approximation: order statistic
    "nanmedian": TileOpCode.TOPK,
    "kthvalue": TileOpCode.TOPK,
    "cumsum": TileOpCode.CUMSUM,
    "cummin": TileOpCode.CUMSUM,  # latency approximation: prefix min has cumsum-like scan structure
    "round": TileOpCode.ROUND,
    "floor": TileOpCode.ROUND,  # latency approximation: same vector class
    "pow": TileOpCode.POW,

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
        return OpMapping(tile_op=None, support_level="frontend_only")

    # 2. Specialize exported ``aten.pad(..., mode="replicate")`` 3D cases and
    # legacy ``replication_pad3d`` nodes into the semantic expansion. Generic
    # pad modes keep the direct PAD approximation below.
    if _is_replicate_pad3d(pt_op_name, node):
        sub_ops = EXPANSIONS["replication_pad3d"](node, input_names, output_name, dtype_expr, shape_expr)
        return OpMapping(is_expanded=True, sub_ops=sub_ops)

    # 2. Direct mapping
    tile_op = DIRECT_MAP.get(pt_op_name)
    if tile_op is not None:
        approx_reason = APPROX_DIRECT_OPS.get(pt_op_name)
        return OpMapping(
            tile_op=tile_op,
            support_level="approx" if approx_reason else "semantic",
            approx_reason=approx_reason,
        )

    # 3. Composite expansion
    if pt_op_name in EXPANSIONS:
        sub_ops = EXPANSIONS[pt_op_name](node, input_names, output_name, dtype_expr, shape_expr)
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
        return OpMapping(is_expanded=True, sub_ops=sub_ops)

    # 4. Unknown op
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
    return OpMapping(tile_op=None, support_level="unsupported")
