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


# Ops that only change shape/layout, no actual compute.
METADATA_OPS = frozenset({
    "view", "reshape", "contiguous",
    "identity", "dropout", "repeat",
    # shape / layout / creation — no compute
    "chunk", "select", "split", "split_with_sizes", "unsqueeze",
    "ones_like", "zeros_like", "zeros", "ones", "full", "full_like", "getitem",
    # tensor utility — no compute
    "clone", "detach", "slice", "diagonal",
})

# FX graph ops to resolve through (their output is the same tensor).
RESOLVE_THROUGH_OPS = frozenset({"getattr"})

# aten op name -> canonical name (only ops whose aten name differs).
ATEN_ALIASES = {
    "t": "transpose",
    "_unsafe_view": "view",
    "_softmax": "softmax",
    "_to_copy": "to",
    "rsub": "sub",
    "log2_": "log2",
    # P0: pooling aten aliases
    "_adaptive_avg_pool2d": "adaptive_avg_pool2d",
    "max_pool3d_with_indices": "max_pool3d",
    "adaptive_max_pool3d_with_indices": "max_pool3d",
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
    "div": TileOpCode.DIV,

    # Unary elementwise
    "relu": TileOpCode.RELU,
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
    "logical_and": TileOpCode.MUL,  # bool latency approximation
    "logical_xor": TileOpCode.NOT_EQUAL,

    # Layout
    "transpose": TileOpCode.TRANSPOSE,
    "permute": TileOpCode.PERMUTE,
    "expand": TileOpCode.EXPAND,
    "pad": TileOpCode.PAD,
    "constant_pad_nd": TileOpCode.PAD,
    "reflection_pad1d": TileOpCode.PAD,  # latency approximation
    "reflection_pad2d": TileOpCode.PAD,  # latency approximation
    "replication_pad1d": TileOpCode.PAD,  # latency approximation
    "replication_pad2d": TileOpCode.PAD,  # latency approximation
    "replication_pad3d": TileOpCode.PAD,  # latency approximation
    "gather": TileOpCode.GATHER,
    "roll": TileOpCode.GATHER,  # latency approximation: indexed movement
    "cat": TileOpCode.ASSEMBLE,

    # Reduction
    "sum": TileOpCode.REDUCE_SUM,
    "max": TileOpCode.REDUCE_MAX,
    "min": TileOpCode.REDUCE_MIN,
    "amax": TileOpCode.REDUCE_MAX,  # reduce max along axis
    "cumsum": TileOpCode.CUMSUM,
    "round": TileOpCode.ROUND,
    "floor": TileOpCode.ROUND,  # latency approximation: same vector class
    "pow": TileOpCode.POW,

    # P0: pooling (windowed reduction)
    "adaptive_avg_pool2d": TileOpCode.REDUCE_SUM,  # latency approximation: windowed average
    "max_pool3d": TileOpCode.REDUCE_MAX,  # latency approximation: windowed max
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


# ── Composite Op Expansion ──



# Import expansion registry (auto-populated by @register_expansion decorators).
from core.frontend.adaptor.pytorch.expansions import EXPANSIONS  # noqa: E402


# ── Registry API ──

def classify_op(op_name: str) -> Optional[OpKind]:
    """Classify an op by its canonical name."""
    if op_name in METADATA_OPS:
        return OpKind.METADATA
    if op_name in DIRECT_MAP:
        return OpKind.DIRECT
    if op_name in EXPANSIONS:
        return OpKind.COMPOSITE
    return None


def normalize_aten_name(aten_name: str) -> str:
    """Normalize an aten op name to canonical name."""
    return ATEN_ALIASES.get(aten_name, aten_name)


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
    # 1. Direct mapping
    tile_op = DIRECT_MAP.get(pt_op_name)
    if tile_op is not None:
        return OpMapping(tile_op=tile_op)

    # 2. Composite expansion
    if pt_op_name in EXPANSIONS:
        sub_ops = EXPANSIONS[pt_op_name](node, input_names, output_name, dtype_expr, shape_expr)
        return OpMapping(is_expanded=True, sub_ops=sub_ops)

    # 3. Unknown op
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
    return OpMapping(tile_op=None)
