"""
PyTorch op -> tilesim TileOpCode mapping.

Maps each PyTorch operation to tilesim constructs:
  - Direct mapping: single TileOpCode (e.g., matmul -> GEMM)
  - Composite expansion: decompose into sub-ops (e.g., softmax -> reduce+exp+div)

STRICT MODE: Any op not in the mapping table will raise ValueError.
To support a new op, add it to _OP_TABLE (direct) or EXPANSIONS (composite).
"""

from dataclasses import dataclass
from typing import Optional

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode


# ── Op Mapping Result ──

@dataclass
class OpMapping:
    """Result of mapping a single PyTorch op to tilesim constructs."""
    tile_op: TileOpCode
    input_memloc: MemLoc
    output_memloc: MemLoc
    is_expanded: bool = False
    sub_ops: list = None
    config: dict = None

    def __init__(self, tile_op, input_memloc, output_memloc,
                 is_expanded=False, sub_ops=None, config=None):
        self.tile_op = tile_op
        self.input_memloc = input_memloc
        self.output_memloc = output_memloc
        self.is_expanded = is_expanded
        self.sub_ops = sub_ops or []
        self.config = config or {}


# ── Direct Op Mapping Table ──
# Maps PyTorch canonical op name -> TileOpCode
# ops not listed here MUST be added as composite expansions (see EXPANSIONS below)

_OP_TABLE = {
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
    "sqrt": TileOpCode.SQRT,
    "rsqrt": TileOpCode.RSQRT,
    "neg": TileOpCode.MUL,  # mul by -1

    # Reduction
    "sum": TileOpCode.REDUCE_SUM,
    "mean": TileOpCode.REDUCE_SUM,  # sum + div
    "max": TileOpCode.REDUCE_MAX,
    "min": TileOpCode.REDUCE_MIN,
}


# ── Composite Op Expansion ──

class SubOpBuilder:
    """Helper to build sub-operation descriptions during composite op expansion."""

    def __init__(self):
        self.ops = []
        self.tensors = {}
        self.counter = 0

    def _fresh(self, name: str) -> str:
        self.counter += 1
        return f"{name}_{self.counter}"

    def _declare_tensor(self, name, shape_expr, dtype_expr, mem_loc):
        self.tensors[name] = (shape_expr, dtype_expr, mem_loc)
        return self.tensors[name]

    def gemm(self, dst, src1, src2):
        self.ops.append(("gemm", dst, [src1, src2], {}, MemLoc.L0C))

    def vadd(self, dst, src1, src2, mem_loc=MemLoc.UB):
        self.ops.append(("vadd", dst, [src1, src2], {}, mem_loc))

    def vsub(self, dst, src1, src2):
        self.ops.append(("vsub", dst, [src1, src2], {}, MemLoc.UB))

    def vmul(self, dst, src1, src2):
        self.ops.append(("vmul", dst, [src1, src2], {}, MemLoc.UB))

    def vdiv(self, dst, src1, src2):
        self.ops.append(("vdiv", dst, [src1, src2], {}, MemLoc.UB))

    def vexp(self, dst, src):
        self.ops.append(("vexp", dst, [src], {}, MemLoc.UB))

    def reduce_max(self, dst, src, axis):
        self.ops.append(("reduce_max", dst, [src], {"reduce_axis": axis}, MemLoc.UB))

    def reduce_sum(self, dst, src, axis):
        self.ops.append(("reduce_sum", dst, [src], {"reduce_axis": axis}, MemLoc.UB))

    def broadcast(self, dst, src, shape):
        self.ops.append(("broadcast", dst, [src], {"broadcast_shape": shape}, MemLoc.UB))

    def copy(self, dst, src, src_mem, dst_mem):
        self.ops.append(("copy", dst, [src], {}, dst_mem, src_mem))

    def store(self, src):
        self.ops.append(("store", src, [src], {}, MemLoc.L0C))


def expand_softmax(node, inputs, output, dtype_expr, shape_expr) -> SubOpBuilder:
    """Expand softmax into reduce_max + broadcast + sub + exp + reduce_sum + broadcast + div."""
    b = SubOpBuilder()

    row_max_name = b._fresh("row_max")
    b._declare_tensor(row_max_name, [shape_expr[0], 1], dtype_expr, MemLoc.UB)
    b.reduce_max(row_max_name, inputs[0], axis=1)

    row_max_bc_name = b._fresh("row_max_bc")
    b._declare_tensor(row_max_bc_name, shape_expr, dtype_expr, MemLoc.UB)
    b.broadcast(row_max_bc_name, row_max_name, shape_expr)

    shifted_name = b._fresh("shifted")
    b._declare_tensor(shifted_name, shape_expr, dtype_expr, MemLoc.UB)
    b.vsub(shifted_name, inputs[0], row_max_bc_name)

    exp_name = b._fresh("exp")
    b._declare_tensor(exp_name, shape_expr, dtype_expr, MemLoc.UB)
    b.vexp(exp_name, shifted_name)

    row_sum_name = b._fresh("row_sum")
    b._declare_tensor(row_sum_name, [shape_expr[0], 1], dtype_expr, MemLoc.UB)
    b.reduce_sum(row_sum_name, exp_name, axis=1)

    row_sum_bc_name = b._fresh("row_sum_bc")
    b._declare_tensor(row_sum_bc_name, shape_expr, dtype_expr, MemLoc.UB)
    b.broadcast(row_sum_bc_name, row_sum_name, shape_expr)

    b._declare_tensor(output, shape_expr, dtype_expr, MemLoc.UB)
    b.vdiv(output, exp_name, row_sum_bc_name)
    return b


def expand_rms_norm(node, inputs, output, dtype_expr, shape_expr) -> SubOpBuilder:
    """Expand RMSNorm: x / sqrt(mean(x^2))."""
    b = SubOpBuilder()

    pow_name = b._fresh("pow")
    b._declare_tensor(pow_name, shape_expr, dtype_expr, MemLoc.UB)
    b.vmul(pow_name, inputs[0], inputs[0])

    mean_name = b._fresh("mean")
    b._declare_tensor(mean_name, [1], dtype_expr, MemLoc.UB)
    b.reduce_sum(mean_name, pow_name, axis=-1)

    sqrt_name = b._fresh("sqrt")
    b._declare_tensor(sqrt_name, [1], dtype_expr, MemLoc.UB)
    b.ops.append(("vsqrt", sqrt_name, [mean_name], {}, MemLoc.UB))

    b._declare_tensor(output, shape_expr, dtype_expr, MemLoc.UB)
    b.vdiv(output, inputs[0], sqrt_name)
    return b


def expand_silu(node, inputs, output, dtype_expr, shape_expr) -> SubOpBuilder:
    """Expand SiLU: x * sigmoid(x) = x * exp(x) / (exp(x) + 1)."""
    b = SubOpBuilder()

    exp_name = b._fresh("exp")
    b._declare_tensor(exp_name, shape_expr, dtype_expr, MemLoc.UB)
    b.vexp(exp_name, inputs[0])

    plus1_name = b._fresh("plus1")
    b._declare_tensor(plus1_name, shape_expr, dtype_expr, MemLoc.UB)
    b.vadd(plus1_name, exp_name, exp_name)

    sig_name = b._fresh("sigmoid")
    b._declare_tensor(sig_name, shape_expr, dtype_expr, MemLoc.UB)
    b.vdiv(sig_name, exp_name, plus1_name)

    b._declare_tensor(output, shape_expr, dtype_expr, MemLoc.UB)
    b.vmul(output, inputs[0], sig_name)
    return b


# ── Composite op expansion registry ──
# Add new composite expansions here. The key must match the PyTorch op name
# as produced by tracer._normalize_op().

EXPANSIONS = {
    "softmax": expand_softmax,
    "rmsnorm": expand_rms_norm,
    "silu": expand_silu,
}


def _to_tile_opcode(pt_op_name: str) -> Optional[TileOpCode]:
    """Map PyTorch op name to TileOpCode. Returns None if not directly mapped."""
    return _OP_TABLE.get(pt_op_name)


def map_op(pt_op_name: str, node, dtype_expr, shape_expr, input_names, output_name) -> OpMapping:
    """
    Map a PyTorch operation to tilesim constructs.

    STRICT MODE: raises ValueError for any unmapped op.

    To support a new op, either:
    1. Add a direct mapping in _OP_TABLE above, or
    2. Add a composite expansion in EXPANSIONS above.
    """
    # 1. Check direct mapping
    tile_op = _to_tile_opcode(pt_op_name)
    if tile_op is not None:
        if tile_op == TileOpCode.GEMM:
            return OpMapping(tile_op, MemLoc.GM, MemLoc.L0C)
        elif tile_op in (TileOpCode.REDUCE_SUM, TileOpCode.REDUCE_MAX, TileOpCode.REDUCE_MIN):
            return OpMapping(tile_op, MemLoc.UB, MemLoc.UB)
        else:
            return OpMapping(tile_op, MemLoc.UB, MemLoc.UB)

    # 2. Check composite expansion
    if pt_op_name in EXPANSIONS:
        expand_fn = EXPANSIONS[pt_op_name]
        builder = expand_fn(node, input_names, output_name, dtype_expr, shape_expr)
        return OpMapping(
            tile_op=None,
            input_memloc=MemLoc.UB,
            output_memloc=MemLoc.UB,
            is_expanded=True,
            sub_ops=builder.ops,
        )

    # 3. STRICT: unknown op -> error
    raise ValueError(
        f"Unsupported PyTorch op: '{pt_op_name}'. "
        f"To fix, add a mapping in core/frontend/adaptor/pytorch/op_mapper.py:\n"
        f"  - Direct op: add '{pt_op_name}' to _OP_TABLE\n"
        f"  - Composite op: add expand_{pt_op_name}() and register in EXPANSIONS\n"
        f"Supported direct ops: {sorted(_OP_TABLE.keys())}\n"
        f"Supported composites: {sorted(EXPANSIONS.keys())}"
    )
