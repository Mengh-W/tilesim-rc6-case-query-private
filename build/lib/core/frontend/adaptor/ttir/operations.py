"""Default TTIR opcodes; operand and region semantics refine them when needed."""
from core.common.tile_op_enum import TileOpCode


ENG_OPCODES = {
    'arith.addf': TileOpCode.ADD, 'arith.subf': TileOpCode.SUB,
    'arith.mulf': TileOpCode.MUL, 'arith.divf': TileOpCode.DIV,
    'arith.addi': TileOpCode.ADD, 'arith.muli': TileOpCode.MUL,
    'arith.maxnumf': TileOpCode.MAX, 'arith.truncf': TileOpCode.CAST,
    'arith.cmpi': TileOpCode.NOT_EQUAL, 'arith.cmpf': TileOpCode.GREATER_EQUAL,
    'arith.select': TileOpCode.SELECT, 'tensor.insert_slice': TileOpCode.COPY,
    'tt.reduce_add': TileOpCode.REDUCE_SUM, 'tt.reduce_max': TileOpCode.REDUCE_MAX,
    'tt.broadcast': TileOpCode.BROADCAST, 'tt.dot': TileOpCode.GEMM,
    'tt.trans': TileOpCode.TRANSPOSE, 'math.exp': TileOpCode.EXP, 'math.log2': TileOpCode.LOG,
}

TTIR_OPCODES = {
    **ENG_OPCODES,
    'tt.clampf': TileOpCode.CLAMP, 'arith.subi': TileOpCode.SUB,
    'arith.minnumf': TileOpCode.MIN, 'math.rsqrt': TileOpCode.RSQRT,
    'math.sqrt': TileOpCode.SQRT, 'math.log': TileOpCode.LOG,
    'math.absf': TileOpCode.ABS,
    'math.sin': TileOpCode.SIN, 'math.cos': TileOpCode.COS,
    'math.floor': TileOpCode.FLOOR, 'math.tanh': TileOpCode.TANH,
    'arith.extf': TileOpCode.CAST,
    'arith.sitofp': TileOpCode.CAST, 'arith.uitofp': TileOpCode.CAST,
    'arith.fptosi': TileOpCode.CAST, 'arith.fptoui': TileOpCode.CAST,
    'arith.extsi': TileOpCode.CAST, 'arith.extui': TileOpCode.CAST,
    'arith.trunci': TileOpCode.CAST, 'tt.fp_to_fp': TileOpCode.CAST,
    'arith.bitcast': TileOpCode.CAST,
    'tt.reduce_min': TileOpCode.REDUCE_MIN,
    # External intrinsics are qualified by operation, symbol and scalar dtype.
    ('tt.extern_elementwise', '__hmf_tanhf', 'float32'): TileOpCode.TANH,
}
