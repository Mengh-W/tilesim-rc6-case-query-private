# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 tile_op_enum 相关实现。"""
from enum import Enum

from core.common.entity import CoreUnit, MemLoc, CoreType


class TileOpType(Enum):
    """处理 `TileOpType` 的职责。"""
    # 朴素的 TileOp 实现，直接用 CCE 性能乘 repeat 次数。
    PLAIN = "PLAIN"
    # Ascend C API 实现：一个 TileOp 可由多个同 pipeline CCE 指令组成。
    ASCEND_C_API = "ASCEND_C_API"
    # Measured Triton TileOp implementations; memory scheduling remains shared.
    TRITON = "TRITON"


class TileOpCode(Enum):
    # Host侧的操作（DSL/IR转换的时候需要，不应流转到后端）
    """处理 `TileOpCode` 的职责。"""
    ALLOC = ("alloc", [])
    RE_ASSIGN = ("re_assign", [])

    # TTIR clamp: constant bounds and NaN policy are part of the cost contract.
    CLAMP = ("clamp", [CoreUnit.VEC])

    # Kernel侧的操作（后端需要感知和评估耗时）
    ADD = ("add", [CoreUnit.VEC])
    SUB = ("sub", [CoreUnit.VEC])
    SUB2 = ("sub2", [CoreUnit.VEC])
    MUL = ("mul", [CoreUnit.VEC])
    BITWISE_AND = ("bitwise_and", [CoreUnit.VEC])
    BITWISE_NOT = ("bitwise_not", [CoreUnit.VEC])
    BITWISE_OR = ("bitwise_or", [CoreUnit.VEC])
    DIV = ("div", [CoreUnit.VEC])
    FLOOR_DIVIDE = ("floor_divide", [CoreUnit.VEC])
    REMAINDER = ("remainder", [CoreUnit.VEC])
    MAX = ("max", [CoreUnit.VEC])
    MIN = ("min", [CoreUnit.VEC])
    CAST = ("cast", [CoreUnit.VEC])
    ADDS = ("adds", [CoreUnit.VEC])
    SUBS = ("subs", [CoreUnit.VEC])
    MULS = ("muls", [CoreUnit.VEC])
    DIVS = ("divs", [CoreUnit.VEC])
    MAXS = ("maxs", [CoreUnit.VEC])
    MINS = ("mins", [CoreUnit.VEC])
    ABS = ("abs", [CoreUnit.VEC])
    SIN = ("sin", [CoreUnit.VEC])
    COS = ("cos", [CoreUnit.VEC])
    ELU = ("elu", [CoreUnit.VEC])
    NAN_TO_NUM = ("nan_to_num", [CoreUnit.VEC])
    # EXP 定义采用 refactor 分支的 Ascend C API 名称版本（见下方 "Ascend C API TileOps" 段）
    SQRT = ("sqrt", [CoreUnit.VEC])
    RELU = ("relu", [CoreUnit.VEC])
    REDUCE_MAX_WITH_INDEX = ("reduce_max_with_index", [CoreUnit.VEC])
    DEINTERLEAVE = ("deinterleave", [CoreUnit.VEC])
    REDUCE_SUM = ("reduce_sum", [CoreUnit.VEC])
    REDUCE_MAX = ("reduce_max", [CoreUnit.VEC])
    REDUCE_MIN = ("reduce_min", [CoreUnit.VEC])
    ROWSUM_SINGLE = ("rowsum_single", [CoreUnit.VEC])
    ROWMAX_SINGLE = ("rowmax_single", [CoreUnit.VEC])
    ROWMIN_SINGLE = ("rowmin_single", [CoreUnit.VEC])
    RSQRT = ("rsqrt", [CoreUnit.VEC])
    BITSORT = ("bitsort", [CoreUnit.VEC])
    ONEHOT = ("onehot", [CoreUnit.VEC])
    MRGSORT = ("mrgsort", [CoreUnit.VEC])
    TILEDMRGSORT = ("tiledmrgsort", [CoreUnit.VEC])
    PAIRMIN = ("pairmin", [CoreUnit.VEC])
    PAIRMAX = ("pairmax", [CoreUnit.VEC])
    PAIRSUM = ("pairsum", [CoreUnit.VEC])
    TRANSPOSE_MOVEOUT = ("transpose_moveout", [CoreUnit.VEC])
    TRANSPOSE_MOVEIN = ("transpose_movein", [CoreUnit.VEC])
    TRANSPOSE_VNCHWCONV = ("transpose_vnchwconv", [CoreUnit.VEC])
    ROWEXPAND = ("rowexpand", [CoreUnit.VEC])
    GATHER = ("gather", [CoreUnit.VEC])
    RANGE = ("range", [CoreUnit.VEC])
    EYE = ("eye", [CoreUnit.VEC])
    L1_FILL = ("l1_fill", [CoreUnit.AIC_MTE2])
    VEC_DUP = ("vec_dup", [CoreUnit.VEC])
    BROADCAST = ("broadcast", [CoreUnit.VEC])
    EXTRACT = ("extract", [CoreUnit.VEC])
    GEMM = ("gemm", [CoreUnit.AIC_MTE1, CoreUnit.CUBE])
    COPY = ("copy", [])
    VIEW = ("view", [])
    ASSEMBLE = ("assemble", [])
    BARRIER = ("barrier", [])
    NULL_OP = ("null_op", [])
    SELECT = ("select", [CoreUnit.VEC])
    NOT_EQUAL = ("not_equal", [CoreUnit.VEC])
    EQUAL = ("equal", [CoreUnit.VEC])
    GREATER_EQUAL = ("greater_equal", [CoreUnit.VEC])
    GREATER = ("greater", [CoreUnit.VEC])
    LESS_EQUAL = ("less_equal", [CoreUnit.VEC])
    LESS = ("less", [CoreUnit.VEC])
    LOG = ("log", [CoreUnit.VEC])
    TOPK = ("topk", [CoreUnit.VEC])
    FFT = ("fft", [CoreUnit.VEC])
    TRANSPOSE = ("transpose", [CoreUnit.VEC])
    CUMSUM = ("cumsum", [CoreUnit.VEC])
    ROUND = ("round", [CoreUnit.VEC])
    FLOOR = ("floor", [CoreUnit.VEC])
    # 逐 survivor 随机 GM 散写（ApplyTopKTopPCustom 性能缺陷原语；小包写 + 标量开销，串行）
    SCATTER = ("scatter", [CoreUnit.AIV_MTE3])
    MMAD = ("mmad", [CoreUnit.CUBE])
    CONV2D = ("conv2d", [CoreUnit.AIC_MTE1, CoreUnit.CUBE])
    CONV3D = ("conv3d", [CoreUnit.AIC_MTE1, CoreUnit.CUBE])
    CONV_DEPTHWISE = ("conv_depthwise", [CoreUnit.AIV_MTE2, CoreUnit.VEC])  # 深度可分离: vec(MUL+ADD), cube 不高效
    CONV_TRANSPOSE2D = ("conv_transpose2d", [CoreUnit.AIC_MTE1, CoreUnit.CUBE])  # 转置卷积: cube, 角色互换

    # Index / gather / scatter (theoretical path)
    INDEX_GATHER = ("index_gather", [CoreUnit.VEC])
    INDEX_PUT = ("index_put", [CoreUnit.AIV_MTE3])
    PERMUTE = ("permute", [CoreUnit.VEC])
    EXPAND = ("expand", [CoreUnit.VEC])
    PAD = ("pad", [CoreUnit.VEC])
    SORT_INDICES = ("sort_indices", [CoreUnit.VEC])
    RANDOM_UNIFORM = ("random_uniform", [CoreUnit.VEC])
    RANDOM_NORMAL = ("random_normal", [CoreUnit.VEC])
    POW = ("pow", [CoreUnit.VEC])
    # master 新增：向量/张量移动与标量类 opcode
    AS_STRIDED = ("as_strided", [CoreUnit.VEC])
    PACK = ("pack", [CoreUnit.VEC])
    RSUBS = ("rsubs", [CoreUnit.VEC])
    SPARSE_CUBE_LOAD = ("sparse_cube_load", [CoreUnit.AIC_MTE2])
    STRIDED_SLICE = ("strided_slice", [CoreUnit.VEC])
    TENSOR_MOVE = ("tensor_move", [CoreUnit.VEC])
    TILE = ("tile", [CoreUnit.VEC])

    # 同步操作
    SET_FLAG = ("set_flag", [])
    WAIT_FLAG = ("wait_flag", [])

    # VF融合标识
    VF_BEGIN = ("vf_begin", [])
    VF_END = ("vf_end", [])

    # Scalar 操作（例如hivm中arith. 开头的操作，在 AIC_SCALAR 或 AIV_SCALAR 上执行）
    SCALAR_AIC = ("scalar_aic", [CoreUnit.AIC_SCALAR])
    SCALAR_AIV = ("scalar_aiv", [CoreUnit.AIV_SCALAR])
    GET_ACC_VAL = ("GetAccVal", [CoreUnit.AIV_SCALAR])
    SET_VALUE = ("SetValue", [CoreUnit.AIV_SCALAR])

    # 仅仅用于标记理论极限里面的算子输入输出，其他地方不写
    STORE = ("store", [])
    LOAD = ("load", [])

    # Ascend C API control, mask, and synchronization APIs.
    PIPE_BARRIER = ("PipeBarrier", [])
    SET_MASK = ("SetMask", [])
    SET_MASK_COUNT = ("SetMaskCount", [])
    SET_MASK_NORM = ("SetMaskNorm", [])
    SET_VECTOR_MASK = ("SetVectorMask", [])
    RESET_MASK = ("ResetMask", [])
    SET_CMP_MASK = ("set_cmp_mask", [])
    SYNC_ALL = ("sync_all", [])
    CROSS_CORE_BARRIER = ("CrossCoreBarrier", [])
    CROSS_CORE_SET_FLAG = ("CrossCoreSetFlag", [])
    CROSS_CORE_WAIT_FLAG = ("CrossCoreWaitFlag", [])

    # Runtime context / lifecycle APIs. These are represented for source
    # coverage and dependency tracking; they do not issue standalone CCE.
    ALLOC_TENSOR = ("AllocTensor", [])
    FREE_TENSOR = ("FreeTensor", [])
    EN_QUE = ("EnQue", [])
    DE_QUE = ("DeQue", [])
    INIT_BUFFER = ("InitBuffer", [])
    GET_BLOCK_IDX = ("GetBlockIdx", [])
    GET_BLOCK_NUM = ("GetBlockNum", [])
    GET_SUB_BLOCK_IDX = ("GetSubBlockIdx", [])
    GET_SUB_BLOCK_NUM = ("GetSubBlockNum", [])
    GET_TPIPE_PTR = ("GetTPipePtr", [])
    GET_VALUE = ("GetValue", [])
    GLOBAL_TENSOR = ("GlobalTensor", [])
    LOCAL_TENSOR = ("LocalTensor", [])
    TBUF = ("TBuf", [])
    TPIPE = ("TPipe", [])
    TQUE = ("TQue", [])

    # Scalar and compiler/runtime helper APIs.
    BFLOAT162FLOAT = ("__bfloat162float", [CoreUnit.AIV_SCALAR])
    FLOAT2BFLOAT16 = ("__float2bfloat16", [CoreUnit.AIV_SCALAR])
    FLOAT2HALF = ("__float2half", [CoreUnit.AIV_SCALAR])
    HALF2FLOAT = ("__half2float", [CoreUnit.AIV_SCALAR])
    FABS_F = ("fabsf", [CoreUnit.AIV_SCALAR])
    FMA_F = ("fmaf", [CoreUnit.AIV_SCALAR])
    ISNAN = ("isnan", [CoreUnit.AIV_SCALAR])
    RINT_F = ("rintf", [CoreUnit.AIV_SCALAR])
    SQRT_F = ("sqrtf", [CoreUnit.AIV_SCALAR])
    ASC_ATOMIC_ADD = ("asc_atomic_add", [])
    ASC_ATOMIC_CAS = ("asc_atomic_cas", [])
    ASC_ATOMIC_MAX = ("asc_atomic_max", [])
    ASC_ATOMIC_SUB = ("asc_atomic_sub", [])
    ASC_SYNCTHREADS = ("asc_syncthreads", [])
    ASC_VF_CALL = ("asc_vf_call", [CoreUnit.VEC])

    # Basic vector compute APIs.
    # EXP 保持小写 "exp"，因为 ts schema 链路依赖 `ts.exp`。
    EXP = ("exp", [CoreUnit.VEC])
    LN = ("ln", [CoreUnit.VEC])
    DUPLICATE = ("duplicate", [CoreUnit.VEC])
    LEAKY_RELU = ("leaky_relu", [CoreUnit.VEC])
    COMPARE_SCALAR = ("compare_scalar", [CoreUnit.VEC])
    COMPARE = ("Compare", [CoreUnit.VEC])
    BRCB = ("brcb", [CoreUnit.VEC])
    BLOCK_REDUCE_SUM = ("block_reduce_sum", [CoreUnit.VEC])
    BLOCK_REDUCE_MAX = ("block_reduce_max", [CoreUnit.VEC])
    BLOCK_REDUCE_MIN = ("block_reduce_min", [CoreUnit.VEC])
    WHOLE_REDUCE_SUM = ("whole_reduce_sum", [CoreUnit.VEC])
    WHOLE_REDUCE_MAX = ("whole_reduce_max", [CoreUnit.VEC])
    WHOLE_REDUCE_MIN = ("whole_reduce_min", [CoreUnit.VEC])

    # Data movement and matrix data-path APIs.
    DATA_COPY_UB2UB = ("data_copy_ub2ub", [CoreUnit.VEC])
    DATA_COPY = ("data_copy", [])
    DATA_COPY_PAD = ("data_copy_pad", [])
    SET_FMATRIX = ("set_fmatrix", [])
    SET_LOAD_DATA_REPEAT = ("set_load_data_repeat", [])
    LOAD_DATA = ("load_data", [CoreUnit.AIC_MTE1])
    LOAD_DATA_WITH_TRANSPOSE = ("load_data_with_transpose", [CoreUnit.AIC_MTE1])
    TRANS_DATA_TO_5HD = ("trans_data_to_5hd", [CoreUnit.VEC])
    FIXPIPE = ("fixpipe", [CoreUnit.AIC_FIXPIPE])

    # Compute mode, cache, and atomic state APIs.
    SET_HF32_MODE = ("set_hf32_mode", [])
    SET_HF32 = ("set_hf32", [])
    DATA_CACHE_CLEAN_AND_INVALID = ("data_cache_clean_and_invalid", [])
    SET_L2_CACHE_HINT = ("set_l2_cache_hint", [])
    SET_ATOMIC_NONE = ("set_atomic_none", [])
    SET_ATOMIC_ADD = ("set_atomic_add", [])
    SET_ATOMIC_MAX = ("set_atomic_max", [])
    SET_ATOMIC_MIN = ("set_atomic_min", [])

    # High-level vector APIs.
    SELECT_WITH_BYTES_MASK = ("select_with_bytes_mask", [CoreUnit.VEC])
    SIGMOID = ("sigmoid", [CoreUnit.VEC])
    SWISH = ("swish", [CoreUnit.VEC])
    GELU = ("Gelu", [CoreUnit.VEC])
    NORMALIZE = ("normalize", [CoreUnit.VEC])
    LAYER_NORM = ("layer_norm", [CoreUnit.VEC])
    POWER = ("power", [CoreUnit.VEC])
    SOFTMAX = ("softmax", [CoreUnit.VEC])
    SOFTMAX_FLASH_V2 = ("softmax_flash_v2", [CoreUnit.VEC])
    SORT = ("sort", [CoreUnit.VEC])
    TANH = ("Tanh", [CoreUnit.VEC])

    # Proposal sort/merge/gather APIs (dav_c220 kernel_operator_proposal_intf_impl.h).
    SORT32 = ("Sort32", [CoreUnit.VEC])
    GATHER_MASK = ("GatherMask", [CoreUnit.VEC])
    ARITH_PROGRESSION = ("ArithProgression", [CoreUnit.VEC])
    INIT_GLOBAL_MEMORY = ("InitGlobalMemory", [CoreUnit.AIV_MTE3])

    # Matmul object lifecycle APIs. State setters intentionally have no unit.
    MATMUL = ("Matmul", [])
    MATMUL_SET_TENSOR_A = ("Matmul.SetTensorA", [])
    MATMUL_SET_TENSOR_B = ("Matmul.SetTensorB", [])
    MATMUL_SET_BIAS = ("Matmul.SetBias", [])
    MATMUL_SET_ORG_SHAPE = ("Matmul.SetOrgShape", [])
    MATMUL_SET_SINGLE_SHAPE = ("Matmul.SetSingleShape", [])
    MATMUL_ITERATE = ("Matmul.Iterate", [CoreUnit.CUBE])
    MATMUL_ITERATE_ALL = ("Matmul.IterateAll", [CoreUnit.CUBE, CoreUnit.AIC_FIXPIPE])
    MATMUL_WAIT_ITERATE_ALL = ("Matmul.WaitIterateAll", [])
    MATMUL_GET_TENSOR_C = ("Matmul.GetTensorC", [CoreUnit.AIC_FIXPIPE])
    MATMUL_END = ("Matmul.End", [])

    def __init__(self, value, core_units):
        """初始化实例。"""
        self._value_ = value
        self.core_units = core_units

    @staticmethod
    def from_str(opcode: str):
        """处理 `from_str` 的职责。"""
        for op in TileOpCode:
            if op.value == opcode or op.value.lower() == opcode.lower():
                return op
        raise ValueError(f"Unknown opcode: {opcode}")

    def get_core_units(self, src_mem: MemLoc = None, dst_mem: MemLoc = None):
        """获取core units相关内容。"""
        if self != TileOpCode.COPY:
            return self.core_units

        if src_mem is None or dst_mem is None:
            raise ValueError("src_mem and dst_mem cannot be None when opcode is copy")

        if src_mem in [MemLoc.GM, MemLoc.L2, MemLoc.SHM]:
            if dst_mem == MemLoc.UB:
                return [CoreUnit.AIV_MTE2]
            elif dst_mem == MemLoc.SHM:
                return [CoreUnit.AIV_MTE2]
            elif dst_mem == MemLoc.GM:
                return [CoreUnit.AIV_MTE3]
            elif dst_mem in [MemLoc.L1, MemLoc.L0A, MemLoc.L0B]:
                return [CoreUnit.AIC_MTE2]

        elif src_mem == MemLoc.UB:
            if dst_mem in [MemLoc.L1, MemLoc.GM, MemLoc.L2, MemLoc.SHM]:
                return [CoreUnit.AIV_MTE3]
            elif dst_mem == MemLoc.UB:
                return [CoreUnit.VEC]
        elif src_mem == MemLoc.SHM:
            if dst_mem in [MemLoc.GM, MemLoc.L2, MemLoc.UB]:
                return [CoreUnit.AIV_MTE3]

        elif src_mem == MemLoc.L1:
            if dst_mem in [MemLoc.GM, MemLoc.L2]:
                return [CoreUnit.AIC_MTE3]
            elif dst_mem in [MemLoc.L0A, MemLoc.L0B, MemLoc.UB]:
                return [CoreUnit.AIC_MTE1]

        elif src_mem == MemLoc.L0C:
            if dst_mem in [MemLoc.GM, MemLoc.L2, MemLoc.UB, MemLoc.L1]:
                return [CoreUnit.AIC_FIXPIPE]

        raise ValueError(f"Unknown dst_mem: {dst_mem} when src_mem is {src_mem} and opcode is copy")

    def get_core_type(self, src_mem: MemLoc = None, dst_mem: MemLoc = None) -> CoreType | None:
        """获取core type相关内容。"""
        core_units = self.get_core_units(src_mem, dst_mem)
        if len(core_units) == 0:
            return None
        return core_units[0].core_type
