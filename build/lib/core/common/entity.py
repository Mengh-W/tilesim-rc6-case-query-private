# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

"""提供 entity 相关实现。"""
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class VfMemoryAccess:
    """MLIR adapter 提供的单次 UB 访问语义，前端/后端共用。

    Adapter 应从 load/store 的内存 operand、地址计算和更新模式提取信息，
    不能根据名字猜测。具体 MLIR op/attribute 名称取决于输入 dialect；这里
    定义的是 TileSim 字段契约，并不表示已有自动 MLIR 转换实现。
    offset/span 的单位是元素，post_update_delta_bytes 的单位是字节。
    数值字段可携带参数表达式，EventEval 绑定外层参数后再交给 VFSim。
    详细映射及例子见 docs/reference/vf_modeling_and_validation_guide.md §2.5。
    """
    # 当前指令 src/dst 中 UB Value 的名字；不是指针状态名或寄存器名字。
    value_id: str
    # 从内存 operand 的角色确定：load 的 UB src 为 read，store 的 UB dst 为 write。
    access_kind: str
    # 从地址计算提取的线性元素偏移。显式值覆盖该 UB view 的切片偏移，
    # adapter 必须先合成所需的 view/subview 与指令偏移，避免漏算或重复相加。
    # 默认 0 是显式零偏移，不代表自动继承 view 偏移；字节偏移须按元素大小换算。
    offset: int | str = 0
    # 当前指令访问的元素数，不是整个 buffer 大小或指针步长。
    # 从指令变体/访问类型确定；None 表示交给 VFSim Catalog 按 opcode/form/mode 补齐。
    span: int | str | None = None
    # 从指针更新的数据流分配的稳定状态名。同一被连续更新的指针复用此名；
    # 两个独立指针即使指向同一 UB allocation 也不能因此共用状态名。
    # MLIR 若用多个 SSA 版本表达同一指针的更新链，adapter 需显式关联它们。
    address_state_id: str | None = None
    # 从指令的地址更新语义提取：none=不更新，post_update=访问后更新。
    # 不能仅因存在 offset 就推断为 post_update；其他更新模式当前不支持。
    update_mode: str = "none"
    # 从 POST_UPDATE 的更新 operand/attribute 提取步长，换算为字节。
    # 不应默认等于 span * 元素大小；必须依据源指令语义（显式 0 也有效）。
    # post_update 时与 address_state_id 一起必填；none 时必须为 None。
    post_update_delta_bytes: int | str | None = None

    def __post_init__(self):
        if not isinstance(self.value_id, str) or not self.value_id:
            raise ValueError("VF memory access requires an operand name")
        if self.access_kind not in ("read", "write"):
            raise ValueError("VF memory access kind must be read or write")
        if self.update_mode not in ("none", "post_update"):
            raise ValueError("VF update mode must be none or post_update")
        if self.address_state_id is not None and (
            not isinstance(self.address_state_id, str) or not self.address_state_id
        ):
            raise ValueError("VF address state must be a non-empty name")
        if self.update_mode == "post_update":
            if self.address_state_id is None or self.post_update_delta_bytes is None:
                raise ValueError("POST_UPDATE requires address_state_id and post_update_delta_bytes")
        elif self.post_update_delta_bytes is not None:
            raise ValueError("Update delta requires update_mode=post_update")
        for name in ("offset", "span", "post_update_delta_bytes"):
            value = getattr(self, name)
            if value is None and name != "offset":
                continue
            if type(value) not in (int, str) or value == "":
                raise ValueError(f"VF memory {name} requires an integer or expression")
        if isinstance(self.span, int) and self.span <= 0:
            raise ValueError("VF memory span must be positive")


class VfMembarType(str, Enum):
    """VF 内显式内存屏障的类型，与 VFSim 的枚举值一致。"""

    VST_VLD = "VST_VLD"
    VST_VST = "VST_VST"
    VLD_VST = "VLD_VST"


class CoreType(Enum):
    """处理 `CoreType` 的职责。"""
    AIC = (0, "AIC")
    AIV = (1, "AIV")
    MIX = (2, "MIX")
    CPU = (3, "CPU")

    def __init__(self, order, desc):
        """初始化实例。"""
        self.order = order
        self.desc = desc


class CoreUnit(Enum):
    """处理 `CoreUnit` 的职责。"""
    CUBE = ("cube", CoreType.AIC)
    VEC = ("vec", CoreType.AIV)
    AIC_MTE1 = ("aic_mte1", CoreType.AIC)
    AIC_MTE2 = ("aic_mte2", CoreType.AIC)
    AIC_MTE3 = ("aic_mte3", CoreType.AIC)
    AIC_FIXPIPE = ("aic_fixpipe", CoreType.AIC)
    AIC_SCALAR = ("aic_scalar", CoreType.AIC)
    AIV_MTE2 = ("aiv_mte2", CoreType.AIV)
    AIV_MTE3 = ("aiv_mte3", CoreType.AIV)
    AIV_SCALAR = ("aiv_scalar", CoreType.AIV)
    HOST = ("host", CoreType.CPU)

    def __init__(self, desc: str, core_type: CoreType):
        """初始化实例。"""
        self.desc = desc
        self.core_type = core_type

    @staticmethod
    def from_str(core_unit_str):
        """处理 `from_str` 的职责。"""
        for unit in CoreUnit:
            if unit.desc == core_unit_str:
                return unit
        raise ValueError(f"Unsupported CoreUnit: ")


class OpLevel(Enum):
    """处理 `OpLevel` 的职责。"""
    TENSOR_OP = 'TensorOp'
    TILE_OP = 'TileOp'
    HOST_OP = 'HostOp'

    @staticmethod
    def from_str(op_level_str):
        """处理 `from_str` 的职责。"""
        for op_level in OpLevel:
            if op_level.value == op_level_str:
                return op_level
        raise ValueError(f"Unsupported OpLevel: {op_level_str}")


class MemLoc(Enum):
    """处理 `MemLoc` 的职责。"""
    GM = "GM"
    SRAM = "SRAM"
    UB = "UB"
    L1 = "L1"
    L0A = "L0A"
    L0B = "L0B"
    L0C = "L0C"
    L2 = "L2"
    SHM = "SHM"
    REG = "REG"

    @staticmethod
    def from_str(mem_loc_str):
        """处理 `from_str` 的职责。"""
        for mem_loc in MemLoc:
            if mem_loc.value == mem_loc_str:
                return mem_loc
        raise ValueError(f"Invalid mem_loc string: {mem_loc_str}")

    @staticmethod
    def path_name(*args) -> str:
        """支持输入 tuple(src_mem, dst_mem)/ list[src_mem, dst_mem]/ src_mem, dst_mem， 所有mem都可以是MemLoc或str"""

        if len(args) == 1:
            src_mem, dst_mem = args[0]
        elif len(args) == 2:
            src_mem, dst_mem = args
        else:
            raise ValueError("path_name() takes 1 or 2 arguments")

        src_name = src_mem.name if isinstance(src_mem, MemLoc) else src_mem.upper()
        dst_name = dst_mem.name if isinstance(dst_mem, MemLoc) else dst_mem.upper()
        return f"{src_name}_2_{dst_name}"


class MemType(Enum):
    """处理 `MemType` 的职责。"""
    LOCAL_MEM = "local_mem"
    SHARE_MEM = "share_mem"

    @staticmethod
    def from_str(mem_type_str):
        """处理 `from_str` 的职责。"""
        for mem_type in MemType:
            if mem_type.value == mem_type_str:
                return mem_type
        raise ValueError(f"Invalid mem_type string: {mem_type_str}")


class CycleType(Enum):
    """处理 `CycleType` 的职责。"""
    COMPUTING_CYCLES = "computing_cycles"
    HEAD_CYCLES = "head_cycles"
    # A serialized instruction invocation, including pipeline startup/drain.
    # Legacy profiles derive this from head/computing/interval columns while
    # measured profiles may provide an already-complete repeat model.
    COMPLETION_CYCLES = "completion_cycles"


class BackendType(Enum):
    """处理 `BackendType` 的职责。"""
    ENG = "eng"
    THEO = "theo"

    @staticmethod
    def from_str(backend_type: str):
        """处理 `from_str` 的职责。"""
        if backend_type is None:
            raise ValueError("backend_type is None, please choose 'eng' or 'theo'")
        if backend_type.lower() == "eng":
            return BackendType.ENG
        elif backend_type.lower() == "theo":
            return BackendType.THEO
        else:
            raise ValueError(f"不支持的CostModel后端类型: {backend_type}")


class OpType(Enum):
    """处理 `OpType` 的职责。"""
    MatMul = ({"MatMul", "MatMulV3", "MatMulV2"}, CoreType.AIC)
    Conv2D = ({"Conv2d", "Conv2D"}, CoreType.AIC)
    RmsNorm = ({"RmsNorm"}, CoreType.AIV)
    AddRmsNorm = ({"AddRmsNorm"}, CoreType.AIV)
    AddRmsNormBias = ({"AddRmsNormBias"}, CoreType.AIV)
    KvRmsNormRopeCache = ({"KvRmsNormRopeCache"}, CoreType.AIV)
    MoeInitRouting = (
        {
            "MoeInitRouting",
            "MoeInitRoutingV3",
            "AclnnmoeinitroutingvMoeinitroutingvMoeinitroutingv",
        },
        CoreType.AIV,
    )
    LayerNorm = ({"LayerNorm", "LayerNormV2", "LayerNormV3", "LayerNormV4"}, CoreType.AIV)
    GroupedMatmul = (
        {
            "GroupedMatmul",
            "GroupedMatMulKernel",
            "AclnngroupedmatmulvGroupedmatmulGroupedmatmul",
        },
        CoreType.AIC,
    )
    Gelu = ({"Gelu"}, CoreType.AIV)
    ClipByValueV2 = ({"ClipByValueV2"}, CoreType.AIV)
    Add = ({"Add", "AddInplace"}, CoreType.AIV)
    Div = ({"Div"}, CoreType.AIV)
    Sub = ({"Sub"}, CoreType.AIV)
    Log = ({"Log"}, CoreType.AIV)
    Mul = ({"Mul"}, CoreType.AIV)
    Muls = ({"Muls"}, CoreType.AIV)
    Swish = ({"Swish", "Silu"}, CoreType.AIV)
    Abs = ({"Abs"}, CoreType.AIV)
    Max = ({"Max"}, CoreType.AIV)
    Min = ({"Min"}, CoreType.AIV)
    Relu = ({"Relu"}, CoreType.AIV)
    Sqrt = ({"Sqrt"}, CoreType.AIV)
    Less = ({"Less", "AclnnltscalarLessaicoreLess"}, CoreType.AIV)
    Concat = ({"Concat"}, CoreType.AIV)
    NotEqual = ({"NotEqual", "AclnnnescalarNotequalaicoreNotequal"}, CoreType.AIV)
    IsFinite = ({"IsFinite", "AclnnisfiniteIsfiniteaicoreIsfinite"}, CoreType.AIV)
    LogicalAnd = ({"LogicalAnd", "AclnnbitwiseandtensorLogicalandaicoreLogicaland"}, CoreType.AIV)
    LogicalNot = ({"LogicalNot", "AclnnbitwisenotLogicalnotaicoreLogicalnot"}, CoreType.AIV)
    MakedFill = ({"MaskedFill"}, CoreType.AIV)
    MaskedSelectV3 = ({"MaskedSelectV3", "AclnnmaskedselectMaskedselectaicoreMaskedselectv"}, CoreType.AIV)
    NonZero = ({"NonZero", "AclnnnonzerovNonzeroaicoreNonzero"}, CoreType.AIV)
    OnesLike = ({"OnesLike", "AclnninplaceoneOneslikeaicoreOneslike"}, CoreType.AIV)
    ZerosLike = ({"ZerosLike", "AclnninplacezeroZeroslikeaicoreZeroslike"}, CoreType.AIV)
    AddMM = ({"AddMM"}, CoreType.MIX)
    MatmulEinsum = ({"MatmulEinsum"}, CoreType.AIC)
    TritonRmsKernel = ({"TritonRmsKernel", "triton_rms_kernel", "TritonQRms"}, CoreType.AIV)
    ReshapeAndCacheNdKernel = (
        {"ReshapeAndCacheNdKernel", "Reshapeandcachendkernel"},
        CoreType.AIV,
    )
    RmsNormGated = ({"RmsNormGated"}, CoreType.AIV)
    MoeTokenUnpermute = ({"MoeTokenUnpermute"}, CoreType.AIV)
    GroupedMatmulSwigluGMM = ({"GroupedMatmulSwigluGMM"}, CoreType.MIX)
    GroupedMatmulSwigluQuant = (
        {
            "GroupedMatmulSwigluQuant",
            "aclnnGroupedMatmulSwigluQuant",
            "npu_grouped_matmul_swiglu_quant",
            "AclnngroupedmatmulswigluquantweightnzGroupedmatmulswigluquantGroupedmatmulswigluquant",
        },
        CoreType.MIX,
    )
    FfnSwiglu = ({"FfnSwiglu", "SwiGLUFFN", "FFNSwiGLU"}, CoreType.MIX)
    QuantBatchMatmulV3 = (
        {"QuantBatchMatmulV3", "AclnnquantmatmulweightnzQuantbatchmatmulvQuantbatchmatmulv"},
        CoreType.MIX,
    )
    TransposeQuantBatchMatMul = ({"TransposeQuantBatchMatMul"}, CoreType.AIC)
    HstuDenseForwardFuxi = ({"HstuDenseForwardFuxi", "Hstu", "HstuDenseForward"}, CoreType.MIX)
    AscendQuantV2 = ({"AscendQuantV2"}, CoreType.AIV)
    DynamicQuant = ({"DynamicQuant"}, CoreType.AIV)
    DynamicMxQuant = ({"DynamicMxQuant"}, CoreType.AIV)
    Cumsum = ({"Cumsum"}, CoreType.AIV)
    Equal = ({"Equal"}, CoreType.AIV)
    BatchMatMul = ({"BatchMatMul", "BatchMatMulV2"}, CoreType.AIC)
    FlashAttention = ({"FlashAttention", "FlashAttentionScore"}, CoreType.MIX)
    FlashAttentionV2 = ({"FlashAttentionV2", "flash_attention_v2"}, CoreType.MIX)
    # Source-faithful sibling derived from the AscendC flash_attention_score arch22 kernel;
    # distinct aliases so it does not collide with the tilelang-derived FlashAttention.
    FlashAttentionAscendC = ({"FlashAttentionAscendC", "flash_attention_ascend_c"}, CoreType.MIX)
    FfnAscendC = ({"FfnAscendC", "FFNAscendC", "ffn_ascend_c"}, CoreType.MIX)
    LayerNormV4AscendC = ({"LayerNormV4AscendC", "layer_norm_v4_ascend_c"}, CoreType.AIV)
    FlashAttentionGrad = ({"FlashAttentionGrad", "FlashAttentionScoreGrad"}, CoreType.MIX)
    FusedInferAttentionScore = ({"FusedInferAttentionScore"}, CoreType.MIX)
    UnpadFlashAttentionMlaBF16NdKernel = (
        {"UnpadFlashAttentionMlaBF16NdKernel", "UnpadFlashAttentionBF16NdKernel"}, CoreType.MIX)
    MoeDistributeDispatchV2 = ({"MoeDistributeDispatchV2"}, CoreType.AIV)
    MoeDistributeCombineV2 = ({"MoeDistributeCombineV2"}, CoreType.AIV)
    MoeDistributeDispatchV3 = ({"MoeDistributeDispatchV3"}, CoreType.AIV)
    MoeDistributeCombineV3 = ({"MoeDistributeCombineV3"}, CoreType.AIV)
    ConcatD = ({"ConcatD"}, CoreType.AIV)
    TritonOp = ({"TTIR"}, CoreType.AIV)  # NEXT -- TritonOp暂时只有AIV类型的算子
    HIVM = ({"HIVM"}, CoreType.MIX)
    TopKV2 = ({"TopKV2", "TopK"}, CoreType.AIV)
    MoeGatingTopK = ({"MoeGatingTopK", "FusedCastAddTopkDivKernel"}, CoreType.AIV)
    MoeGatingTopKHash = ({"MoeGatingTopKHash", "Moegatingtopkhash"}, CoreType.AIV)
    InplacePartialRotaryMul = ({"InplacePartialRotaryMul", "Inplacepartialrotarymul"}, CoreType.AIV)
    VllmQuantLightningIndexer = ({"VllmQuantLightningIndexer"}, CoreType.MIX)
    ApplyTopKTopPCustom = ({"ApplyTopKTopPCustom", "apply_top_k_top_p_custom"}, CoreType.AIV)
    MultiHeadLatentAttention = ({"MultiHeadLatentAttention", "MLAKernel"}, CoreType.MIX)
    RINGMLAPrefillBF16Kernel = ({"RINGMLAPrefillBF16Kernel"}, CoreType.MIX)
    ReduceSum = ({"ReduceSum"}, CoreType.AIV)
    GreaterEqual = ({"GreaterEqual", "Greater"}, CoreType.AIV)
    Slice = ({"Slice", "SliceV2", "SliceAiCore"}, CoreType.AIV)
    ReduceMax = ({"ReduceMax"}, CoreType.AIV)
    ReduceMin = ({"ReduceMin"}, CoreType.AIV)
    ReduceMean = ({"ReduceMean"}, CoreType.AIV)
    Softmax = ({"Softmax", "SoftmaxV2"}, CoreType.AIV)
    Gather = ({"Gather", "GatherV2", "GatherV3"}, CoreType.AIV)
    PageAttention = ({"PagedAttentionMaskNdKernel"}, CoreType.MIX)
    # DeepSeek V4 专用 attention 算子（避免互相覆盖）
    # alias 同时覆盖 PascalCase 类名风格、CamelCase 简写和历史 snake_case 名称。
    CompressedFlashAttention = (
        {"CompressedFlashAttention", "NpuCfaAttention", "CfaAttention", "npu_cfa_attention", "cfa_attention"},
        CoreType.MIX,
    )
    SlidingWindowAttention = (
        {"SlidingWindowAttention", "WinAttention", "sliding_window_attention", "win_attention"},
        CoreType.MIX,
    )
    SparseCompressFlashAttention = (
        {"SparseCompressFlashAttention", "sparse_compress_flash_attention"},
        CoreType.MIX,
    )
    SelectV2 = ({"SelectV2", "AclnnswhereSelectvaicoreSelectv"}, CoreType.AIV)
    Triu = ({"Triu"}, CoreType.AIV)
    LightningIndexer = ({"LightningIndexer"}, CoreType.MIX)
    QuantLightningIndexer = ({"QuantLightningIndexer"}, CoreType.MIX)
    SparseFlashAttention = ({"SparseFlashAttention"}, CoreType.MIX)
    KvQuantSparseAttnSharedkv = ({"KvQuantSparseAttnSharedkv"}, CoreType.MIX)
    SparseAttnSharedkv = ({"SparseAttnSharedkv"}, CoreType.MIX)
    TransposeBatchMatMul = ({"TransposeBatchMatMul"}, CoreType.AIC)
    Index = ({"Index"}, CoreType.AIV)
    Transpose = ({"Transpose"}, CoreType.AIV)
    Cast = ({"Cast", "DtypeCast"}, CoreType.AIV)
    Compressor = ({"Compressor"}, CoreType.MIX)
    HcPre = ({"HcPre"}, CoreType.MIX)
    HcPreTriton = ({"HcPreTriton"}, CoreType.MIX)
    HcPost = ({"HcPost"}, CoreType.AIV)
    HcPostTriton = ({"HcPostTriton"}, CoreType.AIV)
    HcTilelang = ({"HcTilelang"}, CoreType.MIX)
    HcUnfused = ({"HcUnfused"}, CoreType.MIX)
    MropeGolden = ({"MropeGolden"}, CoreType.MIX)
    MatMulMrope = ({"MatMulMrope"}, CoreType.MIX)
    ViewCopy = ({"ViewCopy", "Copy", "CopyInplace"}, CoreType.AIV)
    ScatterNdUpdate = ({"ScatterNdUpdate"}, CoreType.AIV)
    FloorDiv = ({"FloorDiv"}, CoreType.CPU)
    PadV3 = ({"PadV3"}, CoreType.CPU)
    ScatterElements = ({"ScatterElements"}, CoreType.CPU)
    SparseAttnSharedkvMetadata = ({"SparseAttnSharedkvMetadata"}, CoreType.CPU)
    DequantSwigluQuant = ({"DequantSwigluQuant"}, CoreType.AIV)
    RotaryPositionEmbedding = ({"RotaryPositionEmbedding"}, CoreType.AIV)
    HcPreInvRms = ({"HcPreInvRms"}, CoreType.AIV)
    HcPreSinkhorn = ({"HcPreSinkhorn"}, CoreType.AIV)
    Swiglu = ({"Swiglu"}, CoreType.AIV)
    Sigmoid = ({"Sigmoid"}, CoreType.AIV)
    Fill = ({"Fill", "AclnninplacefillscalarFillaicoreFill"}, CoreType.AIV)
    Argmax = ({"Argmax"}, CoreType.AIV)
    Rsubs = ({"Rsubs", "AclnnrsubsSubaicoreSub"}, CoreType.AIV)
    RealDiv = ({"RealDiv", "AclnndivRealdivaicoreRealdiv"}, CoreType.AIV)
    Pows = ({"Pows", "AclnnpowtensorscalarPowsaicorePows"}, CoreType.AIV)
    Rsqrt = ({"Rsqrt", "AclnnrsqrtRsqrtaicoreRsqrt"}, CoreType.AIV)
    Tile = ({"Tile", "AclnnrepeatTileaicoreTile"}, CoreType.AIV)
    Sort = ({"Sort", "AclnnsortSortaicoreSort"}, CoreType.AIV)
    BroadcastTo = (
        {
            "BroadcastTo",
            "aclnnindexputimplBroadcasttoaicoreBroadcastto",
            "AclnninplacecopyBroadcasttoaicoreBroadcastto",
        },
        CoreType.AIV,
    )
    # GLM-5.1 模块级算子 (DSA = Lightning Indexer + Sparse MLA, MoE 沿用 DeepseekV3)
    GlmSparseMla = ({"GlmSparseMla", "GLMSparseMla"}, CoreType.MIX)
    GlmLightningIndexer = ({"GlmLightningIndexer", "GLMLightningIndexer"}, CoreType.MIX)

    def __init__(self, desc, core_type):
        """初始化实例。"""
        self.desc = desc
        self.core_type = core_type

    @staticmethod
    def from_str(op_type_str: str):
        """处理 `from_str` 的职责。"""
        for op_type in OpType:
            if op_type_str.lower() in {s.lower() for s in op_type.desc}:
                return op_type

        raise ValueError(f"don't support {op_type_str} now")


class VecOpType(Enum):
    """处理 `VecOpType` 的职责。"""
    SET_CMP_MASK = "SET_CMP_MASK"
    VMUL = "VMUL"
    VMAX = "VMAX"
    VMAXS = "VMAXS"
    VMAXS_RAW = "VMAXS_RAW"
    VEXP = "VEXP"
    VSUB = "VSUB"
    VSUBS = "VSUBS"
    VABS = "VABS"
    VMINS = "VMINS"
    VMINS_RAW = "VMINS_RAW"
    VCGMAX = "VCGMAX"
    BRCB = "BRCB"
    VCOPY = "VCOPY"
    VCGADD = "VCGADD"
    VSEL = "VSEL"
    # mode=2 VSEL has a distinct count-mask/CMPMASK dependency profile on
    # dav-c220.
    VSEL_MODE2 = "VSEL_MODE2"
    CMPV_EQ = "CMPV_EQ"
    CONV_F162S8R = "CONV_F162S8R"
    VECTOR_DUP = "VECTOR_DUP"
    VADD = "VADD"
    VMULS = "VMULS"
    VADDS = "VADDS"
    VDIV = "VDIV"
    VDIVS = "VDIVS"
    VBRCB = "VBRCB"
    VCADD = "VCADD"
    MOVEV = "MOVEV"
    VSQRT = "VSQRT"
    VRSQRT = "VRSQRT"
    VMUL_SELF = "VMUL_SELF"
    CONV_F322S32R = "CONV_F322S32R"
    CONV_DEQ = "CONV_DEQ"
    CONV_BF162F32 = "CONV_BF162F32"
    CONV_S322F32 = "CONV_S322F32"
    CONV_F322BF16 = "CONV_F322BF16"
    CONV_F322BF16A = "CONV_F322BF16A"
    RELU = "RELU"
    VLRELU = "VLRELU"
    CONV_F162F32 = "CONV_F162F32"
    LOG = "LOG"
    CONV_F322F16 = "CONV_F322F16"
    CONV_F322F16A = "CONV_F322F16A"
    CONV_F322F16O = "CONV_F322F16O"
    AXPY = "AXPY"
    SILU = 'SILU'
    CMPV_GE = 'CMPV_GE'
    VREDUCEV2 = 'VREDUCEV2'
    NULL_OP = "NULL_OP"
    VCMPV_NE = "VCMPV_NE"
    VCMPV_GE = "VCMPV_GE"
    VCMPV_GT = "VCMPV_GT"
    VCMPV_LT = "VCMPV_LT"
    VCMPV_LE = "VCMPV_LE"
    VCMPVS_EQ = "VCMPVS_EQ"
    VMIN = "VMIN"
    CMPY = "CMPY"
    VCGMIN = "VCGMIN"
    VTRANS = "VTRANS"
    VBS32 = 'VBS32'
    VMS4V2 = 'VMS4V2'
    VCMAX = "VCMAX"
    VCMIN = "VCMIN"
    VCONV = "VCONV"
    MOVEMASK1 = "MOVEMASK1"
    MOVEMASK2 = "MOVEMASK2"

    def __init__(self, desc, vec_op_depend_on=0):
        """
        vector基础操作
        :param desc:                算子名称
        :param vec_op_depend_on:    当前操作的操作计算取决于哪个输入的计算数量，< 0表示取决于输出矩阵， >= 0表示取决于输入矩阵
        """
        self.desc = desc
        self.vec_op_depend_on = vec_op_depend_on

    def __str__(self):
        """返回实例的可读表示。"""
        return self.desc

    @staticmethod
    def from_str(vec_op_type_str: str):
        """处理 `from_str` 的职责。"""
        for vec_op_type in VecOpType:
            if vec_op_type_str.upper() in vec_op_type.desc:
                return vec_op_type

        vec_op_type_str


class TileFormat(Enum):
    """处理 `TileFormat` 的职责。"""
    ND = (0, "ND")
    NZ = (1, "NZ")
    NCHW = (2, "NCHW")
    NHWC = (3, "NHWC")
    NC1HWC0 = (4, "NC1HWC0")

    def __init__(self, order, desc):
        """初始化实例。"""
        self.order = order
        self.desc = desc

    @staticmethod
    def from_str(format_str: "'TileFormat' | str"):
        """处理 `from_str` 的职责。"""
        if isinstance(format_str, TileFormat):
            return format_str
        else:
            for tile_format in TileFormat:
                if tile_format.desc == format_str:
                    return tile_format
            raise ValueError(f"TileFormat.from_str, {format_str} is not a valid TileFormat")


class DType(Enum):
    """处理 `DType` 的职责。"""
    FP16 = (2, "FP16")
    FP8 = (1, "FP8")
    FP4 = (0.5, "FP4")  # Packed storage: two FP4 elements per byte.
    INT8 = (1, "INT8")
    FP32 = (4, "FP32")
    HF32 = (4, "HF32")
    BF16 = (2, "BF16")
    INT32 = (4, "INT32")
    INT16 = (2, "INT16")
    UINT64 = (8, "UINT64")
    INT64 = (8, "INT64")
    UNDEFINED = (0, "UNDEFINED")  # 数据类型UNDEFINED的情况对应的输入shape为空
    BOOL = (1, "BOOL")
    UINT8 = (1, "UINT8")

    def __init__(self, size, desc):
        """初始化实例。"""
        self.size = size
        self.desc = desc

    @staticmethod
    def from_str(precision_str):
        """处理 `from_str` 的职责。"""
        if precision_str in {"FLOAT16", "FP16"}:
            return DType.FP16
        elif precision_str in {"FLOAT32", "FLOAT", "FP32", ""}:  # 默认值
            return DType.FP32
        elif precision_str in {"FP8", "FLOAT8_E4M3FN", "FLOAT8"}:
            return DType.FP8
        elif precision_str == "FP4":
            return DType.FP4
        elif precision_str == "INT8":
            return DType.INT8
        elif precision_str == "BOOL":
            return DType.BOOL
        elif precision_str in {"BF16", "DT_BF16", "BFLOAT16"}:
            return DType.BF16
        elif precision_str == "INT32":
            return DType.INT32
        elif precision_str == "UINT64":
            return DType.UINT64
        elif precision_str == "INT64":
            return DType.INT64
        elif precision_str == "UINT8":
            return DType.UINT8
        elif precision_str == "HF32":
            return DType.HF32
        elif precision_str in {"DT_UNDEFINED", "UNDEFINED"}:
            return DType.UNDEFINED
        else:
            raise ValueError(
                f"precision {precision_str} is not supported"
            )
