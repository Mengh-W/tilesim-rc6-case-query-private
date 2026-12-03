# Copyright (c) Huawei Technologies Co., Ltd. 2026- 2026. All rights reserved.
"""提供当前模块的相关实现。"""

from __future__ import annotations

from enum import Enum

from core.common.entity import CoreUnit


class VInstClass(Enum):
    """处理 `VInstClass` 的职责。"""
    LOAD = "load"
    STORE = "store"
    MEMORY = "memory"
    CUBE = "cube"
    COMPUTE = "compute"
    SCALAR = "scalar"
    CONTROL = "control"
    PLACEHOLDER = "placeholder"


class CcePipe(str, Enum):
    """处理 `CcePipe` 的职责。"""
    PIPE_V = "PIPE_V"
    PIPE_M = "PIPE_M"
    PIPE_MTE1 = "PIPE_MTE1"
    PIPE_MTE2 = "PIPE_MTE2"
    PIPE_MTE3 = "PIPE_MTE3"
    PIPE_FIX = "PIPE_FIX"
    PIPE_S = "PIPE_S"
    PIPE_ALL = "PIPE_ALL"

    @classmethod
    def from_value(cls, value: "CcePipe | str") -> "CcePipe":
        """处理 `from_value` 的职责。"""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"pipe must be CcePipe or str, got {type(value).__name__}")
        for item in cls:
            if value == item.value or value == item.name:
                return item
        raise ValueError(f"unknown CCE pipe: {value!r}")


class CceHardEvent(str, Enum):
    """处理 `CceHardEvent` 的职责。"""
    MTE2_MTE1 = "MTE2_MTE1"
    MTE1_MTE2 = "MTE1_MTE2"
    MTE2_MTE3 = "MTE2_MTE3"
    MTE3_MTE2 = "MTE3_MTE2"
    MTE1_M = "MTE1_M"
    M_MTE1 = "M_MTE1"
    MTE2_V = "MTE2_V"
    V_MTE2 = "V_MTE2"
    MTE3_V = "MTE3_V"
    V_MTE3 = "V_MTE3"
    M_V = "M_V"
    M_S = "M_S"
    V_M = "V_M"
    S_V = "S_V"
    V_S = "V_S"
    V_V = "V_V"
    MTE3_MTE1 = "MTE3_MTE1"
    MTE1_MTE3 = "MTE1_MTE3"
    MTE1_V = "MTE1_V"
    MTE2_M = "MTE2_M"
    M_MTE2 = "M_MTE2"
    S_MTE2 = "S_MTE2"
    MTE2_S = "MTE2_S"
    V_MTE1 = "V_MTE1"
    S_MTE3 = "S_MTE3"
    MTE3_S = "MTE3_S"
    M_FIX = "M_FIX"
    FIX_M = "FIX_M"
    FIX_MTE3 = "FIX_MTE3"
    FIX_MTE2 = "FIX_MTE2"
    MTE2_FIX = "MTE2_FIX"
    FIX_S = "FIX_S"
    MTE1_FIX = "MTE1_FIX"
    FIX_MTE1 = "FIX_MTE1"
    FIX_FIX = "FIX_FIX"
    FIX_V = "FIX_V"
    MAX = "MAX"

    @classmethod
    def from_value(cls, value: "CceHardEvent | str") -> "CceHardEvent":
        """处理 `from_value` 的职责。"""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"event must be CceHardEvent or str, got {type(value).__name__}")
        text = value.removeprefix("HardEvent::")
        for item in cls:
            if text == item.value or text == item.name:
                return item
        raise ValueError(f"unknown CCE hard event: {value!r}")

    @property
    def pipes(self) -> tuple[CcePipe, CcePipe]:
        """处理 `pipes` 的职责。"""
        if self is CceHardEvent.MAX:
            raise ValueError("HardEvent::MAX has no source or destination pipe")
        src, dst = self.value.split("_", maxsplit=1)
        return CcePipe[f"PIPE_{src}"], CcePipe[f"PIPE_{dst}"]


class VInst(Enum):
    # ---- CONTROL / MASK ----
    """处理 `VInst` 的职责。"""
    PIPE_BARRIER = ("PIPE_BARRIER", VInstClass.CONTROL)
    SET_FLAG = ("SET_FLAG", VInstClass.CONTROL)
    WAIT_FLAG = ("WAIT_FLAG", VInstClass.CONTROL)
    SET_MASK_COUNT = ("SET_MASK_COUNT", VInstClass.CONTROL)
    SET_MASK_NORM = ("SET_MASK_NORM", VInstClass.CONTROL)
    # dav_c220 kernel_operator_vec_cmp_impl.h: SetCmpMaskImpl/GetCmpMaskImpl.
    SET_CMP_MASK = ("SET_CMP_MASK", VInstClass.CONTROL)
    GET_CMP_MASK = ("GET_CMP_MASK", VInstClass.CONTROL)
    SET_MOV_PAD_VAL = ("SET_MOV_PAD_VAL", VInstClass.CONTROL)
    SET_MTE2_NZ_PARA = ("SET_MTE2_NZ_PARA", VInstClass.CONTROL)
    SET_PAD_CNT_NDDMA = ("SET_PAD_CNT_NDDMA", VInstClass.CONTROL)
    SET_LOOP0_STRIDE_NDDMA = ("SET_LOOP0_STRIDE_NDDMA", VInstClass.CONTROL)
    SET_LOOP1_STRIDE_NDDMA = ("SET_LOOP1_STRIDE_NDDMA", VInstClass.CONTROL)
    SET_LOOP2_STRIDE_NDDMA = ("SET_LOOP2_STRIDE_NDDMA", VInstClass.CONTROL)
    SET_LOOP3_STRIDE_NDDMA = ("SET_LOOP3_STRIDE_NDDMA", VInstClass.CONTROL)
    SET_LOOP4_STRIDE_NDDMA = ("SET_LOOP4_STRIDE_NDDMA", VInstClass.CONTROL)
    SET_PCIE_RD_CTRL = ("SET_PCIE_RD_CTRL", VInstClass.CONTROL)
    SET_PAD_VAL_NDDMA = ("SET_PAD_VAL_NDDMA", VInstClass.CONTROL)
    SET_VA_REG_SB = ("SET_VA_REG_SB", VInstClass.CONTROL)
    VLD_VA_REG = ("VLD_VA_REG", VInstClass.CONTROL)
    VMASK = ("VMASK", VInstClass.CONTROL)
    # A5 register intrinsics are retained even if a VF backend lacks timing.
    POR = ("POR", VInstClass.COMPUTE)
    PAND = ("PAND", VInstClass.COMPUTE)
    MOVVP = ("MOVVP", VInstClass.COMPUTE)
    PSTU = ("PSTU", VInstClass.STORE)
    VLDSX2 = ("VLDSX2", VInstClass.LOAD)
    VLDAS = ("VLDAS", VInstClass.LOAD)
    VLDUS = ("VLDUS", VInstClass.LOAD)
    VCI = ("VCI", VInstClass.COMPUTE)
    VOR = ("VOR", VInstClass.COMPUTE)
    VINTLV = ("VINTLV", VInstClass.COMPUTE)
    VDINTLV = ("VDINTLV", VInstClass.COMPUTE)
    VCVT_BF16_TO_F32 = ("VCVT_BF16_TO_F32", VInstClass.COMPUTE)
    VCVT_S32_TO_U8 = ("VCVT_S32_TO_U8", VInstClass.COMPUTE)

    # ---- AIV SCALAR / VECTOR-TO-SCALAR HANDOFF ----
    # These are real scalar-side steps retained by composite Ascend C APIs.
    # They are separate from API identities so one architecture profile can
    # price the same operation wherever CANN emits it.
    GET_ACC_VAL = ("GET_ACC_VAL", VInstClass.SCALAR)
    SCALAR_UB_LOAD = ("SCALAR_UB_LOAD", VInstClass.SCALAR)
    SCALAR_UB_STORE = ("SCALAR_UB_STORE", VInstClass.SCALAR)
    SCALAR_OP = ("SCALAR_OP", VInstClass.SCALAR)
    SCALAR_FADD = ("SCALAR_FADD", VInstClass.SCALAR)
    SCALAR_FSQRT = ("SCALAR_FSQRT", VInstClass.SCALAR)
    SCALAR_FDIV = ("SCALAR_FDIV", VInstClass.SCALAR)

    # ---- MEMORY / LSU ----
    VLDS = ("VLDS", VInstClass.LOAD)
    VSTS = ("VSTS", VInstClass.STORE)
    COPY_UBUF_TO_UBUF = ("COPY_UBUF_TO_UBUF", VInstClass.MEMORY)
    COPY_UBUF_TO_CBUF = ("COPY_UBUF_TO_CBUF", VInstClass.MEMORY)
    COPY_CBUF_TO_UBUF = ("COPY_CBUF_TO_UBUF", VInstClass.MEMORY)
    COPY_GM_TO_UBUF = ("COPY_GM_TO_UBUF", VInstClass.MEMORY)
    COPY_UBUF_TO_GM = ("COPY_UBUF_TO_GM", VInstClass.MEMORY)
    COPY_GM_TO_UBUF_ALIGN_B8 = ("COPY_GM_TO_UBUF_ALIGN_B8", VInstClass.MEMORY)
    COPY_GM_TO_UBUF_ALIGN_B16 = ("COPY_GM_TO_UBUF_ALIGN_B16", VInstClass.MEMORY)
    COPY_GM_TO_UBUF_ALIGN_B32 = ("COPY_GM_TO_UBUF_ALIGN_B32", VInstClass.MEMORY)
    COPY_UBUF_TO_GM_ALIGN_B8 = ("COPY_UBUF_TO_GM_ALIGN_B8", VInstClass.MEMORY)
    COPY_UBUF_TO_GM_ALIGN_B16 = ("COPY_UBUF_TO_GM_ALIGN_B16", VInstClass.MEMORY)
    COPY_UBUF_TO_GM_ALIGN_B32 = ("COPY_UBUF_TO_GM_ALIGN_B32", VInstClass.MEMORY)
    COPY_GM_TO_CBUF = ("COPY_GM_TO_CBUF", VInstClass.MEMORY)
    COPY_CBUF_TO_GM = ("COPY_CBUF_TO_GM", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_ND2NZ_B8 = ("COPY_GM_TO_CBUF_ND2NZ_B8", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_ND2NZ_B16 = ("COPY_GM_TO_CBUF_ND2NZ_B16", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_ND2NZ_B32 = ("COPY_GM_TO_CBUF_ND2NZ_B32", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_MULTI_ND2NZ_B8 = ("COPY_GM_TO_CBUF_MULTI_ND2NZ_B8", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_MULTI_ND2NZ_B16 = ("COPY_GM_TO_CBUF_MULTI_ND2NZ_B16", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_MULTI_ND2NZ_B32 = ("COPY_GM_TO_CBUF_MULTI_ND2NZ_B32", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_MULTI_DN2NZ_B8 = ("COPY_GM_TO_CBUF_MULTI_DN2NZ_B8", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_MULTI_DN2NZ_B16 = ("COPY_GM_TO_CBUF_MULTI_DN2NZ_B16", VInstClass.MEMORY)
    COPY_GM_TO_CBUF_MULTI_DN2NZ_B32 = ("COPY_GM_TO_CBUF_MULTI_DN2NZ_B32", VInstClass.MEMORY)
    NDDMA_OUT_TO_UB_B8 = ("NDDMA_OUT_TO_UB_B8", VInstClass.MEMORY)
    NDDMA_OUT_TO_UB_B16 = ("NDDMA_OUT_TO_UB_B16", VInstClass.MEMORY)
    NDDMA_OUT_TO_UB_B32 = ("NDDMA_OUT_TO_UB_B32", VInstClass.MEMORY)
    COPY_CBUF_TO_CC = ("COPY_CBUF_TO_CC", VInstClass.MEMORY)

    # ---- CROSS-CORE / LOAD-DATA CONTROL ----
    FFTS_CROSS_CORE_SYNC = ("FFTS_CROSS_CORE_SYNC", VInstClass.CONTROL)
    WAIT_FLAG_DEV = ("WAIT_FLAG_DEV", VInstClass.CONTROL)
    SET_INTRA_BLOCK = ("SET_INTRA_BLOCK", VInstClass.CONTROL)
    WAIT_INTRA_BLOCK = ("WAIT_INTRA_BLOCK", VInstClass.CONTROL)
    SET_L3D_RPT = ("SET_L3D_RPT", VInstClass.CONTROL)
    SET_FMATRIX = ("SET_FMATRIX", VInstClass.CONTROL)
    SET_FMATRIX_B = ("SET_FMATRIX_B", VInstClass.CONTROL)
    SET_HF32_MODE = ("SET_HF32_MODE", VInstClass.CONTROL)
    DATA_CACHE_CLEAN_AND_INVALID = ("DATA_CACHE_CLEAN_AND_INVALID", VInstClass.CONTROL)
    SET_ATOMIC_ADD = ("SET_ATOMIC_ADD", VInstClass.CONTROL)
    SET_ATOMIC_MAX = ("SET_ATOMIC_MAX", VInstClass.CONTROL)
    SET_ATOMIC_MIN = ("SET_ATOMIC_MIN", VInstClass.CONTROL)
    SET_ATOMIC_NONE = ("SET_ATOMIC_NONE", VInstClass.CONTROL)
    ASC_SYNCTHREADS = ("ASC_SYNCTHREADS", VInstClass.CONTROL)
    ASC_VF_CALL = ("ASC_VF_CALL", VInstClass.CONTROL)
    HSET_FLAG = ("HSET_FLAG", VInstClass.CONTROL)
    HWAIT_FLAG = ("HWAIT_FLAG", VInstClass.CONTROL)

    # A2/A3 load-data leaves. 2D and 3D-v2 have different repeat/work
    # semantics and therefore remain distinct even though both run on MTE1.
    LOAD2D = ("LOAD2D", VInstClass.MEMORY)
    LOAD3D = ("LOAD3D", VInstClass.MEMORY)
    # dav_c310 standard 2D L1 -> L0 matrix loads.
    LOAD_CBUF_TO_CA = ("LOAD_CBUF_TO_CA", VInstClass.MEMORY)
    LOAD_CBUF_TO_CB = ("LOAD_CBUF_TO_CB", VInstClass.MEMORY)
    # dav_c310 MX LoadData emits one packed-data leaf followed by one
    # sideband-scale leaf.  Keep A/B variants distinct because they target
    # different physical L0 buffers and bandwidth paths.
    LOAD_CBUF_TO_CA_S4 = ("LOAD_CBUF_TO_CA_S4", VInstClass.MEMORY)
    LOAD_CBUF_TO_CB_S4 = ("LOAD_CBUF_TO_CB_S4", VInstClass.MEMORY)
    LOAD_CBUF_TO_CA_MX = ("LOAD_CBUF_TO_CA_MX", VInstClass.MEMORY)
    LOAD_CBUF_TO_CB_MX = ("LOAD_CBUF_TO_CB_MX", VInstClass.MEMORY)
    # dav_c220 LoadDataWithTranspose: L1 -> L0A/L0B transpose moves.
    LOAD_CBUF_TO_CA_TRANSPOSE = ("LOAD_CBUF_TO_CA_TRANSPOSE", VInstClass.MEMORY)
    LOAD_CBUF_TO_CB_TRANSPOSE = ("LOAD_CBUF_TO_CB_TRANSPOSE", VInstClass.MEMORY)

    # ---- CUBE ----
    MAD = ("MAD", VInstClass.CUBE)
    MAD_MX = ("MAD_MX", VInstClass.CUBE)

    # ---- FIXPIPE (AIC_FIXPIPE) ----
    # L0C -> L1
    COPY_MTX_CC_TO_CBUF = ("COPY_MTX_CC_TO_CBUF", VInstClass.MEMORY)
    # L0C -> GM
    COPY_MTX_CC_TO_GM = ("COPY_MTX_CC_TO_GM", VInstClass.MEMORY)
    # L0C -> UB (dav_c310 / arch35)
    COPY_MTX_CC_TO_UB = ("COPY_MTX_CC_TO_UB", VInstClass.MEMORY)
    # L1 (cbuf) -> fixpipe buffer (fbuf)
    COPY_CBUF_TO_FBUF = ("COPY_CBUF_TO_FBUF", VInstClass.MEMORY)
    # set fixpipe buffer physical address (FPC)
    SET_FPC = ("SET_FPC", VInstClass.CONTROL)
    # set ND parameter for NZ2ND/NZ2DN fixpipe path
    SET_ND_PARA = ("SET_ND_PARA", VInstClass.CONTROL)
    SET_LOOP3_PARA = ("SET_LOOP3_PARA", VInstClass.CONTROL)
    DCCI = ("DCCI", VInstClass.CONTROL)
    GET_AR = ("GET_AR", VInstClass.CONTROL)
    GET_CTRL = ("GET_CTRL", VInstClass.CONTROL)
    SET_CTRL = ("SET_CTRL", VInstClass.CONTROL)
    SBITSET0 = ("SBITSET0", VInstClass.CONTROL)
    SBITSET1 = ("SBITSET1", VInstClass.CONTROL)
    VNCHWCONV = ("VNCHWCONV", VInstClass.COMPUTE)
    # set scalar quant pre value (deq scalar)
    SET_QUANT_PRE = ("SET_QUANT_PRE", VInstClass.CONTROL)
    # ---- VECTOR ARITHMETIC ----
    VABS = ("VABS", VInstClass.COMPUTE)
    VADD = ("VADD", VInstClass.COMPUTE)
    VADDS = ("VADDS", VInstClass.COMPUTE)
    AXPY = ("AXPY", VInstClass.COMPUTE)
    VDIV = ("VDIV", VInstClass.COMPUTE)
    VDIVS = ("VDIVS", VInstClass.COMPUTE)
    VEXP = ("VEXP", VInstClass.COMPUTE)
    VLN = ("VLN", VInstClass.COMPUTE)
    VLRELU = ("VLRELU", VInstClass.COMPUTE)
    VMAX = ("VMAX", VInstClass.COMPUTE)
    VMAXS = ("VMAXS", VInstClass.COMPUTE)
    VMIN = ("VMIN", VInstClass.COMPUTE)
    VMINS = ("VMINS", VInstClass.COMPUTE)
    VMUL = ("VMUL", VInstClass.COMPUTE)
    VMULS = ("VMULS", VInstClass.COMPUTE)
    VRSQRT = ("VRSQRT", VInstClass.COMPUTE)
    VSQRT = ("VSQRT", VInstClass.COMPUTE)
    VSUB = ("VSUB", VInstClass.COMPUTE)

    # ---- VECTOR REDUCE / BROADCAST / SELECT ----
    VBR = ("VBR", VInstClass.COMPUTE)
    VBRCB = ("VBRCB", VInstClass.COMPUTE)
    VEXPDIF = ("VEXPDIF", VInstClass.COMPUTE)
    VCVT_F32_TO_BF16 = ("VCVT_F32_TO_BF16", VInstClass.COMPUTE)
    VSSTB = ("VSSTB", VInstClass.STORE)
    VSTUS = ("VSTUS", VInstClass.STORE)
    VSTAS = ("VSTAS", VInstClass.STORE)
    VCADD = ("VCADD", VInstClass.COMPUTE)
    VCGADD = ("VCGADD", VInstClass.COMPUTE)
    VCGMAX = ("VCGMAX", VInstClass.COMPUTE)
    VCGMIN = ("VCGMIN", VInstClass.COMPUTE)
    VCMAX = ("VCMAX", VInstClass.COMPUTE)
    VCMIN = ("VCMIN", VInstClass.COMPUTE)
    VCOPY = ("VCOPY", VInstClass.COMPUTE)
    VSEL = ("VSEL", VInstClass.COMPUTE)
    VTRANS = ("VTRANS", VInstClass.COMPUTE)

    # ---- VECTOR COMPARE / LOGICAL / MASK EXTRACT ----
    CMPV_EQ = ("CMPV_EQ", VInstClass.COMPUTE)
    MOVEMASK1 = ("MOVEMASK1", VInstClass.COMPUTE)
    MOVEMASK2 = ("MOVEMASK2", VInstClass.COMPUTE)
    VAND = ("VAND", VInstClass.COMPUTE)
    VCMP_EQ = ("VCMP_EQ", VInstClass.COMPUTE)
    VCMP_GE = ("VCMP_GE", VInstClass.COMPUTE)
    VCMP_GT = ("VCMP_GT", VInstClass.COMPUTE)
    VCMP_LE = ("VCMP_LE", VInstClass.COMPUTE)
    VCMP_LT = ("VCMP_LT", VInstClass.COMPUTE)
    VCMP_NE = ("VCMP_NE", VInstClass.COMPUTE)
    VCMPVS_EQ = ("VCMPVS_EQ", VInstClass.COMPUTE)
    VCMPV_GE = ("VCMPV_GE", VInstClass.COMPUTE)
    VCMPV_GT = ("VCMPV_GT", VInstClass.COMPUTE)
    VCMPV_LT = ("VCMPV_LT", VInstClass.COMPUTE)
    VCMPV_LE = ("VCMPV_LE", VInstClass.COMPUTE)
    VCMPV_NE = ("VCMPV_NE", VInstClass.COMPUTE)

    # ---- VECTOR DUP / SHIFT ----
    VDUP = ("VDUP", VInstClass.COMPUTE)
    VECTOR_DUP = ("VECTOR_DUP", VInstClass.COMPUTE)
    VSHLS = ("VSHLS", VInstClass.COMPUTE)
    VSHRS = ("VSHRS", VInstClass.COMPUTE)

    # ---- VECTOR SORT / MERGE / GATHER (proposal + reducev2 family) ----
    # dav_c220: vbitsort (Sort32), vmrgsort4 (MrgSort), get_vms4_sr (MrgSort
    # exhausted-suspension readback), vreducev2 (GatherMask), vextract/vconcat
    # (proposal extract/concat), init_global_memory (InitGlobalMemory GM fill).
    VBITSORT = ("VBITSORT", VInstClass.COMPUTE)
    VMRGSORT4 = ("VMRGSORT4", VInstClass.COMPUTE)
    GET_RSVD_CNT = ("GET_RSVD_CNT", VInstClass.CONTROL)
    VBS32 = ("VBS32", VInstClass.COMPUTE)
    VMS4V2 = ("VMS4V2", VInstClass.COMPUTE)
    GET_VMS4_SR = ("GET_VMS4_SR", VInstClass.COMPUTE)
    VREDUCEV2 = ("VREDUCEV2", VInstClass.COMPUTE)
    VEXTRACT = ("VEXTRACT", VInstClass.COMPUTE)
    VCONCAT = ("VCONCAT", VInstClass.COMPUTE)
    INIT_GLOBAL_MEMORY = ("INIT_GLOBAL_MEMORY", VInstClass.STORE)

    # ---- ACTIVATION / SPECIAL ----
    LOG = ("LOG", VInstClass.COMPUTE)
    RELU = ("RELU", VInstClass.COMPUTE)

    # ---- CONVERT ----
    CONV_BF162F32 = ("CONV_BF162F32", VInstClass.COMPUTE)
    CONV_DEQ = ("CONV_DEQ", VInstClass.COMPUTE)
    CONV_F162F32 = ("CONV_F162F32", VInstClass.COMPUTE)
    CONV_F162S8R = ("CONV_F162S8R", VInstClass.COMPUTE)
    CONV_F322BF16 = ("CONV_F322BF16", VInstClass.COMPUTE)
    CONV_F322F16 = ("CONV_F322F16", VInstClass.COMPUTE)
    CONV_F322S32R = ("CONV_F322S32R", VInstClass.COMPUTE)
    CONV_S322F32 = ("CONV_S322F32", VInstClass.COMPUTE)
    VCVT_F16_TO_F32 = ("VCVT_F16_TO_F32", VInstClass.COMPUTE)
    VCVT_F32_TO_F16 = ("VCVT_F32_TO_F16", VInstClass.COMPUTE)
    VCVT_F32_TO_S32 = ("VCVT_F32_TO_S32", VInstClass.COMPUTE)
    VCVT_S32_TO_F32 = ("VCVT_S32_TO_F32", VInstClass.COMPUTE)

    # CCE conversion op_code variants emitted by current PTO lowering.
    VCONV_BF162F32 = ("VCONV_BF162F32", VInstClass.COMPUTE)
    VCONV_DEQ = ("VCONV_DEQ", VInstClass.COMPUTE)
    VCONV_F162F32 = ("VCONV_F162F32", VInstClass.COMPUTE)
    VCONV_BF162S32 = ("VCONV_BF162S32", VInstClass.COMPUTE)
    VCONV_BF162S32A = ("VCONV_BF162S32A", VInstClass.COMPUTE)
    VCONV_BF162S32C = ("VCONV_BF162S32C", VInstClass.COMPUTE)
    VCONV_BF162S32F = ("VCONV_BF162S32F", VInstClass.COMPUTE)
    VCONV_BF162S32R = ("VCONV_BF162S32R", VInstClass.COMPUTE)
    VCONV_BF162S32Z = ("VCONV_BF162S32Z", VInstClass.COMPUTE)
    VCONV_F162S16A = ("VCONV_F162S16A", VInstClass.COMPUTE)
    VCONV_F162S16C = ("VCONV_F162S16C", VInstClass.COMPUTE)
    VCONV_F162S16F = ("VCONV_F162S16F", VInstClass.COMPUTE)
    VCONV_F162S16R = ("VCONV_F162S16R", VInstClass.COMPUTE)
    VCONV_F162S16Z = ("VCONV_F162S16Z", VInstClass.COMPUTE)
    VCONV_F162S32A = ("VCONV_F162S32A", VInstClass.COMPUTE)
    VCONV_F162S32C = ("VCONV_F162S32C", VInstClass.COMPUTE)
    VCONV_F162S32F = ("VCONV_F162S32F", VInstClass.COMPUTE)
    VCONV_F162S32R = ("VCONV_F162S32R", VInstClass.COMPUTE)
    VCONV_F162S32Z = ("VCONV_F162S32Z", VInstClass.COMPUTE)
    VCONV_F162S8 = ("VCONV_F162S8", VInstClass.COMPUTE)
    VCONV_F162S8A = ("VCONV_F162S8A", VInstClass.COMPUTE)
    VCONV_F162S8C = ("VCONV_F162S8C", VInstClass.COMPUTE)
    VCONV_F162S8F = ("VCONV_F162S8F", VInstClass.COMPUTE)
    VCONV_F162S8R = ("VCONV_F162S8R", VInstClass.COMPUTE)
    VCONV_F162S8Z = ("VCONV_F162S8Z", VInstClass.COMPUTE)
    VCONV_F162U8 = ("VCONV_F162U8", VInstClass.COMPUTE)
    VCONV_F162U8A = ("VCONV_F162U8A", VInstClass.COMPUTE)
    VCONV_F162U8C = ("VCONV_F162U8C", VInstClass.COMPUTE)
    VCONV_F162U8F = ("VCONV_F162U8F", VInstClass.COMPUTE)
    VCONV_F162U8R = ("VCONV_F162U8R", VInstClass.COMPUTE)
    VCONV_F162U8Z = ("VCONV_F162U8Z", VInstClass.COMPUTE)
    VCONV_F322BF16A = ("VCONV_F322BF16A", VInstClass.COMPUTE)
    VCONV_F322BF16C = ("VCONV_F322BF16C", VInstClass.COMPUTE)
    VCONV_F322BF16F = ("VCONV_F322BF16F", VInstClass.COMPUTE)
    VCONV_F322BF16R = ("VCONV_F322BF16R", VInstClass.COMPUTE)
    VCONV_F322BF16Z = ("VCONV_F322BF16Z", VInstClass.COMPUTE)
    VCONV_F322F16 = ("VCONV_F322F16", VInstClass.COMPUTE)
    VCONV_F322F16A = ("VCONV_F322F16A", VInstClass.COMPUTE)
    VCONV_F322F16C = ("VCONV_F322F16C", VInstClass.COMPUTE)
    VCONV_F322F16F = ("VCONV_F322F16F", VInstClass.COMPUTE)
    VCONV_F322F16O = ("VCONV_F322F16O", VInstClass.COMPUTE)
    VCONV_F322F16R = ("VCONV_F322F16R", VInstClass.COMPUTE)
    VCONV_F322F16Z = ("VCONV_F322F16Z", VInstClass.COMPUTE)
    VCONV_F322F32A = ("VCONV_F322F32A", VInstClass.COMPUTE)
    VCONV_F322F32C = ("VCONV_F322F32C", VInstClass.COMPUTE)
    VCONV_F322F32F = ("VCONV_F322F32F", VInstClass.COMPUTE)
    VCONV_F322F32R = ("VCONV_F322F32R", VInstClass.COMPUTE)
    VCONV_F322F32Z = ("VCONV_F322F32Z", VInstClass.COMPUTE)
    VCONV_F322S16A = ("VCONV_F322S16A", VInstClass.COMPUTE)
    VCONV_F322S16C = ("VCONV_F322S16C", VInstClass.COMPUTE)
    VCONV_F322S16F = ("VCONV_F322S16F", VInstClass.COMPUTE)
    VCONV_F322S16R = ("VCONV_F322S16R", VInstClass.COMPUTE)
    VCONV_F322S16Z = ("VCONV_F322S16Z", VInstClass.COMPUTE)
    VCONV_F322S32A = ("VCONV_F322S32A", VInstClass.COMPUTE)
    VCONV_F322S32C = ("VCONV_F322S32C", VInstClass.COMPUTE)
    VCONV_F322S32F = ("VCONV_F322S32F", VInstClass.COMPUTE)
    VCONV_F322S32R = ("VCONV_F322S32R", VInstClass.COMPUTE)
    VCONV_F322S32Z = ("VCONV_F322S32Z", VInstClass.COMPUTE)
    VCONV_F322S64A = ("VCONV_F322S64A", VInstClass.COMPUTE)
    VCONV_F322S64C = ("VCONV_F322S64C", VInstClass.COMPUTE)
    VCONV_F322S64F = ("VCONV_F322S64F", VInstClass.COMPUTE)
    VCONV_F322S64R = ("VCONV_F322S64R", VInstClass.COMPUTE)
    VCONV_F322S64Z = ("VCONV_F322S64Z", VInstClass.COMPUTE)
    VCONV_S162F16 = ("VCONV_S162F16", VInstClass.COMPUTE)
    VCONV_S162F16A = ("VCONV_S162F16A", VInstClass.COMPUTE)
    VCONV_S162F16C = ("VCONV_S162F16C", VInstClass.COMPUTE)
    VCONV_S162F16F = ("VCONV_S162F16F", VInstClass.COMPUTE)
    VCONV_S162F16R = ("VCONV_S162F16R", VInstClass.COMPUTE)
    VCONV_S162F16Z = ("VCONV_S162F16Z", VInstClass.COMPUTE)
    VCONV_S162F32 = ("VCONV_S162F32", VInstClass.COMPUTE)
    VCONV_S322F32 = ("VCONV_S322F32", VInstClass.COMPUTE)
    VCONV_S322F32A = ("VCONV_S322F32A", VInstClass.COMPUTE)
    VCONV_S322F32C = ("VCONV_S322F32C", VInstClass.COMPUTE)
    VCONV_S322F32F = ("VCONV_S322F32F", VInstClass.COMPUTE)
    VCONV_S322F32R = ("VCONV_S322F32R", VInstClass.COMPUTE)
    VCONV_S322F32Z = ("VCONV_S322F32Z", VInstClass.COMPUTE)
    VCONV_S322S16 = ("VCONV_S322S16", VInstClass.COMPUTE)
    VCONV_S322S64 = ("VCONV_S322S64", VInstClass.COMPUTE)
    VCONV_S642F32A = ("VCONV_S642F32A", VInstClass.COMPUTE)
    VCONV_S642F32C = ("VCONV_S642F32C", VInstClass.COMPUTE)
    VCONV_S642F32F = ("VCONV_S642F32F", VInstClass.COMPUTE)
    VCONV_S642F32R = ("VCONV_S642F32R", VInstClass.COMPUTE)
    VCONV_S642F32Z = ("VCONV_S642F32Z", VInstClass.COMPUTE)
    VCONV_S642S32 = ("VCONV_S642S32", VInstClass.COMPUTE)
    VCONV_S82F16 = ("VCONV_S82F16", VInstClass.COMPUTE)
    VCONV_U82F16 = ("VCONV_U82F16", VInstClass.COMPUTE)

    # VFSim canonical instruction coverage (structured VF input signatures).
    PLT = ("PLT", VInstClass.COMPUTE)
    PSET_B8 = ("PSET_B8", VInstClass.COMPUTE)
    PSET_B16 = ("PSET_B16", VInstClass.COMPUTE)
    PSET_B32 = ("PSET_B32", VInstClass.COMPUTE)
    VCMPS_GT = ("VCMPS_GT", VInstClass.COMPUTE)
    VCMPS_LT = ("VCMPS_LT", VInstClass.COMPUTE)
    VCMPS_LE = ("VCMPS_LE", VInstClass.COMPUTE)
    VCMPS_GE = ("VCMPS_GE", VInstClass.COMPUTE)
    VCMPS_NE = ("VCMPS_NE", VInstClass.COMPUTE)
    VCMPS_EQ = ("VCMPS_EQ", VInstClass.COMPUTE)
    VCVT = ("VCVT", VInstClass.COMPUTE)
    VPACK = ("VPACK", VInstClass.COMPUTE)
    VMULSCVT = ("VMULSCVT", VInstClass.COMPUTE)

    # A5 VF instructions described by the vfsimulator Catalog.
    VXOR = ("VXOR", VInstClass.COMPUTE)
    VSUBCS = ("VSUBCS", VInstClass.COMPUTE)
    VSUBC = ("VSUBC", VInstClass.COMPUTE)
    VSHR = ("VSHR", VInstClass.COMPUTE)
    VSHL = ("VSHL", VInstClass.COMPUTE)
    VRELU = ("VRELU", VInstClass.COMPUTE)
    VPRELU = ("VPRELU", VInstClass.COMPUTE)
    VNOT = ("VNOT", VInstClass.COMPUTE)
    VNEG = ("VNEG", VInstClass.COMPUTE)
    VMULL = ("VMULL", VInstClass.COMPUTE)
    VMULA = ("VMULA", VInstClass.COMPUTE)
    VMADD = ("VMADD", VInstClass.COMPUTE)
    VADDCS = ("VADDCS", VInstClass.COMPUTE)
    VADDC = ("VADDC", VInstClass.COMPUTE)
    VABSDIF = ("VABSDIF", VInstClass.COMPUTE)
    PNOT = ("PNOT", VInstClass.COMPUTE)
    PXOR = ("PXOR", VInstClass.COMPUTE)
    PMOV = ("PMOV", VInstClass.COMPUTE)
    PSEL = ("PSEL", VInstClass.COMPUTE)
    MOVP_B16 = ("MOVP_B16", VInstClass.COMPUTE)
    MOVP_B32 = ("MOVP_B32", VInstClass.COMPUTE)
    PLDS = ("PLDS", VInstClass.LOAD)
    PSTS = ("PSTS", VInstClass.STORE)
    VMOV = ("VMOV", VInstClass.COMPUTE)
    VAXPY = ("VAXPY", VInstClass.COMPUTE)
    VCPADD = ("VCPADD", VInstClass.COMPUTE)
    VCVT_BF16_TO_F16 = ("VCVT_BF16_TO_F16", VInstClass.COMPUTE)
    VCVT_BF16_TO_S32 = ("VCVT_BF16_TO_S32", VInstClass.COMPUTE)
    VCVT_F16_TO_BF16 = ("VCVT_F16_TO_BF16", VInstClass.COMPUTE)
    VCVT_F16_TO_S16 = ("VCVT_F16_TO_S16", VInstClass.COMPUTE)
    VCVT_F16_TO_S32 = ("VCVT_F16_TO_S32", VInstClass.COMPUTE)
    VCVT_F16_TO_S8 = ("VCVT_F16_TO_S8", VInstClass.COMPUTE)
    VCVT_F16_TO_U8 = ("VCVT_F16_TO_U8", VInstClass.COMPUTE)
    VCVT_F32_TO_S16 = ("VCVT_F32_TO_S16", VInstClass.COMPUTE)
    VCVT_S16_TO_F16 = ("VCVT_S16_TO_F16", VInstClass.COMPUTE)
    VCVT_S16_TO_F32 = ("VCVT_S16_TO_F32", VInstClass.COMPUTE)
    VCVT_S16_TO_S32 = ("VCVT_S16_TO_S32", VInstClass.COMPUTE)
    VCVT_S16_TO_U32 = ("VCVT_S16_TO_U32", VInstClass.COMPUTE)
    VCVT_S16_TO_U8 = ("VCVT_S16_TO_U8", VInstClass.COMPUTE)
    VCVT_S32_TO_S16 = ("VCVT_S32_TO_S16", VInstClass.COMPUTE)
    VCVT_S32_TO_U16 = ("VCVT_S32_TO_U16", VInstClass.COMPUTE)
    VCVT_S8_TO_F16 = ("VCVT_S8_TO_F16", VInstClass.COMPUTE)
    VCVT_S8_TO_S16 = ("VCVT_S8_TO_S16", VInstClass.COMPUTE)
    VCVT_S8_TO_S32 = ("VCVT_S8_TO_S32", VInstClass.COMPUTE)
    VCVT_U16_TO_U32 = ("VCVT_U16_TO_U32", VInstClass.COMPUTE)
    VCVT_U16_TO_U8 = ("VCVT_U16_TO_U8", VInstClass.COMPUTE)
    VCVT_U32_TO_S16 = ("VCVT_U32_TO_S16", VInstClass.COMPUTE)
    VCVT_U32_TO_U16 = ("VCVT_U32_TO_U16", VInstClass.COMPUTE)
    VCVT_U32_TO_U8 = ("VCVT_U32_TO_U8", VInstClass.COMPUTE)
    VCVT_U8_TO_F16 = ("VCVT_U8_TO_F16", VInstClass.COMPUTE)
    VCVT_U8_TO_U16 = ("VCVT_U8_TO_U16", VInstClass.COMPUTE)
    VCVT_U8_TO_U32 = ("VCVT_U8_TO_U32", VInstClass.COMPUTE)
    VUNPACK = ("VUNPACK", VInstClass.COMPUTE)
    VCVT_F32_TO_S64 = ("VCVT_F32_TO_S64", VInstClass.COMPUTE)
    VCVT_S32_TO_S64 = ("VCVT_S32_TO_S64", VInstClass.COMPUTE)
    VCVT_S64_TO_F32 = ("VCVT_S64_TO_F32", VInstClass.COMPUTE)
    VCVT_S64_TO_S32 = ("VCVT_S64_TO_S32", VInstClass.COMPUTE)
    VCVT_BF16_TO_F4E1M2X2 = ("VCVT_BF16_TO_F4E1M2X2", VInstClass.COMPUTE)
    VCVT_BF16_TO_F4E2M1X2 = ("VCVT_BF16_TO_F4E2M1X2", VInstClass.COMPUTE)
    VCVT_BF16_TO_F8E4M3 = ("VCVT_BF16_TO_F8E4M3", VInstClass.COMPUTE)
    VCVT_BF16_TO_F8E5M2 = ("VCVT_BF16_TO_F8E5M2", VInstClass.COMPUTE)
    VCVT_F16_TO_F8E4M3 = ("VCVT_F16_TO_F8E4M3", VInstClass.COMPUTE)
    VCVT_F16_TO_F8E5M2 = ("VCVT_F16_TO_F8E5M2", VInstClass.COMPUTE)
    VCVT_F16_TO_HIF8 = ("VCVT_F16_TO_HIF8", VInstClass.COMPUTE)
    VCVT_F16_TO_S4X2 = ("VCVT_F16_TO_S4X2", VInstClass.COMPUTE)
    VCVT_F32_TO_F8E4M3 = ("VCVT_F32_TO_F8E4M3", VInstClass.COMPUTE)
    VCVT_F32_TO_F8E5M2 = ("VCVT_F32_TO_F8E5M2", VInstClass.COMPUTE)
    VCVT_F32_TO_HIF8 = ("VCVT_F32_TO_HIF8", VInstClass.COMPUTE)
    VCVT_F4E1M2X2_TO_BF16 = ("VCVT_F4E1M2X2_TO_BF16", VInstClass.COMPUTE)
    VCVT_F4E2M1X2_TO_BF16 = ("VCVT_F4E2M1X2_TO_BF16", VInstClass.COMPUTE)
    VCVT_F8E4M3_TO_F32 = ("VCVT_F8E4M3_TO_F32", VInstClass.COMPUTE)
    VCVT_F8E5M2_TO_F32 = ("VCVT_F8E5M2_TO_F32", VInstClass.COMPUTE)
    VCVT_HIF8_TO_F16 = ("VCVT_HIF8_TO_F16", VInstClass.COMPUTE)
    VCVT_HIF8_TO_F32 = ("VCVT_HIF8_TO_F32", VInstClass.COMPUTE)
    VCVT_S16_TO_S4X2 = ("VCVT_S16_TO_S4X2", VInstClass.COMPUTE)
    VCVT_S4X2_TO_BF16 = ("VCVT_S4X2_TO_BF16", VInstClass.COMPUTE)
    VCVT_S4X2_TO_F16 = ("VCVT_S4X2_TO_F16", VInstClass.COMPUTE)
    VCVT_S4X2_TO_S16 = ("VCVT_S4X2_TO_S16", VInstClass.COMPUTE)
    VFCVT = ("VFCVT", VInstClass.COMPUTE)
    VFCVT_F32_TO_F16 = ("VFCVT_F32_TO_F16", VInstClass.COMPUTE)
    VFCVT_F32_TO_S16 = ("VFCVT_F32_TO_S16", VInstClass.COMPUTE)
    VFCVT_F16_TO_S8 = ("VFCVT_F16_TO_S8", VInstClass.COMPUTE)
    VFCVT_F16_TO_U8 = ("VFCVT_F16_TO_U8", VInstClass.COMPUTE)
    VFCVT_F16_TO_S32 = ("VFCVT_F16_TO_S32", VInstClass.COMPUTE)
    VFCVT_F16_TO_S16 = ("VFCVT_F16_TO_S16", VInstClass.COMPUTE)
    VFCVT_S16_TO_F16 = ("VFCVT_S16_TO_F16", VInstClass.COMPUTE)
    VFCVT_S32_TO_F32 = ("VFCVT_S32_TO_F32", VInstClass.COMPUTE)
    VFCVT_F32_TO_S32 = ("VFCVT_F32_TO_S32", VInstClass.COMPUTE)
    VFCVT_F16_TO_F32 = ("VFCVT_F16_TO_F32", VInstClass.COMPUTE)
    VFCVT_S16_TO_F32 = ("VFCVT_S16_TO_F32", VInstClass.COMPUTE)
    VFCVT_U8_TO_F16 = ("VFCVT_U8_TO_F16", VInstClass.COMPUTE)
    VFCVT_S8_TO_F16 = ("VFCVT_S8_TO_F16", VInstClass.COMPUTE)
    VSFCVT = ("VSFCVT", VInstClass.COMPUTE)
    VSFCVT_F32_TO_S16 = ("VSFCVT_F32_TO_S16", VInstClass.COMPUTE)
    VSFCVT_F16_TO_S8 = ("VSFCVT_F16_TO_S8", VInstClass.COMPUTE)
    VSFCVT_F16_TO_U8 = ("VSFCVT_F16_TO_U8", VInstClass.COMPUTE)
    VSFCVT_F16_TO_S16 = ("VSFCVT_F16_TO_S16", VInstClass.COMPUTE)
    VSFCVT_F32_TO_S32 = ("VSFCVT_F32_TO_S32", VInstClass.COMPUTE)
    VSCVT = ("VSCVT", VInstClass.COMPUTE)
    VSCVT_S16_TO_U8 = ("VSCVT_S16_TO_U8", VInstClass.COMPUTE)
    VSCVT_U16_TO_U8 = ("VSCVT_U16_TO_U8", VInstClass.COMPUTE)
    VSCVT_S32_TO_S16 = ("VSCVT_S32_TO_S16", VInstClass.COMPUTE)
    VSCVT_U32_TO_S16 = ("VSCVT_U32_TO_S16", VInstClass.COMPUTE)
    VSCVT_S32_TO_U16 = ("VSCVT_S32_TO_U16", VInstClass.COMPUTE)
    VSCVT_U32_TO_U16 = ("VSCVT_U32_TO_U16", VInstClass.COMPUTE)
    VSCVT_S32_TO_U8 = ("VSCVT_S32_TO_U8", VInstClass.COMPUTE)
    VSCVT_U32_TO_U8 = ("VSCVT_U32_TO_U8", VInstClass.COMPUTE)
    VMOV_MERGE = ("VMOV_MERGE", VInstClass.COMPUTE)
    PINTLV = ("PINTLV", VInstClass.COMPUTE)
    PDINTLV = ("PDINTLV", VInstClass.COMPUTE)
    PSLIDE = ("PSLIDE", VInstClass.COMPUTE)
    PLTM = ("PLTM", VInstClass.COMPUTE)
    PPACK = ("PPACK", VInstClass.COMPUTE)
    PUNPACK = ("PUNPACK", VInstClass.COMPUTE)
    VSELR = ("VSELR", VInstClass.COMPUTE)
    VSELRV2 = ("VSELRV2", VInstClass.COMPUTE)
    VSQZ = ("VSQZ", VInstClass.COMPUTE)
    VUSQZ = ("VUSQZ", VInstClass.COMPUTE)
    VTRC = ("VTRC", VInstClass.COMPUTE)
    DHISTV2 = ("DHISTV2", VInstClass.COMPUTE)
    CHISTV2 = ("CHISTV2", VInstClass.COMPUTE)
    VLDUI = ("VLDUI", VInstClass.LOAD)
    VSTUI = ("VSTUI", VInstClass.STORE)
    VSTAI = ("VSTAI", VInstClass.STORE)
    PLD = ("PLD", VInstClass.LOAD)
    PLDI = ("PLDI", VInstClass.LOAD)
    PST = ("PST", VInstClass.STORE)
    PSTI = ("PSTI", VInstClass.STORE)
    VGATHER2 = ("VGATHER2", VInstClass.LOAD)
    VGATHER2_BC = ("VGATHER2_BC", VInstClass.LOAD)
    VGATHERB = ("VGATHERB", VInstClass.LOAD)
    VSCATTER = ("VSCATTER", VInstClass.STORE)
    VDUP_MERGE = ("VDUP_MERGE", VInstClass.COMPUTE)
    VDUP_HIGHEST = ("VDUP_HIGHEST", VInstClass.COMPUTE)
    VDUP_HIGHEST_MERGE = ("VDUP_HIGHEST_MERGE", VInstClass.COMPUTE)
    VLDS_PAIR = ("VLDS_PAIR", VInstClass.LOAD)
    VSTS_BYTES = ("VSTS_BYTES", VInstClass.STORE)
    VDUPS = ("VDUPS", VInstClass.COMPUTE)
    VDUPS_MERGE = ("VDUPS_MERGE", VInstClass.COMPUTE)
    VLD = ("VLD", VInstClass.LOAD)
    VST = ("VST", VInstClass.STORE)
    VLDA = ("VLDA", VInstClass.LOAD)
    VSLDB = ("VSLDB", VInstClass.LOAD)
    VSST = ("VSST", VInstClass.STORE)
    VSTUR = ("VSTUR", VInstClass.STORE)
    VSTAR = ("VSTAR", VInstClass.STORE)
    VLDU = ("VLDU", VInstClass.LOAD)
    VSTU = ("VSTU", VInstClass.STORE)
    VSTA = ("VSTA", VInstClass.STORE)
    VDUPI = ("VDUPI", VInstClass.COMPUTE)
    VDUPI_HI = ("VDUPI_HI", VInstClass.COMPUTE)
    VLDAS_BYTES = ("VLDAS_BYTES", VInstClass.LOAD)
    VLDUS_BYTES = ("VLDUS_BYTES", VInstClass.LOAD)
    VSTUS_BYTES = ("VSTUS_BYTES", VInstClass.STORE)
    VSTAS_BYTES = ("VSTAS_BYTES", VInstClass.STORE)
    VGATHER2_BYTES = ("VGATHER2_BYTES", VInstClass.LOAD)
    VSCATTER_BYTES = ("VSCATTER_BYTES", VInstClass.STORE)
    VGATHERB_UNMASKED = ("VGATHERB_UNMASKED", VInstClass.LOAD)

    # Records a source VF instruction that TileSim can preserve in MIR/trace
    # but the current vfsimulator ISA cannot execute yet.
    VPLACEHOLDER = ("VPLACEHOLDER", VInstClass.PLACEHOLDER)

    def __init__(self, mnemonic: str, inst_class: VInstClass) -> None:
        """初始化实例。"""
        self._value_ = mnemonic
        self.inst_class = inst_class

    @property
    def component(self) -> CoreUnit | None:
        """处理 `component` 的职责。"""
        if self.inst_class == VInstClass.CUBE:
            return CoreUnit.CUBE
        if self.inst_class == VInstClass.COMPUTE:
            return CoreUnit.VEC
        if self.inst_class == VInstClass.SCALAR:
            return CoreUnit.AIV_SCALAR
        if self.inst_class == VInstClass.LOAD:
            return CoreUnit.AIV_MTE2
        if self.inst_class == VInstClass.STORE:
            return CoreUnit.AIV_MTE3
        if self.inst_class == VInstClass.MEMORY:
            return CoreUnit.VEC
        return None

    @property
    def mnemonic(self) -> str:
        """处理 `mnemonic` 的职责。"""
        return self.value

    @property
    def is_load(self) -> bool:
        """判断load相关内容。"""
        return self.inst_class == VInstClass.LOAD

    @property
    def is_store(self) -> bool:
        """判断store相关内容。"""
        return self.inst_class == VInstClass.STORE

    @property
    def is_compute(self) -> bool:
        """判断compute相关内容。"""
        return self.inst_class == VInstClass.COMPUTE

    @property
    def is_control(self) -> bool:
        """判断control相关内容。"""
        return self.inst_class == VInstClass.CONTROL

    @property
    def is_placeholder(self) -> bool:
        """判断placeholder相关内容。"""
        return self.inst_class == VInstClass.PLACEHOLDER

    @staticmethod
    def from_str(name: str) -> "VInst":
        """处理 `from_str` 的职责。"""
        key = str(name).upper()
        for inst in VInst:
            if inst.value == key:
                return inst
        raise ValueError(f"Unknown CCE/VF instruction: {name!r}")


__all__ = ["VInst", "VInstClass"]
