# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child
from core.backend.tile_op_costmodel.ascend_c_api._common import evaluate_transfer_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CcePipe, VInst


_BLOCK_CUBE = 16
_NO_SETUP_QUANT = {"NoQuant", "F322F16", "F322BF16"}
_SCALAR_QUANT = {"DEQF16", "QF322B8_PRE", "REQ8"}
_VECTOR_QUANT = {"VDEQF16", "VQF322B8_PRE", "VREQ8"}
_SUPPORTED_QUANT = _NO_SETUP_QUANT | _SCALAR_QUANT | _VECTOR_QUANT


@tile_op_handler(
    TileOpCode.FIXPIPE, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5]
)
def ascend_c_api_fixpipe(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_fixpipe` 的职责。"""

    arch = tile_op.context.arc_config.arch_family
    src, dst, workspace = _validate_operands(tile_op, arch)
    attrs = tile_op.attrs or {}
    if arch is ArchFamily.A2_A3 and _bool_attr(attrs, "is_to_ub", False):
        raise NotImplementedError("A2/A3 Fixpipe does not support is_to_ub")
    n_size = _required_positive_dim(attrs, "n_size", tile_op)
    m_size = _required_positive_dim(attrs, "m_size", tile_op)
    src_stride = _nonnegative_dim(attrs, "src_stride")
    dst_stride = _nonnegative_dim(attrs, "dst_stride")
    unit_flag = _optional_nonnegative_int(attrs, "unit_flag", 0)
    formats = {"ROW_MAJOR", "NZ", "COLUMN_MAJOR"} if arch is ArchFamily.A5 else {"ROW_MAJOR", "NZ"}
    fmt = _enum_attr(attrs, "format", formats, "ROW_MAJOR")
    quant_pre = _enum_attr(attrs, "quant_pre", _SUPPORTED_QUANT, "NoQuant")
    relu_en = _bool_attr(attrs, "en_relu", False)
    channel_split = _bool_attr(attrs, "is_channel_split", False)

    if fmt == "NZ" and n_size % _BLOCK_CUBE != 0:
        raise ValueError("Fixpipe NZ n_size must be a multiple of 16")
    if workspace is None and quant_pre in _VECTOR_QUANT:
        raise ValueError(f"Fixpipe {quant_pre} requires an L1 uint64 workspace")
    if workspace is not None and quant_pre not in _VECTOR_QUANT:
        raise ValueError("Fixpipe workspace overload only supports vector quant modes")

    common = {
        "m_size": m_size,
        "src_stride": src_stride,
        "dst_stride": dst_stride,
        "unit_flag": unit_flag,
        "quant_pre": quant_pre,
        "relu_en": relu_en,
        "channel_split": channel_split,
        "src_dtype": src.data_type_str,
        "dst_dtype": dst.data_type_str,
        "core_count": tile_op.context.core_num,
    }
    cce_list: list[CceInst] = []

    if arch is ArchFamily.A5 and dst.buffer_type in {MemLoc.L1, MemLoc.UB}:
        _lower_a5_local(
            tile_op,
            cce_list,
            dst_mem=dst.buffer_type,
            fmt=fmt,
            n_size=n_size,
            workspace=workspace,
            **common,
        )
        result = evaluate_transfer_latency(tile_op, cce_list)
        result.metadata.update({
            "source_impl": "FixpipeL0cToUB" if dst.buffer_type is MemLoc.UB else "FixpipeL0cToL1",
            "arch": "dav_c310",
        })
        return result

    if dst.buffer_type is MemLoc.GM:
        _lower_l0c_to_gm(
            tile_op,
            cce_list,
            attrs=attrs,
            n_size=n_size,
            nz2nd_en=fmt == "ROW_MAJOR",
            **common,
        )
    else:
        _lower_l0c_to_l1(tile_op, cce_list, n_size=n_size, **common)

    result = evaluate_transfer_latency(tile_op, cce_list)
    if arch is ArchFamily.A5 and dst.buffer_type is MemLoc.GM:
        result.metadata.update({
            "source_impl": "FixpipeL0C2GMImpl",
            "arch": "dav_c310",
            "model_status": "structural_matrix_copy",
            "remaining_gap": "independent configuration timing and L0C->GM bandwidth calibration",
        })
    return result


def _lower_a5_local(
    tile_op: TileOpEntity,
    cce_list: list[CceInst],
    *,
    dst_mem: MemLoc,
    fmt: str,
    n_size: int,
    workspace: TileEntity | None,
    quant_pre: str,
    **copy_args,
) -> None:
    """Lower the captured dav_c310 L0C->L1/UB intrinsic paths."""

    is_to_ub = _bool_attr(tile_op.attrs, "is_to_ub", dst_mem is MemLoc.UB)
    if is_to_ub != (dst_mem is MemLoc.UB):
        raise ValueError("A5 Fixpipe is_to_ub must match the destination memory")
    if copy_args["channel_split"]:
        raise ValueError("A5 local Fixpipe requires is_channel_split=False")

    dual_dst_ctl = _optional_nonnegative_int(tile_op.attrs, "dual_dst_ctl", 0)
    sub_block_id = _optional_nonnegative_int(tile_op.attrs, "sub_block_id", 0)
    if dual_dst_ctl not in {0, 1, 2}:
        raise ValueError("A5 Fixpipe dual_dst_ctl must be 0, 1, or 2")
    if dst_mem is MemLoc.L1 and dual_dst_ctl:
        raise ValueError("A5 Fixpipe dual destination mode is only available for UB output")
    if dual_dst_ctl and (fmt == "COLUMN_MAJOR" or quant_pre != "NoQuant" or copy_args["relu_en"]):
        raise ValueError("A5 Fixpipe dual destination mode requires plain DMA/NZ2ND without quant or relu")
    if dual_dst_ctl == 1 and copy_args["m_size"] % 2:
        raise ValueError("A5 Fixpipe M-split dual destination requires even m_size")
    if dual_dst_ctl == 2 and n_size % 32:
        raise ValueError("A5 Fixpipe N-split dual destination requires n_size aligned to 32")

    if quant_pre in _VECTOR_QUANT and workspace is None:
        raise ValueError(f"Fixpipe {quant_pre} requires an L1 uint64 workspace")
    if workspace is not None and quant_pre not in _VECTOR_QUANT:
        raise ValueError("Fixpipe workspace overload only supports vector quant modes")

    inst = VInst.COPY_MTX_CC_TO_UB if dst_mem is MemLoc.UB else VInst.COPY_MTX_CC_TO_CBUF
    _emit_matrix_copy(
        cce_list,
        inst,
        dst_mem,
        cal_n=n_size,
        nz2nd_en=fmt == "ROW_MAJOR",
        nz2dn_en=fmt == "COLUMN_MAJOR",
        quant_pre=quant_pre,
        dual_dst_ctl=dual_dst_ctl,
        sub_block_id=sub_block_id,
        **copy_args,
    )


def _lower_l0c_to_gm(
    tile_op: TileOpEntity,
    cce_list: list[CceInst],
    *,
    attrs: dict,
    n_size: int,
    nz2nd_en: bool,
    quant_pre: str,
    **copy_args,
) -> None:
    """下沉l0c to gm相关内容。"""
    if nz2nd_en:
        a5 = tile_op.context.arc_config.arch_family is ArchFamily.A5
        cce_list.append(CceInst(VInst.SET_LOOP3_PARA if a5 else VInst.SET_ND_PARA,
                                args={"loop3_para" if a5 else "nd_para": _build_nd_para(attrs)}))

    if quant_pre in _VECTOR_QUANT:
        for cal_n, iteration in _fixpipe_chunks(n_size):
            _emit_deq_tensor_setup(cce_list, cal_n=cal_n, iteration=iteration)
            _emit_pipe_barrier(tile_op, cce_list)
            _emit_matrix_copy(
                cce_list,
                VInst.COPY_MTX_CC_TO_GM,
                MemLoc.GM,
                cal_n=cal_n,
                nz2nd_en=nz2nd_en,
                quant_pre=quant_pre,
                **copy_args,
            )
        return

    if quant_pre in _SCALAR_QUANT:
        cce_list.append(
            CceInst(VInst.SET_QUANT_PRE, args={"scalar": _required_attr(attrs, "deq_scalar")})
        )
    _emit_pipe_barrier(tile_op, cce_list)
    _emit_matrix_copy(
        cce_list,
        VInst.COPY_MTX_CC_TO_GM,
        MemLoc.GM,
        cal_n=n_size,
        nz2nd_en=nz2nd_en,
        quant_pre=quant_pre,
        **copy_args,
    )


def _lower_l0c_to_l1(
    tile_op: TileOpEntity,
    cce_list: list[CceInst],
    *,
    n_size: int,
    quant_pre: str,
    **copy_args,
) -> None:
    """下沉l0c to l1相关内容。"""
    if quant_pre in _VECTOR_QUANT:
        for cal_n, iteration in _fixpipe_chunks(n_size):
            _emit_deq_tensor_setup(cce_list, cal_n=cal_n, iteration=iteration)
            _emit_pipe_barrier(tile_op, cce_list)
            _emit_matrix_copy(
                cce_list,
                VInst.COPY_MTX_CC_TO_CBUF,
                MemLoc.L1,
                cal_n=cal_n,
                nz2nd_en=False,
                quant_pre=quant_pre,
                **copy_args,
            )
        return

    if quant_pre in _SCALAR_QUANT:
        cce_list.append(
            CceInst(
                VInst.SET_QUANT_PRE,
                args={"scalar": _required_attr(tile_op.attrs, "deq_scalar")},
            )
        )
    _emit_matrix_copy(
        cce_list,
        VInst.COPY_MTX_CC_TO_CBUF,
        MemLoc.L1,
        cal_n=n_size,
        nz2nd_en=False,
        quant_pre=quant_pre,
        **copy_args,
    )


def _emit_deq_tensor_setup(
    cce_list: list[CceInst], *, cal_n: int, iteration: int
) -> None:
    """生成deq tensor setup相关内容。"""
    deq_data_size = _ceil_div(cal_n * DType.UINT64.size, 128) * 128
    cce_list.append(
        CceInst(
            VInst.COPY_CBUF_TO_FBUF,
            dtype=DType.UINT64,
            repeat=1,
            args={
                "bytes": deq_data_size,
                "burst_len": deq_data_size // 128,
                "deq_value_offset": iteration * 128,
            },
        )
    )
    cce_list.append(
        CceInst(VInst.SET_FPC, dtype=DType.UINT64, args={"address_unit_bytes": 128})
    )


def _emit_pipe_barrier(tile_op: TileOpEntity, cce_list: list[CceInst]) -> None:
    """生成pipe barrier相关内容。"""
    lowered = lower_child(
        tile_op,
        TileOpCode.PIPE_BARRIER,
        attrs={"pipe": CcePipe.PIPE_FIX, "core_type": CoreType.AIC},
    )
    cce_list.extend(lowered.cce_list)


def _emit_matrix_copy(
    cce_list: list[CceInst],
    inst: VInst,
    dst_mem: MemLoc,
    *,
    cal_n: int,
    m_size: int,
    src_stride: int,
    dst_stride: int,
    unit_flag: int,
    quant_pre: str,
    relu_en: bool,
    channel_split: bool,
    nz2nd_en: bool,
    src_dtype: DType,
    dst_dtype: DType,
    core_count: int,
    dual_dst_ctl: int = 0,
    sub_block_id: int = 0,
    nz2dn_en: bool = False,
) -> None:
    """生成matrix copy相关内容。"""
    cburst_num = max(1, _ceil_div(cal_n, _BLOCK_CUBE))
    bytes_per_burst = m_size * _BLOCK_CUBE * dst_dtype.size
    cce_list.append(
        CceInst(
            inst,
            dtype=dst_dtype,
            repeat=cburst_num,
            args={
                "cal_n": cal_n,
                "m_size": m_size,
                "dst_stride": dst_stride,
                "src_stride": src_stride,
                "unit_flag": unit_flag,
                "quant_pre": quant_pre,
                "relu_en": relu_en,
                "is_channel_split": channel_split,
                "nz2nd_en": nz2nd_en,
                "nz2dn_en": nz2dn_en,
                "dual_dst_ctl": dual_dst_ctl,
                "sub_block_id": sub_block_id,
                "src_dtype": src_dtype,
                "bytes": cburst_num * bytes_per_burst,
                "src_mem": MemLoc.L0C,
                "dst_mem": dst_mem,
                "core_type": CoreType.AIC,
                "core_count": core_count,
            },
        )
    )


def _fixpipe_chunks(n_size: int) -> list[tuple[int, int]]:
    """处理 `_fixpipe_chunks` 的职责。"""
    if n_size <= 256:
        return [(n_size, 0)]
    chunks = [(128, index) for index in range(n_size // 128)]
    tail = n_size % 128
    if tail:
        chunks.append((tail, len(chunks)))
    return chunks


def _build_nd_para(attrs: dict) -> int:
    """构建nd para相关内容。"""
    dst_nd_stride = _required_nonnegative_int(attrs, "dst_nd_stride")
    src_nd_stride = _required_nonnegative_int(attrs, "src_nd_stride")
    nd_num = _required_positive_int(attrs, "nd_num")
    return (dst_nd_stride << 32) | (src_nd_stride << 16) | nd_num


def _validate_operands(tile_op: TileOpEntity, arch: ArchFamily):
    if len(tile_op.i_operand) not in {1, 2} or len(tile_op.o_operand) != 1:
        raise ValueError("Fixpipe requires src, optional workspace, and one dst")
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    workspace = tile_op.i_operand[1] if len(tile_op.i_operand) == 2 else None
    if src.buffer_type is not MemLoc.L0C:
        raise ValueError("Fixpipe src must be in L0C")
    if arch is ArchFamily.A2_A3 and dst.buffer_type is MemLoc.UB:
        raise NotImplementedError("A2/A3 Fixpipe does not support an UB destination")
    supported_dst = {MemLoc.GM, MemLoc.L1, MemLoc.UB} if arch is ArchFamily.A5 else {MemLoc.GM, MemLoc.L1}
    if dst.buffer_type not in supported_dst:
        names = ", ".join(item.value for item in supported_dst)
        raise ValueError(f"Fixpipe dst must be in {names}")
    if workspace is not None and (
        workspace.buffer_type is not MemLoc.L1
        or workspace.data_type_str is not DType.UINT64
    ):
        raise ValueError("Fixpipe workspace must be an L1 uint64 tensor")
    return src, dst, workspace


def _required_attr(attrs: dict, name: str):
    """处理 `_required_attr` 的职责。"""
    value = attrs.get(name)
    if value is None:
        raise ValueError(f"Fixpipe requires {name}")
    return value


def _required_positive_int(attrs: dict, name: str) -> int:
    """处理 `_required_positive_int` 的职责。"""
    value = _required_nonnegative_int(attrs, name)
    if value == 0:
        raise ValueError(f"Fixpipe {name} must be positive")
    return value


class _DimHelpers:
    """处理 `_DimHelpers` 的职责。"""

    min = staticmethod(min)
    max = staticmethod(max)

    @staticmethod
    def ceildiv(a, b):
        """处理 `ceildiv` 的职责。"""
        return -(-a // b)


def _eval_symbolic_dim(value: str, attrs: dict, name: str):
    """处理 `_eval_symbolic_dim` 的职责。"""
    env = attrs.get("_eval_env") or {}
    scope = {
        "__builtins__": {},
        "min": min,
        "max": max,
        "ceildiv": lambda a, b: -(-a // b),
        "T": _DimHelpers(),
    }
    try:
        return eval(compile(value, "<fixpipe_dim>", "eval"), scope, dict(env))  # noqa: S307
    except Exception as error:
        raise ValueError(
            f"Fixpipe {name}={value!r} could not be evaluated; provide attrs['_eval_env'] "
            "or a concrete int for tail blocks"
        ) from error


def _nonnegative_dim(attrs: dict, name: str) -> int:
    """处理 `_nonnegative_dim` 的职责。"""

    value = attrs.get(name)
    if value is None:
        raise ValueError(f"Fixpipe requires {name}")
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ValueError(f"Fixpipe {name} must be non-negative")
        return value
    if not isinstance(value, str):
        raise TypeError(f"Fixpipe {name} must be int or a symbolic str expr")
    evaluated = _eval_symbolic_dim(value, attrs, name)
    if not isinstance(evaluated, int) or evaluated < 0:
        raise ValueError(f"Fixpipe {name}={value!r} must evaluate to a non-negative int")
    return evaluated


def _required_positive_dim(attrs: dict, name: str, tile_op: TileOpEntity) -> int:
    """处理 `_required_positive_dim` 的职责。"""

    value = _required_attr(attrs, name)
    if isinstance(value, int) and not isinstance(value, bool):
        if value <= 0:
            raise ValueError(f"Fixpipe {name} must be positive")
        return value
    if not isinstance(value, str):
        raise TypeError(f"Fixpipe {name} must be int or a symbolic str expr")
    evaluated = _eval_symbolic_dim(value, attrs, name)
    if not isinstance(evaluated, int) or evaluated <= 0:
        raise ValueError(f"Fixpipe {name}={value!r} must evaluate to a positive int, got {evaluated!r}")
    return evaluated


def _required_nonnegative_int(attrs: dict, name: str) -> int:
    """处理 `_required_nonnegative_int` 的职责。"""
    value = _required_attr(attrs, name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"Fixpipe {name} must be int")
    if value < 0:
        raise ValueError(f"Fixpipe {name} must be non-negative")
    return value


def _optional_nonnegative_int(attrs: dict, name: str, default: int) -> int:
    """处理 `_optional_nonnegative_int` 的职责。"""
    value = attrs.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"Fixpipe {name} must be int")
    if value < 0:
        raise ValueError(f"Fixpipe {name} must be non-negative")
    return value


def _bool_attr(attrs: dict, name: str, default: bool) -> bool:
    """处理 `_bool_attr` 的职责。"""
    value = attrs.get(name, default)
    if not isinstance(value, bool):
        raise TypeError(f"Fixpipe {name} must be bool")
    return value


def _enum_attr(attrs: dict, name: str, values: set[str], default: str) -> str:
    """处理 `_enum_attr` 的职责。"""
    value = attrs.get(name, default)
    if value is None:
        value = default
    if not isinstance(value, str):
        raise TypeError(f"Fixpipe {name} must be str")
    if value not in values:
        choices = ", ".join(sorted(values))
        raise ValueError(f"Fixpipe {name} must be one of: {choices}")
    return value


def _ceil_div(value: int, divisor: int) -> int:
    """处理 `_ceil_div` 的职责。"""
    return (value + divisor - 1) // divisor


__all__ = ["ascend_c_api_fixpipe"]
