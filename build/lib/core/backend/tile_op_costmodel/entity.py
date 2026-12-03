# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from core.arch import ArchName
from core.common.entity import DType, MemLoc, CoreUnit, TileFormat
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.arch.config import ArcConfig

if TYPE_CHECKING:
    from core.backend.vf_costmodel.entity import VfSegmentEntity


@dataclass
class CceInst:
    inst: VInst
    dtype: DType | None = None
    repeat: int = 0
    args: dict = field(default_factory=dict)
    # A complete A5 API vector function, expressed in backend-owned entities.
    vf_entity: "VfSegmentEntity | None" = field(default=None, kw_only=True)
    # Preserve the out-of-line child API scheduling boundary.
    source_api_call_start: bool = False


@dataclass
class TileEntity:
    # tile唯一标识
    magic: int | str
    # tile的数据精度格式
    data_type_str: DType
    # tile所处位置
    buffer_type: MemLoc
    # tile的形状（仅允许二维）
    shape: list[int]
    # tile相较于原始Tensor的位置
    offset: list[int] = None
    # 原始global tensor的唯一标识
    raw_magic: int | str = None
    # 原始global tensor的shape
    raw_shape: list[int] = None
    # 地址信息：十进制地址，默认0x0
    start_addr: int = 0
    # 布局格式
    tile_format: TileFormat = TileFormat.ND

    def __eq__(self, other):
        if not isinstance(other, TileEntity):
            return False
        return (self.data_type_str == other.data_type_str and
                self.buffer_type == other.buffer_type and
                tuple(self.shape) == tuple(other.shape) and
                (tuple(self.offset) if self.offset else None) == (tuple(other.offset) if other.offset else None) and
                (tuple(self.raw_shape) if self.raw_shape else None) == (tuple(other.raw_shape) if other.raw_shape else None) and
                self.start_addr == other.start_addr and
                self.tile_format == other.tile_format)

    def __hash__(self):
        return hash((self.data_type_str, self.buffer_type, tuple(self.shape),
                      tuple(self.offset) if self.offset else None,
                      tuple(self.raw_shape) if self.raw_shape else None,
                      self.start_addr, self.tile_format))


@dataclass
class TileOpContext:
    # 微架构平台
    arc_config: ArcConfig
    # 实际用到的核数
    core_num: int
    # 是否需要barrier
    barrier: bool
    # 是否开启小包搬运的带宽系数拟合
    enable_small_pkt_bw: bool
    # 是否计入一次指令 head 开销（移植自 master：per-core HEAD_CYCLES）
    include_head: bool = False
    # 是否在当前 TileOp 层求值。False 时只返回已下探的 CCE 指令列表。
    evaluate_cce: bool = True
    # One entry per physical GM transfer, including None for writes.
    l2_probabilities: tuple[float | None, ...] = ()
    collect_l2_transfers: bool = False
    data_dir: str | Path | None = None

    def __eq__(self, other):
        if not isinstance(other, TileOpContext):
            return False
        return (self.arc_config is other.arc_config and
                self.arc_config.bw_coeff == other.arc_config.bw_coeff and
                self.arc_config.clock_freq == other.arc_config.clock_freq and
                self.arc_config.aiv_clock_freq == other.arc_config.aiv_clock_freq and
                self.core_num == other.core_num and
                self.barrier == other.barrier and
                self.enable_small_pkt_bw == other.enable_small_pkt_bw and
                self.include_head == other.include_head and
                self.evaluate_cce == other.evaluate_cce and
                self.l2_probabilities == other.l2_probabilities and
                self.collect_l2_transfers == other.collect_l2_transfers and
                self.data_dir == other.data_dir)

    def __hash__(self):
        return hash((id(self.arc_config), self.arc_config.bw_coeff,
                     self.arc_config.clock_freq, self.arc_config.aiv_clock_freq, self.core_num,
                     self.barrier, self.enable_small_pkt_bw, self.include_head, self.evaluate_cce,
                     self.l2_probabilities, self.collect_l2_transfers, self.data_dir))


@dataclass
class TileOpEntity:
    # tileOp的唯一标识
    magic: int | str
    # tileOp的类型
    opcode: TileOpCode
    # tileOp的输入operand
    i_operand: list[TileEntity]
    # tileOp的输出operand
    o_operand: list[TileEntity]
    # 建模用到的额外入参
    context: TileOpContext = None
    # 前端显式携带的算子参数（如 topk 的 k/dim/largest/sorted），handler 读取；
    # 源码 API 级性能相关扩展参数（mask/pipe/repeatParams）也走此字典。
    attrs: dict = field(default_factory=dict)

    def __hash__(self):
        return hash((self.opcode, tuple(self.i_operand), tuple(self.o_operand), self.context, repr(sorted(self.attrs.items()))))

    def __eq__(self, other):
        if not isinstance(other, TileOpEntity):
            return False
        return (self.opcode == other.opcode and
                tuple(self.i_operand) == tuple(other.i_operand) and
                tuple(self.o_operand) == tuple(other.o_operand) and
                self.context == other.context and
                self.attrs == other.attrs)


@dataclass
class TileOpLatency:
    # tileOp花费的时间，单位： us
    latency: float
    cycles: float
    # 组件时间
    unit_latency: dict[CoreUnit, float]
    # 各数据通路的搬运数据量： {(src_mem, dst_mem): data_vol}
    data_transfer: dict[tuple[MemLoc, MemLoc], float] = field(default_factory=dict)
    # 小包搬运数据量： {(src_mem, dst_mem): data_vol}
    small_pkt_transfer: dict[tuple[MemLoc, MemLoc], float] = field(default_factory=dict)
    # TileOp 下探得到的底层 CCE 指令列表。
    cce_list: list[CceInst] = field(default_factory=list)
    # Structured backend VF program, used by A5 costmodels.
    vf_entity: "VfSegmentEntity | None" = None
    # 诊断元数据。不参与调度语义。
    metadata: dict = field(default_factory=dict)


class TileOpModelType(str, Enum):
    """可选择的 TileOp costmodel 套件。"""

    PLAIN = "plain"
    ASCEND_C_API = "ascend_c_api"
    TRITON = "triton"
    DEFAULT = "default"
    ROOFLINE = "roofline"

    @classmethod
    def from_value(cls, value: "TileOpModelType | TileOpType | str") -> "TileOpModelType":
        if isinstance(value, cls):
            return value
        if isinstance(value, TileOpType):
            return cls.from_backend_type(value)
        if isinstance(value, Enum) and isinstance(value.value, str):
            return cls.from_value(value.value)
        if not isinstance(value, str):
            raise TypeError(f"model type must be TileOpModelType, TileOpType, or str, got {type(value).__name__}")

        text = value.strip()
        for item in cls:
            if text in {item.value, item.name} or text.lower() in {item.value.lower(), item.name.lower()}:
                return item
        raise ValueError(f"unknown tile op model type: {value!r}")

    @classmethod
    def from_backend_type(cls, op_type: TileOpType) -> "TileOpModelType":
        if op_type is TileOpType.PLAIN:
            return cls.PLAIN
        if op_type is TileOpType.ASCEND_C_API:
            return cls.ASCEND_C_API
        return cls(str(op_type.value).lower())

    def to_backend_type(self) -> TileOpType:
        if self in {TileOpModelType.PLAIN, TileOpModelType.DEFAULT}:
            return TileOpType.PLAIN
        if self is TileOpModelType.ASCEND_C_API:
            return TileOpType.ASCEND_C_API
        if self is TileOpModelType.TRITON:
            return TileOpType.TRITON
        raise ValueError(f"model type {self.value!r} has no backend TileOpType mapping")

    @classmethod
    def from_legacy(cls, op_type: TileOpType) -> "TileOpModelType":
        return cls.from_backend_type(op_type)

    def to_legacy(self) -> TileOpType:
        return self.to_backend_type()


class TileOpModelStatus(str, Enum):
    """TileOp costmodel 的可信度状态。"""

    REAL = "real"
    APPROXIMATION = "approximation"
    PLACEHOLDER = "placeholder"
    METADATA = "metadata"
    UNSUPPORTED = "unsupported"

    @classmethod
    def from_value(cls, value: "TileOpModelStatus | str") -> "TileOpModelStatus":
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"model status must be TileOpModelStatus or str, got {type(value).__name__}")
        text = value.strip().lower()
        for item in cls:
            if text in {item.value, item.name.lower()}:
                return item
        raise ValueError(f"unknown tile op model status: {value!r}")


@dataclass(frozen=True)
class TileOpModelKey:
    op_name: str
    arch_name: str
    model_type: TileOpModelType
    version: int


@dataclass
class TileOpRequest:
    """一次 TileOp costmodel 调用。"""

    tile_op: TileOpEntity
    arch: ArchName
    model_type: TileOpModelType | TileOpType | str = TileOpModelType.PLAIN
    version: int | None = None
    op_name: str | TileOpCode | None = None
    attrs: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.arch, ArchName):
            raise TypeError("TileOpRequest.arch must be an ArchName")

    def normalized_op_name(self) -> str:
        return normalize_op_name(self.op_name if self.op_name is not None else self.tile_op.opcode)

    def normalized_arch_name(self) -> str:
        return self.arch.value

    def normalized_model_type(self) -> TileOpModelType:
        return TileOpModelType.from_value(self.model_type)


@dataclass(frozen=True)
class TileOpModelSelection:
    """主套件、回退套件和版本选择。"""

    suite: TileOpModelType | TileOpType | str = TileOpModelType.PLAIN
    fallback_suite: TileOpModelType | TileOpType | str | None = TileOpModelType.DEFAULT
    version: int | Literal["latest"] = "latest"


@dataclass(frozen=True)
class TileOpDispatchMetadata:
    tileop: str
    requested_suite: str
    used_suite: str
    arch: str
    version: int
    status: TileOpModelStatus | str = TileOpModelStatus.REAL
    status_reason: str | None = None
    fallback: bool = False
    reason: str | None = None

    def to_dict(self) -> dict:
        status = TileOpModelStatus.from_value(self.status)
        data = {
            "tileop": self.tileop,
            "requested_suite": self.requested_suite,
            "used_suite": self.used_suite,
            "arch": self.arch,
            "version": self.version,
            "status": status.value,
            "placeholder": status is TileOpModelStatus.PLACEHOLDER,
            "fallback": self.fallback,
        }
        if self.status_reason is not None:
            data["status_reason"] = self.status_reason
        if self.reason is not None:
            data["reason"] = self.reason
        return data


@dataclass(frozen=True)
class TileOpDispatchResult:
    latency: TileOpLatency
    metadata: TileOpDispatchMetadata


def normalize_op_name(op_name: str | TileOpCode) -> str:
    if isinstance(op_name, TileOpCode):
        return op_name.name.lower()
    if not isinstance(op_name, str):
        raise TypeError(f"op_name must be str or TileOpCode, got {type(op_name).__name__}")
    text = op_name.strip()
    return text[3:].lower() if text.startswith("ts.") else text.lower()


def tile_op_code_from_name(op_name: str | TileOpCode) -> TileOpCode:
    if isinstance(op_name, TileOpCode):
        return op_name
    normalized = normalize_op_name(op_name)
    for item in TileOpCode:
        if normalized in {item.name.lower(), str(item.value).lower()}:
            return item
    return TileOpCode.from_str(normalized)
