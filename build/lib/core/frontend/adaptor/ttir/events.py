"""Backend-independent TTIR tensor and parsed instruction records."""
from dataclasses import dataclass, field


@dataclass
class TensorData:
    """张量数据类，用于表示提取出的算子信息"""
    # NEXT -- 与tilesim_dsl/common/tensor.py下同名类需要统一
    # 张量在ttir中的名称，一般用百分号加数字表示
    name: str
    # 张量形状
    shape: list[int]
    # 数据格式
    d_type: str
    # 所在Mem location
    mem_loc: str
    # 地址（首元素地址）
    address: str
    # 搬运size
    d_size: str = "big_pkt"


@dataclass
class InstEvent:
    # 指令的编号
    event_id: int
    # 指令的输入tensor
    input_tensors: list[TensorData]
    # 指令的输出tensor
    output_tensors: list[TensorData]
    # 指令名称
    inst_name: str = ""
    # 在原始ttir中的指令名称
    raw_inst_name: str = ""
    # 本条指令依赖的其他指令编号
    event_depend_id: list[int] = None
    # Exact source attributes are optional for instruction cost consumers.
    attrs: dict = field(default_factory=dict, kw_only=True)
