# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Unsigned Reg leaf composition for CANN 9.1 radix sort/select.

These leaves retain exact unsigned operand widths. The current TileSim adapter
does not execute this unsigned/AR program; do not substitute signed timing.
"""
from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfStorageKind, VfValueEntity
from .continuous import reg_value, scalar_value, mask_value
from ._instruction import lower_source_instruction

APIS = {
    "VMOV": "Move", "PSET": "CreateMask", "PLT": "UpdateMask", "VDUP": "Duplicate", "VCI": "Arange",
    "VLDS": "LoadAlign", "VSTS": "StoreAlign", "VLD": "DataCopy", "VST": "DataCopy",
    "VSHRS": "ShiftRights", "VSHR": "ShiftRight", "VADD": "Add", "VADDS": "Adds",
    "VSUB": "Sub", "VAND": "And", "VXOR": "Xor", "VNOT": "Not", "VSEL": "Select",
    "VCMPS": "CompareScalar", "VDINTLV": "DeInterleave", "VINTLV": "Interleave",
    "VSELR": "Gather", "VGATHER2": "Gather", "VSCATTER": "Scatter",
    "DHISTV2": "Histograms", "CHISTV2": "Histograms", "SPRCLR": "ClearSpr",
    "VSQZ": "GatherMask", "VSTUR": "StoreUnAlign", "VSTAR": "StoreUnAlignPost",
    "PAND": "MaskAnd", "PINTLV": "MaskInterleave", "PDINTLV": "MaskDeInterleave",
}


class RadixRegisters:
    def __init__(self, *, builder):
        self.values = {}
        self.builder = builder

    def reg(self, name, bits=32):
        if name not in self.values:
            if name == "UST":
                value = reg_value(DType.UINT8, name, reg_kind="UnalignReg", builder=self.builder)
                self.values[name] = value
                return value
            value = self.builder.operand(VfValueEntity(
                name, VfStorageKind.REGISTER, f"uint{bits}", (256 // (bits // 8),),
            ))
            self.values[name] = value
        return self.values[name]

    def mask(self, name, bits=32):
        if name not in self.values:
            self.values[name] = mask_value({8: DType.UINT8, 16: DType.INT16, 32: DType.INT32}[bits], name, builder=self.builder)
        return self.values[name]

    def scalar(self, name, value=None):
        if name not in self.values:
            self.values[name] = scalar_value(name, value=value, builder=self.builder)
        return self.values[name]

    def leaf(self, op, dst=(), src=(), **attrs):
        source_api = APIS[op]
        opcode = f"PLT_B{attrs['bits']}" if op == "PLT" else op
        return lower_source_instruction(f"Reg::{source_api}", opcode,
            dst=list(dst), src=list(src), config=attrs,
            reason="tilesim_unsigned_radix_and_AR_adapter_not_implemented")

    def move_count(self, name, count):
        return lower_source_instruction("scalar assignment", "MOV",
            dst=[self.scalar(name)], src=[self.scalar("original_count", count)],
            reason="VF_scalar_count_reset_adapter_not_implemented")

    def full(self, name, bits):
        mask = self.mask(name, bits)
        return self.leaf("PSET", [mask], bits=bits, pattern="ALL")

    def update(self, name, count, bits):
        mask = self.mask(name, bits)
        return self.leaf("PLT", [mask, count], [count], bits=bits)

    def duplicate(self, dst, value, mask):
        return self.leaf("VDUP", [dst], [self.scalar(f"constant_{value}", value), mask])

    def load(self, dst, memory, offset):
        return self.leaf("VLDS", [dst], [memory], offset_elements=offset,
                         element_dtype=dst.dtype)

    def store(self, memory, src, mask, offset):
        return self.leaf("VSTS", [memory], [src, mask], offset_elements=offset,
                         element_dtype=src.dtype)

    def hist(self, dst, src, mask, bin_index, cumulative=False):
        return self.leaf("CHISTV2" if cumulative else "DHISTV2", [dst], [dst, src, mask], bin=bin_index)
