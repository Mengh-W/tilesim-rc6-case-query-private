# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""CANN TopKRaidxSelect scalar search, between histogram and gather VFs.

LABEL/BRANCH/JUMP are control edges, not extra vector work. The existing
TopK timing limitation remains: a backend must execute these edges and bind
scalar inputs before it can select a dynamic VF trace.
"""

from ._scalar import scalar as _scalar, event_allocate, event_sync
from core.common.entity import DType
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def scalar(op, dst=None, *src, **attrs):
    node = _scalar(op, dst, *src, **attrs)
    node.dtype = DType.INT32
    node.args.update(bits=32, signed=dst not in {"kthValue", "bucket"})
    return node


def search_byte(histogram, byte_index, done_label):
    tag = f"topk_byte_{byte_index}"
    loop, less, greater, found, miss, under, end = [
        f"{tag}:{n}" for n in ("search", "less", "greater", "found", "miss", "under", "end")
    ]

    def branch(predicate, yes, no):
        return scalar("BRANCH", None, predicate, true=yes, false=no)

    def label(name):
        return scalar("LABEL", label=name)

    def jump(name):
        return scalar("JUMP", target=name)

    def load(dst, index):
        return scalar("LOAD_UB", dst, histogram, index, element_bytes=2, unsigned=True)

    def threshold(index):
        return [
            scalar("ADD", "bucket", index, 1),
            scalar("SHL", "bucket", "bucket", (byte_index - 1) * 8),
            scalar("OR", "kthValue", "kthValue", "bucket", bits=32),
        ]

    return [
        load("total", 255),
        scalar("SUB", "expValue", "total", "remainK"),
        scalar("MOV", "left", 0),
        scalar("MOV", "right", 255),
        label(loop),
        scalar("CMP_LE", "predicate", "left", "right"),
        branch("predicate", f"{tag}:probe", miss),
        label(f"{tag}:probe"),
        scalar("SUB", "mid", "right", "left"),
        scalar("ASHR", "mid", "mid", 1),
        scalar("ADD", "mid", "left", "mid"),
        load("histValue", "mid"),
        scalar("CMP_EQ", "predicate", "histValue", "expValue"),
        branch("predicate", found, f"{tag}:compare"),
        label(f"{tag}:compare"),
        scalar("CMP_GT", "predicate", "histValue", "expValue"),
        branch("predicate", greater, less),
        label(greater),
        scalar("SUB", "right", "mid", 1),
        jump(loop),
        label(less),
        scalar("ADD", "left", "mid", 1),
        jump(loop),
        label(found),
        *threshold("mid"),
        scalar("MOV", "remainK", 0),
        jump(done_label),
        label(miss),
        scalar("CMP_GE", "predicate", "right", 0),
        branch("predicate", f"{tag}:adjust", under),
        label(f"{tag}:adjust"),
        *threshold("right"),
        scalar("ADD", "index", "right", 1),
        load("histValue", "index"),
        scalar("SUB", "selected", "total", "histValue"),
        scalar("SUB", "remainK", "remainK", "selected"),
        jump(end),
        label(under),
        load("histValue", 0),
        scalar("SUB", "remainK", "histValue", "expValue"),
        label(end),
    ]


def attach_search(candidates, k, histogram, prefix, *, builder=None):
    """Turn the four candidate VF bodies into conditional byte passes."""
    if builder is None:
        builder = VfSegmentBuilder()
    output = []
    allocated = False
    done = f"{prefix}:gather"
    hist_mem = {
        "storage_object_id": histogram.storage_object_id,
        "byte_base": builder.byte_base(histogram),
        "offset_elements": histogram.offsets[0],
    }
    skip = 0
    for item in candidates:
        if skip:
            skip -= 1
            continue
        segment = item.vf_entity
        name = segment.attrs.get("source_impl") if segment is not None else None
        if name == "GenerateAccumulateData":
            if not allocated:
                output += [scalar("MOV", "remainK", k), scalar("MOV", "kthValue", 0), *event_allocate(prefix)]
                allocated = True
            byte_index = segment.attrs["byte_index"]
            label = f"{prefix}:byte{byte_index}"
            output += [
                scalar("CMP_GT", "predicate", "remainK", 0),
                scalar("BRANCH", None, "predicate", true=label, false=done),
                scalar("LABEL", label=label),
            ]
            item.args["scalar_bindings"] = {
                "working_threshold": 0
                if byte_index == 4
                else {"op": "SHR", "src": ["kthValue", byte_index * 8]}
            }
            output += [item, *event_sync(prefix), *search_byte(hist_mem, byte_index, done)]
            skip = 2  # replace the old immediate SET/WAIT pair
        else:
            if name == "GatherGreaterAndEqualKData":
                output.append(scalar("LABEL", label=done))
            if name in {"GatherGreaterAndEqualKData", "GatherGreaterAndEqualKIndex"}:
                item.args["scalar_bindings"] = {"threshold": "kthValue"}
            output.append(item)
    return output
