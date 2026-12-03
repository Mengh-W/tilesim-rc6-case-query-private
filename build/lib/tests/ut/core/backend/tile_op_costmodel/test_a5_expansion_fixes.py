# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Regression cases for compiler-observed address, state and control defects."""

import random
from collections import Counter
import pytest
from core.backend.tile_op_costmodel.entity import TileEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.continuous import indexed_tensor_value
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpContext
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.common.tile_op_enum import TileOpType


def tensor(name, shape, dtype=DType.FP32):
    return TileEntity(name, dtype, MemLoc.UB, shape)


def lower(code, inputs, outputs, **attrs):
    op = TileOpEntity(
        code.value,
        code,
        inputs,
        outputs,
        TileOpContext(load_arc_config("950PR_9599"), 1, False, False),
        attrs=attrs,
    )
    return tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)


def leaves(body):
    for node in body:
        if hasattr(node, "body"):
            yield from leaves(node.body)
        elif hasattr(node, "name"):
            yield node


def test_reinterpreted_workspace_preserves_byte_origin_and_element_stride():
    raw = TileEntity(
        "view",
        DType.UINT8,
        MemLoc.UB,
        [1024],
        offset=[128],
        raw_magic="allocation",
        raw_shape=[8192],
        start_addr=114688,
    )
    builder = VfSegmentBuilder()
    value = indexed_tensor_value(raw, "row * 64", DType.FP32, builder=builder)
    assert value.storage_object_id == "allocation"
    assert builder.byte_base(value) == 114688
    assert value.offsets == ("(32) + row * 64",)
    assert value.storage_shape == (2048,)


@pytest.mark.parametrize("code", [TileOpCode.SIGMOID, TileOpCode.SWISH, TileOpCode.TANH])
def test_multirepeat_addresses_with_tail_are_bound_to_the_actual_loop(code):
    x, y = tensor("x", [129]), tensor("y", [129])
    x.start_addr, y.start_addr = 256, 4096
    result = lower(code, [x], [y], count=129, cal_count=129, scalar_value=0.5)
    segment = result.vf_entity
    loop = next(n for n in segment.body if hasattr(n, "body"))
    assert loop.count == 3
    memory = [v for v in segment.values.values() if v.storage.value == "UB"]
    assert {v.storage_object_id for v in memory} == {"x", "y"}
    for v in memory:
        assert [eval(v.offsets[0], {"__builtins__": {}}, {loop.name: i}) for i in range(3)] == [0, 64, 128]
    plt = next(n for n in loop.body if "PLT" in n.attrs.get("source_op", ""))
    assert plt.src[0] in plt.dst
    assert segment.attrs["scalar_value_" + plt.src[0]] == 129


def test_compare_ust_and_output_pointer_survive_repeat_and_flush():
    result = lower(
        TileOpCode.COMPARE,
        [tensor("a", [128]), tensor("b", [128])],
        [tensor("out", [32], DType.UINT8)],
        count=128,
        compare_mode="GT",
    )
    segment = result.vf_entity
    stores = [n for n in leaves(segment.body) if n.attrs.get("source_op") == "PSTU"]
    assert len(stores) == 1
    store = stores[0]
    assert store.attrs["post_update_bytes"] == 8 and store.attrs["form"] == "b32"
    access, = store.memory_accesses
    assert access.address_state_id == 'dst_address'
    assert access.post_update_delta_bytes == 8 and access.span == 2
    assert segment.values[store.src[0]].storage.value == 'PredicateRegister'
    assert not any(v.shape == (32,) and v.storage.value == 'Register' for v in segment.values.values())
    flush = next(n for n in leaves(segment.body) if n.attrs.get("source_op") == "VSTAS")
    assert store.attrs['align_state_id'] == flush.attrs['align_state_id']
    assert flush.src == [] and flush.dst == store.dst



def test_normalize_hoists_constants_but_resets_destructive_accumulators():
    rows = 8
    result = lower(
        TileOpCode.NORMALIZE,
        [
            tensor("mean", [rows]),
            tensor("var", [rows]),
            tensor("x", [rows, 64]),
            tensor("g", [64]),
            tensor("b", [64]),
            tensor("work", [49152], DType.UINT8),
        ],
        [tensor("y", [rows, 64]), tensor("rstd", [rows])],
        a_length=rows,
        r_length=64,
        r_length_with_padding=64,
    )
    seg = result.vf_entity
    loop = next(n for n in seg.body if getattr(n, "name", None) == "paired_rstd")
    assert sum(n.attrs.get("source_op", n.name) == "VDUP" for n in seg.body if hasattr(n, "attrs")) == 5
    assert sum(n.attrs.get("source_op") == "VMOV" for n in loop.body) == 4
    assert all(
        n.attrs.get("mask_merge_mode") == "MERGING" for n in loop.body if n.attrs.get("source_op") == "VMULA"
    )
    assert sum(getattr(n, "attrs", {}).get("source_op") == "MEM_BAR" for n in seg.body) == 2


def run_search(keys, k):
    n = len(keys)
    result = lower(
        TileOpCode.TOPK,
        [
            tensor("src", [n]),
            tensor("indices", [n], DType.INT32),
            tensor("finish", [1], DType.BOOL),
            tensor("work", [49152], DType.UINT8),
        ],
        [tensor("dst", [k]), tensor("index", [k], DType.INT32)],
        inner=n,
        n=n,
        k=k,
        outer=1,
        sorted=False,
        algo="RADIX_SELECT",
    )
    code = result.cce_list
    labels = {i.args["label"]: p for p, i in enumerate(code) if i.args.get("op") == "LABEL"}
    state = {}
    hist = []
    passes = []
    pc = 0
    steps = 0

    def value(x):
        return state[x] if isinstance(x, str) else x

    while pc < len(code):
        inst = code[pc]
        pc += 1
        steps += 1
        assert steps < 2000, "search control failed to terminate"
        if inst.vf_entity is not None:
            name = inst.vf_entity.attrs["source_impl"]
            if name == "GenerateAccumulateData":
                byte = inst.vf_entity.attrs["byte_index"]
                passes.append(byte)
                threshold = 0 if byte == 4 else state["kthValue"] >> (byte * 8)
                counts = Counter(
                    (x >> ((byte - 1) * 8)) & 255
                    for x in keys
                    if (0 if byte == 4 else x >> (byte * 8)) == threshold
                )
                hist = []
                total = 0
                for bucket in range(256):
                    total += counts[bucket]
                    hist.append(total)
                assert inst.args["scalar_bindings"]["working_threshold"] is not None
            elif name == "GatherGreaterAndEqualKData":
                assert inst.args["scalar_bindings"]["threshold"] == "kthValue"
                return state["kthValue"], passes, result
            continue
        a = inst.args
        op = a.get("op")
        dst = a.get("dst")
        src = a.get("src", [])
        # Event-pool accesses are independent of the search's scalar values.
        if isinstance(dst, str) and ":radix:" in dst:
            continue
        if op in (None, "LABEL"):
            continue
        if op == "BRANCH":
            pc = labels[a["true"] if value(src[0]) else a["false"]]
            continue
        if op == "JUMP":
            pc = labels[a["target"]]
            continue
        if op == "LOAD_UB":
            state[dst] = hist[value(src[1])]
            continue
        x = [value(v) for v in src]
        operations = {
            "MOV": lambda: x[0],
            "ADD": lambda: x[0] + x[1],
            "SUB": lambda: x[0] - x[1],
            "SHL": lambda: x[0] << x[1],
            "ASHR": lambda: x[0] >> x[1],
            "OR": lambda: x[0] | x[1],
            "CMP_EQ": lambda: x[0] == x[1],
            "CMP_LE": lambda: x[0] <= x[1],
            "CMP_GE": lambda: x[0] >= x[1],
            "CMP_GT": lambda: x[0] > x[1],
        }
        state[dst] = operations[op]()
        if a.get("bits") == 32:
            state[dst] &= 0xFFFFFFFF
            if a.get("signed") and state[dst] & 0x80000000:
                state[dst] -= 0x100000000
    raise AssertionError("gather is unreachable")


@pytest.mark.parametrize("kind", ["one_byte", "equal", "four_bytes", "mixed"])
def test_topk_search_matches_order_statistics_and_early_exit(kind):
    rng = random.Random(29)
    keys = (
        [x << 24 for x in range(64)]
        if kind == "one_byte"
        else [0x3F800000] * 64
        if kind == "equal"
        else [0x3F800000 + x for x in range(64)]
        if kind == "four_bytes"
        else [rng.randrange(2**32) for _ in range(64)]
    )
    threshold, passes, result = run_search(keys, 8)
    selected = [x for x in keys if x >= threshold]
    assert len(selected) >= 8
    assert sorted(selected, reverse=True)[:8] == sorted(keys, reverse=True)[:8]
    assert sum(x > threshold for x in keys) <= 8
    if kind == "one_byte":
        assert passes == [4]
    if kind in ("equal", "four_bytes"):
        assert passes == [4, 3, 2, 1]
    segments = [x.vf_entity for x in result.cce_list if x.vf_entity is not None]
    assert segments[-1].attrs["source_impl"] == "SaveData+TwiddleOutData"
    assert (
        sum(n.attrs.get("source_op", "").startswith("PLT") for n in segments[-1].body if hasattr(n, "attrs"))
        == 1
    )


def test_layernorm_workspace_view_keeps_allocation_zero_and_byte_origin():
    workspace = TileEntity(
        "view",
        DType.UINT8,
        MemLoc.UB,
        [49152],
        offset=[128],
        raw_magic=0,
        raw_shape=[65536],
        start_addr=114688,
    )
    result = lower(
        TileOpCode.LAYER_NORM,
        [tensor("x", [2, 64]), tensor("g", [64]), tensor("b", [64]), workspace],
        [tensor("y", [2, 64]), tensor("mean", [2]), tensor("rstd", [2])],
        a_length=2,
        r_length=64,
        r_length_with_padding=64,
        loop_round=1,
        output_mode="rstd",
    )
    variance = [
        v
        for c in result.cce_list
        for v in c.vf_entity.values.values()
        if v.storage.value == "UB" and v.storage_object_id == "0"
    ]
    assert variance and all(v.storage_object_id == "0" for v in variance)
    assert all("32" in str(v.offsets) for v in variance)
