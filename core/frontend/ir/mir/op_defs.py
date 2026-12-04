# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 op_defs 相关实现。"""
from __future__ import annotations

from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.effects import EffectKind
from core.frontend.ir.mir.schema import AttrDef, EffectDef, OpDef


_MEMORY_PIPELINE_ATTRS = {
    # A source PipeBarrier<PIPE_V> immediately following this API. Keep its
    # pending vector timing in the same CCE evaluation epoch.
    "pipe_barrier_after": AttrDef("expr", default=False),
    "pipeline_stage": AttrDef("int", default=None),
    "workspace": AttrDef("str", default=None),
    "workspace_slot": AttrDef("expr", default=None),
    "pipeline_role": AttrDef("str", default=None),
    "aiv_lane": AttrDef("expr", default=None),
    # Physical element strides of the GM operand, when its logical view differs.
    "gm_strides": AttrDef("expr", default=None),
    "gm_allocation": AttrDef("str", default=None),
    "gm_slot": AttrDef("expr", default=None),
}

_PERF_ATTRS = {
    **_MEMORY_PIPELINE_ATTRS,
    # Compiler compute semantics do not belong to COPY. Even absent defaults
    # would change its conservative layout/merge contract for other frontends.
    "ttir_signature": AttrDef("expr", default=None),
    "ttir_operand_dtypes": AttrDef("list", default=None),
    "input_block_shapes": AttrDef("list", default=None),
    "output_block_shape": AttrDef("list", default=None),
    "arithmetic_flags": AttrDef("str", default=None),
    "operand_transforms": AttrDef("list", default=None),
}


def _elementwise(name: str, op_code: TileOpCode) -> OpDef:
    """处理 `_elementwise` 的职责。"""
    return OpDef(
        name=name,
        op_code=op_code,
        inputs=("lhs", "rhs"),
        outputs=("dst",),
        effects=(
            EffectDef("lhs", EffectKind.READ),
            EffectDef("rhs", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        attrs=dict(_PERF_ATTRS),
        core_units=(CoreUnit.VEC,),
        costmodel_key=op_code.name,
    )


def _unary(name: str, op_code: TileOpCode) -> OpDef:
    """处理 `_unary` 的职责。"""
    return OpDef(
        name=name,
        op_code=op_code,
        inputs=("src",),
        outputs=("dst",),
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        attrs=dict(_PERF_ATTRS),
        core_units=(CoreUnit.VEC,),
        costmodel_key=op_code.name,
    )


def _unary_api(name: str, op_code: TileOpCode, attrs: dict[str, AttrDef] | None = None) -> OpDef:
    """处理 `_unary_api` 的职责。"""
    return OpDef(
        name=name,
        op_code=op_code,
        inputs=("src",),
        outputs=("dst",),
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        attrs={**(attrs or {}), **_PERF_ATTRS},
        core_units=(CoreUnit.VEC,),
        costmodel_key=op_code.name,
    )


def _api_io(
    name: str,
    op_code: TileOpCode,
    *,
    inputs: tuple[str, ...] = ("src",),
    outputs: tuple[str, ...] = ("dst",),
    attrs: dict[str, AttrDef] | None = None,
    core_units: tuple[CoreUnit, ...] = (CoreUnit.VEC,),
    read_write_inputs: tuple[str, ...] = (),
) -> OpDef:
    """处理 `_api_io` 的职责。"""
    return OpDef(
        name=name,
        op_code=op_code,
        inputs=inputs,
        outputs=outputs,
        attrs={**(attrs or {}), **_PERF_ATTRS},
        effects=tuple(
            EffectDef(
                operand,
                EffectKind.READ_WRITE if operand in read_write_inputs else EffectKind.READ,
            )
            for operand in inputs
        ) + tuple(EffectDef(operand, EffectKind.WRITE) for operand in outputs),
        core_units=core_units,
        costmodel_key=op_code.name,
    )


def _conv(name: str, op_code: TileOpCode, core_units) -> OpDef:
    """处理 `_conv` 的职责。"""
    return OpDef(
        name=name,
        op_code=op_code,
        inputs=("a", "b"),
        outputs=("c",),
        attrs=dict(_PERF_ATTRS),
        effects=(
            EffectDef("a", EffectKind.READ),
            EffectDef("b", EffectKind.READ),
            EffectDef("c", EffectKind.WRITE),
        ),
        core_units=core_units,
        costmodel_key=op_code.name,
    )


def _fixed_reduce(name: str, op_code: TileOpCode) -> OpDef:
    """处理 `_fixed_reduce` 的职责。"""
    return _unary_api(
        name,
        op_code,
        attrs={
            "repeat_time": AttrDef("int", default=1),
            "mask": AttrDef("expr", default=None),
            "is_set_mask": AttrDef("bool", default=True),
            "dst_repeat_stride": AttrDef("int", default=1),
            "src_block_stride": AttrDef("int", default=1),
            "src_repeat_stride": AttrDef("int", default=8),
            "order": AttrDef("str", default="ORDER_VALUE_INDEX"),
        },
    )


def _ascend_reduce(
    name: str,
    op_code: TileOpCode,
    *,
    with_tmp: bool,
    extra_attr: str,
) -> OpDef:
    """处理 `_ascend_reduce` 的职责。"""
    inputs = ("src", "workspace") if with_tmp else ("src",)
    return _api_io(
        name,
        op_code,
        inputs=inputs,
        read_write_inputs=("workspace",) if with_tmp else (),
        attrs={
            "overload": AttrDef("str", default="high_level"),
            "pattern": AttrDef("str", default="DEFAULT"),
            "is_reuse_source": AttrDef("bool", default=False),
            "src_shape": AttrDef("expr", default=None),
            "src_inner_pad": AttrDef("bool", default=False),
            "mask": AttrDef("expr", default=None),
            "repeat_time": AttrDef("int", default=None),
            "src_repeat_stride": AttrDef("int", default=None),
            "count": AttrDef("expr", default=None),
            extra_attr: AttrDef("bool", default=False),
        },
    )


def _power_api(
    name: str,
    inputs: tuple[str, ...],
    *,
    with_tmp: bool,
    scalar_side: str | None = None,
) -> OpDef:
    """处理 `_power_api` 的职责。"""
    attrs = {
        "cal_count": AttrDef("int", default=None),
        "is_reuse_source": AttrDef("bool", default=False),
        "power_algo": AttrDef("str", default="DEFAULT"),
        "has_shared_tmp": AttrDef("bool", default=with_tmp),
        "shared_tmp_bytes": AttrDef("int", default=None),
    }
    if scalar_side is not None:
        attrs.update({
            "scalar": AttrDef("expr", required=True),
            "scalar_side": AttrDef("str", default=scalar_side),
        })
    return _api_io(
        name,
        TileOpCode.POWER,
        inputs=inputs,
        attrs=attrs,
        read_write_inputs=("workspace",) if with_tmp else (),
    )


def _softmax_api(name: str, *, with_stats: bool, with_tmp: bool) -> OpDef:
    """处理 `_softmax_api` 的职责。"""
    inputs = ("src", "workspace") if with_tmp else ("src",)
    outputs = ("dst", "sum", "max") if with_stats else ("dst",)
    attrs = {
        "tiling": AttrDef("expr", required=True),
        "shape_info": AttrDef("expr", required=True),
        "is_reuse_source": AttrDef("bool", default=False),
        "is_basic_block": AttrDef("bool", default=False),
        "config": AttrDef("expr", default=None),
    }
    if with_stats:
        attrs.update({
            "stats_shape": AttrDef("list", required=True),
            "stats_dtype": AttrDef("expr", required=True),
        })
    return _api_io(
        name,
        TileOpCode.SOFTMAX,
        inputs=inputs,
        outputs=outputs,
        attrs=attrs,
        read_write_inputs=("workspace",) if with_tmp else (),
    )


def _softmax_flash_api(name: str, *, update: bool, with_tmp: bool) -> OpDef:
    """处理 `_softmax_flash_api` 的职责。"""
    inputs = ("src", "in_exp_sum", "in_max") if update else ("src",)
    if with_tmp:
        inputs += ("workspace",)
    outputs = ("dst", "exp_sum", "max", "exp_max") if update else ("dst", "exp_sum", "max")
    return _api_io(
        name,
        TileOpCode.SOFTMAX_FLASH_V2,
        inputs=inputs,
        outputs=outputs,
        attrs={
            "tiling": AttrDef("expr", required=True),
            "shape_info": AttrDef("expr", required=True),
            "stats_shape": AttrDef("list", required=True),
            "stats_dtype": AttrDef("expr", required=True),
            "is_update": AttrDef("bool", default=update),
            # Tail rows select this template after task/loop indices resolve.
            "is_basic_block": AttrDef("expr", default=False),
            "is_data_format_nz": AttrDef("bool", default=False),
            "is_output_reduce_max": AttrDef("bool", default=False),
            "config": AttrDef("expr", default=None),
        },
        read_write_inputs=("workspace",) if with_tmp else (),
    )

BUILTIN_OP_DEFS: dict[str, OpDef] = {
    "ts.copy": OpDef(
        name="ts.copy",
        op_code=TileOpCode.COPY,
        inputs=("src",),
        outputs=("dst",),
        attrs={
            "async": AttrDef("bool", default=False),
            "valid_shape": AttrDef("list", default=None),
            **_MEMORY_PIPELINE_ATTRS,
        },
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        costmodel_key="COPY",
    ),
    "ts.alloc": OpDef(
        name="ts.alloc",
        op_code=TileOpCode.ALLOC,
        outputs=("dst",),
        attrs={
            "mem_loc": AttrDef("str", required=True),
            "shape": AttrDef("list", required=True),
            "dtype": AttrDef("str", required=True),
        },
        effects=(),
        costmodel_key=None,
    ),
    "ts.null_op": OpDef(
        name="ts.null_op",
        op_code=TileOpCode.NULL_OP,
        inputs=("src",),
        outputs=("dst",),
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        attrs=dict(_PERF_ATTRS),
        core_units=(),
        costmodel_key="NULL_OP",
        # Zero-cost dependency placeholder: every operand participates.
        variadic_inputs=True,
        variadic_outputs=True,
    ),
    "ts.channel_push": OpDef(
        name="ts.channel_push",
        op_code=TileOpCode.SET_FLAG,
        inputs=(),
        attrs={
            "channel": AttrDef("str", required=True),
            "token": AttrDef("expr", required=True),
            "stage": AttrDef("int", default=0),
            "workspace_slot": AttrDef("expr", default=None),
            "fanout": AttrDef("expr", default=None),
        },
        effects=(),
        costmodel_key=None,
    ),
    "ts.channel_pop": OpDef(
        name="ts.channel_pop",
        op_code=TileOpCode.WAIT_FLAG,
        attrs={
            "channel": AttrDef("str", required=True),
            "token": AttrDef("expr", required=True),
            "stage": AttrDef("int", default=0),
            "consumer": AttrDef("expr", default=None),
        },
        effects=(),
        costmodel_key=None,
    ),
    "ts.barrier_all": OpDef(
        name="ts.barrier_all",
        op_code=TileOpCode.BARRIER,
        effects=(),
        costmodel_key=None,
    ),
    "ts.barrier": OpDef(
        name="ts.barrier",
        op_code=TileOpCode.BARRIER,
        attrs={
            "sync_type": AttrDef("str", default=None),
            "pipe": AttrDef("str", default=None),
            "barrier_units": AttrDef("expr", default=None),
        },
        effects=(),
        costmodel_key=None,
    ),
    "ts.set_flag": OpDef(
        name="ts.set_flag",
        op_code=TileOpCode.SET_FLAG,
        attrs={
            "sync_type": AttrDef("str", default=None),
            "src_unit": AttrDef("expr", default=None),
            "dst_unit": AttrDef("expr", default=None),
            "flag_id": AttrDef("str", required=True),
            "event_id": AttrDef("str", default=None),
            "event_id_orig": AttrDef("str", default=None),
            "src_pipe": AttrDef("str", default=None),
            "dst_pipe": AttrDef("str", default=None),
            "core_type": AttrDef("expr", default=None),
            "flag_num": AttrDef("str", default=None),
            "pipe": AttrDef("str", default=None),
        },
        effects=(),
        costmodel_key=None,
    ),
    "ts.wait_flag": OpDef(
        name="ts.wait_flag",
        op_code=TileOpCode.WAIT_FLAG,
        attrs={
            "sync_type": AttrDef("str", default=None),
            "src_unit": AttrDef("expr", default=None),
            "dst_unit": AttrDef("expr", default=None),
            "flag_id": AttrDef("str", required=True),
            "event_id": AttrDef("str", default=None),
            "event_id_orig": AttrDef("str", default=None),
            "src_pipe": AttrDef("str", default=None),
            "dst_pipe": AttrDef("str", default=None),
            "core_type": AttrDef("expr", default=None),
            "flag_num": AttrDef("str", default=None),
        },
        effects=(),
        costmodel_key=None,
    ),
    "ts.vf": OpDef(
        # Collapsed VF segment. Its instruction-level body is carried in
        # ``attrs["_vf_root"]`` (a VfSegment), not as tile-op operands; effects are
        # attached directly to the MirOp at lowering time. Routed to the VF
        # costmodel via ``costmodel_key="VF"``.
        name="ts.vf",
        op_code=TileOpCode.VF_BEGIN,
        effects=(),
        attrs={
            "_vf_root": AttrDef("expr", default=None),
            "_vf_config": AttrDef("expr", default=None),
        },
        core_units=(CoreUnit.VEC,),
        costmodel_key="VF",
    ),
    "ts.store": OpDef(
        name="ts.store",
        op_code=TileOpCode.STORE,
        inputs=("src",),
        outputs=("dst",),
        attrs=dict(_PERF_ATTRS),
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        costmodel_key=None,
    ),
    "ts.load": OpDef(
        name="ts.load",
        op_code=TileOpCode.LOAD,
        inputs=("src",),
        outputs=("dst",),
        attrs=dict(_PERF_ATTRS),
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        costmodel_key=None,
    ),
    "ts.view": OpDef(
        name="ts.view",
        op_code=TileOpCode.VIEW,
        inputs=("src",),
        outputs=("dst",),
        attrs={
            # offsets/sizes are optional: the PyTorch theoretical path uses VIEW as a
            # zero-cost logical reshape (im2col proxy) where the shape is already
            # captured on the destination tensor; the DSL path supplies them explicitly.
            "offsets": AttrDef("list", default=None),
            "sizes": AttrDef("list", default=None),
        },
        effects=(),
        costmodel_key=None,
    ),
    "ts.add": _elementwise("ts.add", TileOpCode.ADD),
    "ts.sub": _elementwise("ts.sub", TileOpCode.SUB),
    "ts.mul": _elementwise("ts.mul", TileOpCode.MUL),
    "ts.bitwise_and": OpDef(
        name="ts.bitwise_and",
        op_code=TileOpCode.BITWISE_AND,
        inputs=("lhs", "rhs"), outputs=("dst",),
        attrs={"inplace": AttrDef("bool", default=False), **_PERF_ATTRS},
        effects=(EffectDef("lhs", EffectKind.READ), EffectDef("rhs", EffectKind.READ),
                 EffectDef("dst", EffectKind.WRITE)),
        core_units=(CoreUnit.VEC,), costmodel_key="BITWISE_AND",
    ),
    "ts.bitwise_not": _unary("ts.bitwise_not", TileOpCode.BITWISE_NOT),
    "ts.bitwise_or": _elementwise("ts.bitwise_or", TileOpCode.BITWISE_OR),
    "ts.div": _elementwise("ts.div", TileOpCode.DIV),
    "ts.max": _elementwise("ts.max", TileOpCode.MAX),
    "ts.min": _elementwise("ts.min", TileOpCode.MIN),
    "ts.equal": _elementwise("ts.equal", TileOpCode.EQUAL),
    "ts.greater_equal": _elementwise("ts.greater_equal", TileOpCode.GREATER_EQUAL),
    "ts.greater": _elementwise("ts.greater", TileOpCode.GREATER),
    "ts.less_equal": _elementwise("ts.less_equal", TileOpCode.LESS_EQUAL),
    "ts.less": _elementwise("ts.less", TileOpCode.LESS),
    "ts.not_equal": _elementwise("ts.not_equal", TileOpCode.NOT_EQUAL),
    "ts.select": OpDef(
        name="ts.select",
        op_code=TileOpCode.SELECT,
        inputs=("lhs", "rhs"),
        outputs=("dst",),
        attrs={
            "condition_explicit": AttrDef("bool", default=False),
            # Triangular masks are generated inside the CANN kernel. Keep the
            # direction/offset visible in MIR even though SELECT cost remains
            # a one-pass VSEL proxy.
            "triangle": AttrDef("str", default=None),
            "diagonal": AttrDef("int", default=None),
            "inplace": AttrDef("bool", default=False),
            "scalar": AttrDef("expr", default=None),
            **_PERF_ATTRS,
        },
        effects=(
            EffectDef("lhs", EffectKind.READ),
            EffectDef("rhs", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        # Two legacy sources, or (condition, true_value, false_value).
        input_count_options=(2, 3),
        costmodel_key="SELECT",
    ),
    "ts.muls": OpDef(
        name="ts.muls",
        op_code=TileOpCode.MULS,
        inputs=("src",),
        outputs=("dst",),
        attrs={"scalar": AttrDef("expr", default=None), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="MULS",
    ),
    "ts.adds": OpDef(
        name="ts.adds",
        op_code=TileOpCode.ADDS,
        inputs=("src",),
        outputs=("dst",),
        attrs={"scalar": AttrDef("expr", default=None), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="ADDS",
    ),
    # Count overload (tensor + broadcast scalar): AddsImpl(dst, src, scalar, count).
    "ts.adds_scalar": _api_io(
        "ts.adds_scalar",
        TileOpCode.ADDS,
        inputs=("src",),
        attrs={
            "scalar": AttrDef("expr", required=True),
            "count": AttrDef("int", default=None),
            "is_set_mask": AttrDef("bool", default=True),
        },
    ),
    "ts.subs": OpDef(
        name="ts.subs", op_code=TileOpCode.SUBS,
        inputs=("lhs", "rhs"), outputs=("dst",), input_count_options=(1, 2),
        attrs={"scalar": AttrDef("expr", default=None),
               "scalar_side": AttrDef("str", default="right"), **_PERF_ATTRS},
        effects=(EffectDef("lhs", EffectKind.READ), EffectDef("rhs", EffectKind.READ),
                 EffectDef("dst", EffectKind.WRITE)),
        core_units=(CoreUnit.VEC,), costmodel_key="SUBS",
    ),
    "ts.rsubs": _unary_api("ts.rsubs", TileOpCode.RSUBS, attrs={
        "scalar": AttrDef("expr", required=True),
        "scalar_side": AttrDef("str", default="left"),
    }),
    "ts.divs": OpDef(
        name="ts.divs",
        op_code=TileOpCode.DIVS,
        inputs=("src",),
        outputs=("dst",),
        attrs={"scalar": AttrDef("expr", default=None),
               "scalar_side": AttrDef("str", default="right"), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="DIVS",
    ),
    "ts.floor_divide": OpDef(
        name="ts.floor_divide",
        op_code=TileOpCode.FLOOR_DIVIDE,
        inputs=("src",),
        outputs=("dst",),
        attrs={"scalar": AttrDef("expr", required=True), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="FLOOR_DIVIDE",
    ),
    "ts.remainder": OpDef(
        name="ts.remainder",
        op_code=TileOpCode.REMAINDER,
        inputs=("src",),
        outputs=("dst",),
        attrs={"scalar": AttrDef("expr", default=None), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="REMAINDER",
    ),
    "ts.maxs": _elementwise("ts.maxs", TileOpCode.MAXS),
    "ts.mins": _api_io(
        "ts.mins",
        TileOpCode.MINS,
        inputs=("src", "scalar"),
        attrs={
            "overload": AttrDef("str", default="count"),
            "count": AttrDef("expr", default=None),
        },
    ),
    "ts.sum_ascend_c": _api_io(
        "ts.sum_ascend_c",
        TileOpCode.SUM,
        inputs=("src",),
        attrs={
            "overload": AttrDef("str", default="source"),
            "src_shape": AttrDef("expr", default=None),
            "sum_params": AttrDef("expr", default=None),
        },
    ),
    "ts.cumsum_ascend_c": _api_io(
        "ts.cumsum_ascend_c",
        TileOpCode.CUMSUM_ASCEND_C,
        inputs=("src", "workspace"),
        attrs={
            "overload": AttrDef("str", default="source"),
            "config": AttrDef("expr", default=None),
            "cumsum_info": AttrDef("expr", default=None),
        },
    ),
    "ts.l1_fill": OpDef(
        name="ts.l1_fill", op_code=TileOpCode.L1_FILL,
        outputs=("dst",), attrs={"scalar": AttrDef("expr", default=0), **_PERF_ATTRS},
        effects=(EffectDef("dst", EffectKind.WRITE),),
        core_units=(CoreUnit.AIC_MTE2,), costmodel_key="L1_FILL",
    ),
    "ts.vec_dup": OpDef(
        name="ts.vec_dup",
        op_code=TileOpCode.VEC_DUP,
        outputs=("dst",),
        attrs={
            "scalar": AttrDef("expr", default=0),
            "inplace": AttrDef("bool", default=False),
            **_PERF_ATTRS,
        },
        effects=(EffectDef("dst", EffectKind.WRITE),),
        core_units=(CoreUnit.VEC,),
        costmodel_key="VEC_DUP",
    ),
    # TOPK currently uses an approximate migration costmodel, not an accuracy-validated model.
    "ts.topk": OpDef(
        name="ts.topk",
        op_code=TileOpCode.TOPK,
        inputs=("src",),
        outputs=("dst",),
        attrs={
            "k": AttrDef("int", default=None),
            "dim": AttrDef("int", default=-1),
            "largest": AttrDef("bool", default=True),
            "sorted": AttrDef("bool", default=True),
            **_PERF_ATTRS,
        },
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="TOPK",
    ),
    "ts.scalar_aiv": OpDef(
        name="ts.scalar_aiv",
        op_code=TileOpCode.SCALAR_AIV,
        attrs={"raw_inst_name": AttrDef("str", default=None), "hivm_ssbuffer": AttrDef("expr", default=None), "hivm_scalar_assign": AttrDef("expr", default=None), **_PERF_ATTRS},
        effects=(),
        core_units=(CoreUnit.AIV_SCALAR,),
        costmodel_key="SCALAR_AIV",
    ),
    "ts.scalar_expr": _api_io(
        "ts.scalar_expr", TileOpCode.SCALAR_AIV, inputs=(), core_units=(CoreUnit.AIV_SCALAR,),
        attrs={"operation": AttrDef("str", required=True), "scalar": AttrDef("expr", default=None)},
    ),
    "ts.get_acc_val": _api_io(
        "ts.get_acc_val", TileOpCode.GET_ACC_VAL, core_units=(CoreUnit.AIV_SCALAR,),
    ),
    "ts.set_value": _api_io(
        "ts.set_value", TileOpCode.SET_VALUE, core_units=(CoreUnit.AIV_SCALAR,),
        attrs={"dependency_source": AttrDef("str", default="scalar_ub")},
    ),
    "ts.adds_register": _api_io(
        "ts.adds_register", TileOpCode.ADDS, inputs=("src", "scalar"),
        attrs={"count": AttrDef("expr", default=None)},
    ),
    "ts.muls_register": _api_io(
        "ts.muls_register", TileOpCode.MULS, inputs=("src", "scalar"),
        attrs={"count": AttrDef("expr", default=None)},
    ),
    "ts.scalar_aic": OpDef(
        name="ts.scalar_aic",
        op_code=TileOpCode.SCALAR_AIC,
        attrs={"raw_inst_name": AttrDef("str", default=None), "hivm_ssbuffer": AttrDef("expr", default=None), "hivm_scalar_assign": AttrDef("expr", default=None), **_PERF_ATTRS},
        effects=(),
        core_units=(CoreUnit.AIC_SCALAR,),
        costmodel_key="SCALAR_AIC",
    ),
    "ts.abs": _unary("ts.abs", TileOpCode.ABS),
    "ts.clamp": _unary_api("ts.clamp", TileOpCode.CLAMP, attrs={
        "lower": AttrDef("expr", required=True),
        "upper": AttrDef("expr", required=True),
        "propagate_nan": AttrDef("str", required=True),
    }),
    "ts.exp": _unary_api(
        "ts.exp",
        TileOpCode.EXP,
        attrs={
            "taylor_expand_level": AttrDef("int", default=0),
            "cal_count": AttrDef("int", default=None),
            "is_reuse_source": AttrDef("bool", default=False),
            "tmp_buffer_mode": AttrDef("str", default="framework"),
            "tmp_buffer_bytes": AttrDef("int", default=None),
        },
    ),
    "ts.exp_with_tmp": _api_io(
        "ts.exp_with_tmp",
        TileOpCode.EXP,
        inputs=("src", "workspace"),
        read_write_inputs=("workspace",),
        attrs={
            "taylor_expand_level": AttrDef("int", default=0),
            "cal_count": AttrDef("int", default=None),
            "is_reuse_source": AttrDef("bool", default=False),
            "tmp_buffer_mode": AttrDef("str", default="explicit"),
            "tmp_buffer_bytes": AttrDef("int", default=None),
        },
    ),
    "ts.ln": _unary("ts.ln", TileOpCode.LN),
    "ts.cos": _unary("ts.cos", TileOpCode.COS),
    "ts.elu": OpDef(
        name="ts.elu",
        op_code=TileOpCode.ELU,
        inputs=("src",),
        outputs=("dst",),
        attrs={
            "alpha": AttrDef("expr", default=1.0),
            "scale": AttrDef("expr", default=1.0),
            "input_scale": AttrDef("expr", default=1.0),
            **_PERF_ATTRS,
        },
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="ELU",
    ),
    "ts.nan_to_num": OpDef(
        name="ts.nan_to_num", op_code=TileOpCode.NAN_TO_NUM,
        inputs=("src",), outputs=("dst",),
        attrs={
            "nan": AttrDef("expr", default=0.0),
            "posinf": AttrDef("expr", default=None),
            "neginf": AttrDef("expr", default=None),
            **_PERF_ATTRS,
        },
        effects=(EffectDef("src", EffectKind.READ), EffectDef("dst", EffectKind.WRITE)),
        core_units=(CoreUnit.VEC,), costmodel_key="NAN_TO_NUM",
    ),
    "ts.sin": _unary("ts.sin", TileOpCode.SIN),
    "ts.log": _unary("ts.log", TileOpCode.LOG),
    "ts.sqrt": _unary("ts.sqrt", TileOpCode.SQRT),
    "ts.rsqrt": _unary_api("ts.rsqrt", TileOpCode.RSQRT, {
        "overload": AttrDef("str", default="count"),
        "count": AttrDef("expr", default=None),
        "mask": AttrDef("expr", default=None),
        "repeat_time": AttrDef("expr", default=1),
        "is_set_mask": AttrDef("bool", default=True),
        "dst_block_stride": AttrDef("int", default=1),
        "src_block_stride": AttrDef("int", default=1),
        "dst_repeat_stride": AttrDef("int", default=8),
        "src_repeat_stride": AttrDef("int", default=8),
    }),
    "ts.relu": _unary("ts.relu", TileOpCode.RELU),
    "ts.cast": _unary_api(
        "ts.cast",
        TileOpCode.CAST,
        attrs={"round_mode": AttrDef("str", default="CAST_NONE"),
               "cast_kind": AttrDef("str", default="numeric")},
    ),
    "ts.duplicate": OpDef(
        name="ts.duplicate",
        op_code=TileOpCode.DUPLICATE,
        outputs=("dst",),
        attrs={
            "scalar": AttrDef("expr", required=True),
            "count": AttrDef("expr", default=None),
            "is_set_mask": AttrDef("bool", default=True),
            "overload": AttrDef("str", default="count"),
            "mask": AttrDef("expr", default=None),
            "repeat_time": AttrDef("expr", default=None),
            "dst_block_stride": AttrDef("int", default=1),
            "dst_repeat_stride": AttrDef("int", default=8),
            **_PERF_ATTRS,
        },
        effects=(EffectDef("dst", EffectKind.WRITE),),
        core_units=(CoreUnit.VEC,),
        costmodel_key="DUPLICATE",
    ),
    "ts.leaky_relu": _unary_api(
        "ts.leaky_relu",
        TileOpCode.LEAKY_RELU,
        attrs={
            "scalar": AttrDef("expr", required=True),
            "count": AttrDef("int", default=None),
            "is_set_mask": AttrDef("bool", default=True),
        },
    ),
    "ts.brcb": _unary_api(
        "ts.brcb",
        TileOpCode.BRCB,
        attrs={
            "repeat_time": AttrDef("int", default=None),
            "dst_block_stride": AttrDef("int", default=1),
            "dst_repeat_stride": AttrDef("int", default=8),
        },
    ),
    "ts.data_copy_ub2ub": _unary_api(
        "ts.data_copy_ub2ub",
        TileOpCode.DATA_COPY_UB2UB,
        attrs={
            "block_count": AttrDef("int", default=None),
            "block_len": AttrDef("int", default=None),
            "src_stride": AttrDef("int", default=0),
            "dst_stride": AttrDef("int", default=0),
        },
    ),
    "ts.block_reduce_max": _fixed_reduce("ts.block_reduce_max", TileOpCode.BLOCK_REDUCE_MAX),
    "ts.block_reduce_min": _fixed_reduce("ts.block_reduce_min", TileOpCode.BLOCK_REDUCE_MIN),
    "ts.block_reduce_sum": _fixed_reduce("ts.block_reduce_sum", TileOpCode.BLOCK_REDUCE_SUM),
    "ts.whole_reduce_max": _fixed_reduce("ts.whole_reduce_max", TileOpCode.WHOLE_REDUCE_MAX),
    "ts.whole_reduce_min": _fixed_reduce("ts.whole_reduce_min", TileOpCode.WHOLE_REDUCE_MIN),
    "ts.whole_reduce_sum": _fixed_reduce("ts.whole_reduce_sum", TileOpCode.WHOLE_REDUCE_SUM),
    "ts.load_data": _api_io(
        "ts.load_data",
        TileOpCode.LOAD_DATA,
        attrs={
            "overload": AttrDef("str", default="2d"),
            "repeat_time": AttrDef("expr", default=1),
            "src_stride": AttrDef("int", default=0),
            "dst_gap": AttrDef("int", default=0),
            "if_transpose": AttrDef("bool", default=False),
            "is_set_fmatrix": AttrDef("expr", default=False),
            "is_set_padding": AttrDef("bool", default=False),
            "fmatrix_mode": AttrDef("str", default="RIGHT"),
            "fmatrix_config": AttrDef("expr", default=None),
            "l1_h": AttrDef("int", default=None),
            "l1_w": AttrDef("expr", default=None),
            "pad_list": AttrDef("expr", default=None),
            "padding_value": AttrDef("expr", default=0),
            "params": AttrDef("expr", default=None),
        },
        core_units=(CoreUnit.AIC_MTE1,),
    ),
    "ts.load_data_mx": _api_io(
        "ts.load_data_mx",
        TileOpCode.LOAD_DATA,
        inputs=("src", "scale"),
        attrs={
            "overload": AttrDef("str", default="2d_mx"),
            "repeat_time": AttrDef("int", default=1),
            "src_stride": AttrDef("int", default=0),
            "dst_gap": AttrDef("int", default=0),
            "if_transpose": AttrDef("bool", default=False),
            "is_set_fmatrix": AttrDef("bool", default=False),
            "is_set_padding": AttrDef("bool", default=False),
            "fmatrix_mode": AttrDef("str", default="RIGHT"),
            "fmatrix_config": AttrDef("expr", default=None),
            "l1_h": AttrDef("int", default=None),
            "l1_w": AttrDef("int", default=None),
            "pad_list": AttrDef("expr", default=None),
            "padding_value": AttrDef("expr", default=0),
            "params": AttrDef("expr", default=None),
            "mx_data_mode": AttrDef("str", default="packed_fp4"),
        },
        core_units=(CoreUnit.AIC_MTE1,),
    ),
    "ts.load_data_with_transpose": _api_io(
        "ts.load_data_with_transpose",
        TileOpCode.LOAD_DATA_WITH_TRANSPOSE,
        attrs={
            "overload": AttrDef("str", default="v1"),
            "repeat_time": AttrDef("expr", default=1),
            "src_stride": AttrDef("int", default=0),
            "dst_gap": AttrDef("int", default=0),
            "params": AttrDef("expr", default=None),
        },
        core_units=(CoreUnit.AIC_MTE1,),
    ),
    "ts.set_fmatrix": OpDef(
        name="ts.set_fmatrix",
        op_code=TileOpCode.SET_FMATRIX,
        attrs={
            "l1_h": AttrDef("int", default=None),
            "l1_w": AttrDef("expr", default=None),
            "pad_list": AttrDef("expr", default=None),
            "mode": AttrDef("str", default="RIGHT"),
            "config": AttrDef("expr", default=None),
            **_PERF_ATTRS,
        },
        costmodel_key=TileOpCode.SET_FMATRIX.name,
    ),
    "ts.set_hf32": OpDef(
        name="ts.set_hf32", op_code=TileOpCode.SET_HF32,
        attrs={"enable_hf32": AttrDef("bool", default=False), "trans_mode": AttrDef("int", default=0), **_PERF_ATTRS},
        costmodel_key=TileOpCode.SET_HF32.name,
    ),
    "ts.set_hf32_mode": OpDef(
        name="ts.set_hf32_mode", op_code=TileOpCode.SET_HF32_MODE,
        attrs={"mode": AttrDef("expr", required=True), **_PERF_ATTRS},
        costmodel_key=TileOpCode.SET_HF32_MODE.name,
    ),
    "ts.data_cache_clean_and_invalid": _api_io(
        "ts.data_cache_clean_and_invalid", TileOpCode.DATA_CACHE_CLEAN_AND_INVALID,
        outputs=(), read_write_inputs=("src",),
        attrs={"cache_line": AttrDef("str", default="SINGLE_CACHE_LINE"), "dcci_dst": AttrDef("str", default="CACHELINE_OUT")},
        core_units=(),
    ),
    "ts.set_l2_cache_hint": _api_io(
        "ts.set_l2_cache_hint", TileOpCode.SET_L2_CACHE_HINT,
        outputs=(), read_write_inputs=("src",),
        attrs={"rw_mode": AttrDef("str", required=True), "cache_mode": AttrDef("str", required=True)},
        core_units=(),
    ),
    "ts.set_atomic_add": OpDef(name="ts.set_atomic_add", op_code=TileOpCode.SET_ATOMIC_ADD,
        attrs={**_PERF_ATTRS}, costmodel_key=TileOpCode.SET_ATOMIC_ADD.name),
    "ts.set_atomic_max": OpDef(name="ts.set_atomic_max", op_code=TileOpCode.SET_ATOMIC_MAX,
        attrs={**_PERF_ATTRS}, costmodel_key=TileOpCode.SET_ATOMIC_MAX.name),
    "ts.set_atomic_min": OpDef(name="ts.set_atomic_min", op_code=TileOpCode.SET_ATOMIC_MIN,
        attrs={**_PERF_ATTRS}, costmodel_key=TileOpCode.SET_ATOMIC_MIN.name),
    "ts.set_atomic_none": OpDef(name="ts.set_atomic_none", op_code=TileOpCode.SET_ATOMIC_NONE,
        attrs={**_PERF_ATTRS}, costmodel_key=TileOpCode.SET_ATOMIC_NONE.name),
    "ts.normalize": _api_io(
        "ts.normalize", TileOpCode.NORMALIZE,
        inputs=("input_mean", "input_variance", "input_x", "gamma", "beta", "workspace"),
        outputs=("output", "output_rstd"), read_write_inputs=("workspace",),
        attrs={
            "epsilon": AttrDef("expr", required=True), "a_length": AttrDef("int", required=True),
            "r_length": AttrDef("int", required=True), "r_length_with_padding": AttrDef("int", required=True),
            "is_reuse_source": AttrDef("bool", default=False), "is_no_gamma": AttrDef("bool", default=False),
            "is_no_beta": AttrDef("bool", default=False),
        },
    ),
    "ts.layer_norm": _api_io(
        "ts.layer_norm", TileOpCode.LAYER_NORM,
        inputs=("input_x", "gamma", "beta", "workspace"),
        outputs=("output", "output_mean", "output_rstd"), read_write_inputs=("workspace",),
        attrs={
            "epsilon": AttrDef("expr", required=True), "a_length": AttrDef("int", required=True),
            "r_length": AttrDef("int", required=True), "r_length_with_padding": AttrDef("int", required=True),
            "is_reuse_source": AttrDef("bool", default=False), "is_no_gamma": AttrDef("bool", default=False),
            "is_no_beta": AttrDef("bool", default=False), "loop_round": AttrDef("int", default=1),
        },
    ),
    "ts.matmul_set_tensor_a": _api_io(
        "ts.matmul_set_tensor_a", TileOpCode.MATMUL_SET_TENSOR_A, outputs=(),
        attrs={"is_transpose_a": AttrDef("bool", default=False), "is_scalar": AttrDef("bool", default=False)}, core_units=(),
    ),
    "ts.matmul_set_tensor_b": _api_io(
        "ts.matmul_set_tensor_b", TileOpCode.MATMUL_SET_TENSOR_B, outputs=(),
        attrs={"is_transpose_b": AttrDef("bool", default=False), "is_scalar": AttrDef("bool", default=False)}, core_units=(),
    ),
    "ts.matmul_set_bias": _api_io("ts.matmul_set_bias", TileOpCode.MATMUL_SET_BIAS, outputs=(), core_units=()),
    "ts.matmul_set_org_shape": OpDef(
        name="ts.matmul_set_org_shape", op_code=TileOpCode.MATMUL_SET_ORG_SHAPE,
        attrs={"org_m": AttrDef("int", required=True), "org_n": AttrDef("int", required=True),
               "org_ka": AttrDef("int", required=True), "org_kb": AttrDef("int", default=None),
               "org_kc": AttrDef("int", default=0), **_PERF_ATTRS},
        costmodel_key=TileOpCode.MATMUL_SET_ORG_SHAPE.name,
    ),
    "ts.matmul_set_single_shape": OpDef(
        name="ts.matmul_set_single_shape", op_code=TileOpCode.MATMUL_SET_SINGLE_SHAPE,
        attrs={"single_m": AttrDef("int", required=True), "single_n": AttrDef("int", required=True),
               "single_k": AttrDef("int", required=True), **_PERF_ATTRS},
        costmodel_key=TileOpCode.MATMUL_SET_SINGLE_SHAPE.name,
    ),
    "ts.matmul_iterate": _api_io(
        "ts.matmul_iterate", TileOpCode.MATMUL_ITERATE,
        inputs=("a", "b", "acc"), outputs=("acc_out",), read_write_inputs=("acc",),
        attrs={"m": AttrDef("int", default=None), "n": AttrDef("int", default=None), "k": AttrDef("int", default=None),
               "sync": AttrDef("bool", default=True), "en_partial_sum": AttrDef("bool", default=False)},
        core_units=(CoreUnit.CUBE,),
    ),
    "ts.matmul_get_tensor_c": _api_io(
        "ts.matmul_get_tensor_c", TileOpCode.MATMUL_GET_TENSOR_C,
        inputs=("acc",), outputs=("dst",),
        attrs={"sync": AttrDef("bool", default=True), "en_atomic": AttrDef("int", default=0),
               "en_sequential_write": AttrDef("bool", default=False)},
        core_units=(CoreUnit.AIC_FIXPIPE,),
    ),
    "ts.matmul_iterate_all": _api_io(
        "ts.matmul_iterate_all", TileOpCode.MATMUL_ITERATE_ALL,
        inputs=("a", "b", "acc"), outputs=("dst",), read_write_inputs=("acc",),
        attrs={"m": AttrDef("int", default=None), "n": AttrDef("int", default=None), "k": AttrDef("int", default=None),
               "iterate_count": AttrDef("int", default=1), "sync": AttrDef("bool", default=True),
               "en_atomic": AttrDef("int", default=0), "en_sequential_write": AttrDef("bool", default=False),
               "wait_iterate_all": AttrDef("bool", default=False), "fake_msg": AttrDef("bool", default=False)},
        core_units=(CoreUnit.CUBE, CoreUnit.AIC_FIXPIPE),
    ),
    "ts.matmul_wait_iterate_all": OpDef(name="ts.matmul_wait_iterate_all", op_code=TileOpCode.MATMUL_WAIT_ITERATE_ALL,
        attrs={**_PERF_ATTRS}, costmodel_key=TileOpCode.MATMUL_WAIT_ITERATE_ALL.name),
    "ts.matmul_end": OpDef(name="ts.matmul_end", op_code=TileOpCode.MATMUL_END,
        attrs={**_PERF_ATTRS}, costmodel_key=TileOpCode.MATMUL_END.name),
    "ts.data_copy": _api_io(
        "ts.data_copy",
        TileOpCode.DATA_COPY,
        attrs={
            "overload": AttrDef("str", default="params"),
            "transport": AttrDef("str", default="local"),
            "count": AttrDef("expr", default=None),
            "block_count": AttrDef("expr", default=None),
            "block_len": AttrDef("expr", default=None),
            "src_stride": AttrDef("expr", default=0),
            "dst_stride": AttrDef("expr", default=0),
            "params": AttrDef("expr", default=None),
            "enhanced_params": AttrDef("expr", default=None),
            "enable_small_c0": AttrDef("bool", default=False),
            "nd_num": AttrDef("expr", default=None),
            "n_value": AttrDef("expr", default=None),
            "d_value": AttrDef("expr", default=None),
            "src_d_value": AttrDef("expr", default=None),
            "dst_nz_n_stride": AttrDef("expr", default=None),
            "dst_nz_c0_stride": AttrDef("expr", default=None),
            "src_nd_matrix_stride": AttrDef("expr", default=0),
            "dst_nz_matrix_stride": AttrDef("expr", default=0),
            "dst_d_stride": AttrDef("expr", default=None),
            "n_size": AttrDef("expr", default=None),
            "m_size": AttrDef("expr", default=None),
            "dn_num": AttrDef("int", default=None),
            "src_dn_matrix_stride": AttrDef("int", default=None),
            "cache_mode": AttrDef("int", default=0),
            "bandwidth_core_count": AttrDef("int", default=None),
            "kfc_c310_ssbuf": AttrDef("bool", default=False),
            "mix_core_aic_ratio_one": AttrDef("bool", default=True),
        },
        core_units=(),
    ),
    "ts.data_copy_pad": _api_io(
        "ts.data_copy_pad",
        TileOpCode.DATA_COPY_PAD,
        attrs={
            "overload": AttrDef("str", default="params"),
            "transport": AttrDef("str", default="local"),
            "atomic": AttrDef("bool", default=False),
            "padding_mode": AttrDef("str", default="Normal"),
            "block_count": AttrDef("expr", default=None),
            "block_len": AttrDef("expr", default=None),
            "src_stride": AttrDef("expr", default=0),
            "dst_stride": AttrDef("expr", default=0),
            "is_pad": AttrDef("bool", default=False),
            "left_padding": AttrDef("expr", default=0),
            "right_padding": AttrDef("expr", default=0),
            "padding_value": AttrDef("expr", default=0),
            "params": AttrDef("expr", default=None),
            "pad_params": AttrDef("expr", default=None),
            "nd2nz_params": AttrDef("expr", default=None),
            "nd_num": AttrDef("expr", default=None),
            "n_value": AttrDef("expr", default=None),
            "d_value": AttrDef("expr", default=None),
            "src_d_value": AttrDef("int", default=None),
            "src_nd_matrix_stride": AttrDef("int", default=None),
            "dst_nz_n_stride": AttrDef("int", default=None),
            "dst_nz_c0_stride": AttrDef("int", default=None),
            "dst_nz_matrix_stride": AttrDef("int", default=None),
            "kfc_c310_ssbuf": AttrDef("bool", default=False),
        },
        core_units=(),
    ),
    "ts.fixpipe": _api_io(
        "ts.fixpipe",
        TileOpCode.FIXPIPE,
        attrs={
            "format": AttrDef("str", default="ROW_MAJOR"),
            "is_to_ub": AttrDef("bool", default=False),
            "n_size": AttrDef("expr", default=None),
            "m_size": AttrDef("expr", default=None),
            "src_stride": AttrDef("expr", default=None),
            "dst_stride": AttrDef("expr", default=None),
            "en_relu": AttrDef("bool", default=False),
            "quant_pre": AttrDef("expr", default=None),
            "deq_scalar": AttrDef("expr", default=None),
            "nd_num": AttrDef("int", default=None),
            "src_nd_stride": AttrDef("int", default=None),
            "dst_nd_stride": AttrDef("int", default=None),
            "is_channel_split": AttrDef("bool", default=False),
            "unit_flag": AttrDef("int", default=0),
            "params": AttrDef("expr", default=None),
        },
        core_units=(CoreUnit.AIC_FIXPIPE,),
    ),
    "ts.fixpipe_with_tmp": _api_io(
        "ts.fixpipe_with_tmp",
        TileOpCode.FIXPIPE,
        inputs=("src", "cbuf_workspace"),
        attrs={
            "format": AttrDef("str", default="ROW_MAJOR"),
            "is_to_ub": AttrDef("bool", default=False),
            "n_size": AttrDef("expr", default=None),
            "m_size": AttrDef("expr", default=None),
            "src_stride": AttrDef("expr", default=None),
            "dst_stride": AttrDef("expr", default=None),
            "en_relu": AttrDef("bool", default=False),
            "quant_pre": AttrDef("expr", default=None),
            "deq_scalar": AttrDef("expr", default=None),
            "nd_num": AttrDef("int", default=None),
            "src_nd_stride": AttrDef("int", default=None),
            "dst_nd_stride": AttrDef("int", default=None),
            "is_channel_split": AttrDef("bool", default=False),
            "unit_flag": AttrDef("int", default=0),
            "params": AttrDef("expr", default=None),
        },
        core_units=(CoreUnit.AIC_FIXPIPE,),
    ),
    "ts.pipe_barrier": OpDef(
        name="ts.pipe_barrier",
        op_code=TileOpCode.PIPE_BARRIER,
        attrs={
            "pipe": AttrDef("str", required=True),
            "core_type": AttrDef("str", default="AIV"),
        },
        effects=(),
        costmodel_key=TileOpCode.PIPE_BARRIER,
    ),
    "ts.source_event": OpDef(
        name="ts.source_event",
        op_code=TileOpCode.SOURCE_EVENT,
        attrs={
            "event_kind": AttrDef("str", required=True),
            "source_location": AttrDef("str", default=""),
            "scope": AttrDef("str", default=""),
            "repeat_count": AttrDef("expr", default=1),
            "request_bytes": AttrDef("expr", default=0),
            "payload_bytes": AttrDef("expr", default=0),
            "stride_bytes": AttrDef("expr", default=0),
            "runtime_dependent": AttrDef("bool", default=False),
            "physical_bytes_known": AttrDef("bool", default=False),
            "details": AttrDef("str", default=""),
        },
        effects=(),
        costmodel_key=None,
    ),
    "ts.sync_all": OpDef(
        name="ts.sync_all",
        op_code=TileOpCode.SYNC_ALL,
        attrs={
            "is_aiv_only": AttrDef("bool", default=True),
            "trigger_pipe": AttrDef("str", default="PIPE_ALL"),
            "wait_pipe": AttrDef("str", default="PIPE_ALL"),
            "mix_core_aic_ratio_one": AttrDef("bool", default=True),
            "sync_domain": AttrDef("str", default="all_cores"),
            "sync_id": AttrDef("expr", default=None),
            **_PERF_ATTRS,
        },
        effects=(),
        costmodel_key=TileOpCode.SYNC_ALL.name,
    ),
    "ts.trans_data_to_5hd": _api_io(
        "ts.trans_data_to_5hd",
        TileOpCode.TRANS_DATA_TO_5HD,
        inputs=tuple(f"src{index}" for index in range(16)),
        outputs=tuple(f"dst{index}" for index in range(16)),
        attrs={
            "overload": AttrDef("str", default="tensor_list"),
            "dst_high_half": AttrDef("bool", default=False),
            "src_high_half": AttrDef("bool", default=False),
            "repeat_times": AttrDef("int", default=None),
            "dst_repeat_stride": AttrDef("int", default=None),
            "src_repeat_stride": AttrDef("int", default=None),
            "address_list_size": AttrDef("int", default=16),
            "address_mode": AttrDef("bool", default=False),
            "data_dtype": AttrDef("expr", default=None),
        },
    ),
    "ts.set_load_data_repeat": OpDef(
        name="ts.set_load_data_repeat",
        op_code=TileOpCode.SET_LOAD_DATA_REPEAT,
        attrs={
            "repeat_stride": AttrDef("int", required=True),
            "repeat_time": AttrDef("int", required=True),
            "repeat_mode": AttrDef("int", required=True),
            "dst_stride": AttrDef("int", required=True),
            **_PERF_ATTRS,
        },
        effects=(),
        core_units=(),
        costmodel_key=TileOpCode.SET_LOAD_DATA_REPEAT.name,
    ),
    "ts.select_with_bytes_mask": _api_io(
        "ts.select_with_bytes_mask",
        TileOpCode.SELECT_WITH_BYTES_MASK,
        inputs=("src", "mask", "workspace"),
        read_write_inputs=("mask", "workspace"),
        attrs={
            "scalar": AttrDef("expr", required=True),
            "scalar_side": AttrDef("str", required=True),
            "first_axis": AttrDef("int", required=True),
            "src_last_axis": AttrDef("int", required=True),
            "mask_last_axis": AttrDef("int", required=True),
            "is_reuse_mask": AttrDef("bool", default=True),
            "tmp_buffer_bytes": AttrDef("int", default=None),
        },
    ),
    "ts.compare_scalar": _api_io(
        "ts.compare_scalar",
        TileOpCode.COMPARE_SCALAR,
        attrs={
            "scalar": AttrDef("expr", default=0),
            "compare_mode": AttrDef("str", default="EQ"),
            "overload": AttrDef("str", default="mask"),
            "count": AttrDef("int", default=None),
            "mask": AttrDef("expr", default=None),
            "is_set_mask": AttrDef("bool", default=True),
            "repeat_time": AttrDef("int", default=1),
            "src_block_stride": AttrDef("int", default=1),
            "src_repeat_stride": AttrDef("int", default=8),
        },
    ),
    "ts.compare": _api_io(
        "ts.compare",
        TileOpCode.COMPARE,
        inputs=("lhs", "rhs"),
        attrs={
            "compare_mode": AttrDef("str", default="EQ"),
            "overload": AttrDef("str", default="count"),
            "count": AttrDef("int", default=None),
            "mask": AttrDef("expr", default=None),
            "is_set_mask": AttrDef("bool", default=True),
            "repeat_time": AttrDef("int", default=1),
            "src0_block_stride": AttrDef("int", default=1),
            "src1_block_stride": AttrDef("int", default=1),
            "src0_repeat_stride": AttrDef("int", default=8),
            "src1_repeat_stride": AttrDef("int", default=8),
        },
    ),
    "ts.set_cmp_mask": _api_io(
        "ts.set_cmp_mask",
        TileOpCode.SET_CMP_MASK,
        inputs=("src",),
        outputs=(),
        core_units=(),
    ),
    "ts.sigmoid": _api_io(
        "ts.sigmoid",
        TileOpCode.SIGMOID,
        attrs={
            "cal_count": AttrDef("int", default=None),
            "is_reuse_source": AttrDef("bool", default=False),
            "tmp_buffer_mode": AttrDef("str", default="framework"),
            "tmp_buffer_bytes": AttrDef("int", default=None),
        },
    ),
    "ts.sigmoid_with_tmp": _api_io(
        "ts.sigmoid_with_tmp",
        TileOpCode.SIGMOID,
        inputs=("src", "workspace"),
        read_write_inputs=("workspace",),
        attrs={
            "cal_count": AttrDef("int", default=None),
            "is_reuse_source": AttrDef("bool", default=False),
            "tmp_buffer_mode": AttrDef("str", default="explicit"),
            "tmp_buffer_bytes": AttrDef("int", default=None),
        },
    ),
    "ts.swish": _api_io(
        "ts.swish",
        TileOpCode.SWISH,
        attrs={
            "data_size": AttrDef("int", required=True),
            "scalar_value": AttrDef("expr", required=True),
            "is_reuse_source": AttrDef("bool", default=False),
        },
    ),
    "ts.gelu": _api_io(
        "ts.gelu", TileOpCode.GELU, inputs=("src", "workspace"),
        read_write_inputs=("workspace",),
        attrs={"data_size": AttrDef("expr", required=True),
               "high_precision": AttrDef("bool", default=False),
               "high_performance": AttrDef("bool", default=False)},
    ),
    "ts.tanh": _api_io(
        "ts.tanh",
        TileOpCode.TANH,
        attrs={
            "cal_count": AttrDef("int", default=None),
            "is_reuse_source": AttrDef("bool", default=False),
        },
    ),
    "ts.power": _power_api("ts.power", ("base", "exponent"), with_tmp=False),
    "ts.power_with_tmp": _power_api(
        "ts.power_with_tmp",
        ("base", "exponent", "workspace"),
        with_tmp=True,
    ),
    "ts.power_tensor_scalar": _power_api(
        "ts.power_tensor_scalar",
        ("base",),
        with_tmp=False,
        scalar_side="exponent",
    ),
    "ts.power_tensor_scalar_with_tmp": _power_api(
        "ts.power_tensor_scalar_with_tmp",
        ("base", "workspace"),
        with_tmp=True,
        scalar_side="exponent",
    ),
    "ts.power_scalar_tensor": _power_api(
        "ts.power_scalar_tensor",
        ("exponent",),
        with_tmp=False,
        scalar_side="base",
    ),
    "ts.power_scalar_tensor_with_tmp": _power_api(
        "ts.power_scalar_tensor_with_tmp",
        ("exponent", "workspace"),
        with_tmp=True,
        scalar_side="base",
    ),
    "ts.softmax": _softmax_api("ts.softmax", with_stats=False, with_tmp=False),
    "ts.softmax_with_tmp": _softmax_api("ts.softmax_with_tmp", with_stats=False, with_tmp=True),
    "ts.softmax_with_stats": _softmax_api("ts.softmax_with_stats", with_stats=True, with_tmp=False),
    "ts.softmax_with_stats_tmp": _softmax_api("ts.softmax_with_stats_tmp", with_stats=True, with_tmp=True),
    "ts.softmax_flash_v2": _softmax_flash_api(
        "ts.softmax_flash_v2",
        update=False,
        with_tmp=False,
    ),
    "ts.softmax_flash_v2_with_tmp": _softmax_flash_api(
        "ts.softmax_flash_v2_with_tmp",
        update=False,
        with_tmp=True,
    ),
    "ts.softmax_flash_v2_update": _softmax_flash_api(
        "ts.softmax_flash_v2_update",
        update=True,
        with_tmp=False,
    ),
    "ts.softmax_flash_v2_update_with_tmp": _softmax_flash_api(
        "ts.softmax_flash_v2_update_with_tmp",
        update=True,
        with_tmp=True,
    ),
    "ts.topk_ascend_c": _api_io(
        "ts.topk_ascend_c",
        TileOpCode.TOPK,
        inputs=("src", "src_index", "finish", "workspace"),
        outputs=("values", "indices"),
        read_write_inputs=("src", "workspace"),
        attrs={
            "k": AttrDef("int", required=True),
            "topk_tiling": AttrDef("expr", required=True),
            "outter": AttrDef("int", required=True),
            "inner": AttrDef("int", required=True),
            "n": AttrDef("int", required=True),
            "is_largest": AttrDef("bool", default=True),
            "is_init_index": AttrDef("bool", default=False),
            "is_has_finish": AttrDef("bool", default=False),
            "is_reuse_src": AttrDef("bool", default=False),
            "topk_mode": AttrDef("str", default="TOPK_NORMAL"),
            "algo": AttrDef("str", default="DEFAULT"),
            "order": AttrDef("str", default="UNSET"),
            "sorted": AttrDef("bool", default=True),
        },
    ),
    "ts.sort": _api_io(
        "ts.sort",
        TileOpCode.SORT,
        inputs=("src", "src_index", "workspace"),
        outputs=("dst", "dst_index"),
        read_write_inputs=("workspace",),
        attrs={
            "count": AttrDef("int", required=True),
            "is_reuse_source": AttrDef("bool", default=False),
            "sort_type": AttrDef("str", default="RADIX_SORT"),
            "is_descend": AttrDef("bool", default=False),
        },
    ),
    "ts.sort_pairs": _api_io(
        "ts.sort_pairs", TileOpCode.SORT,
        inputs=("keys", "indices"), outputs=("pairs",),
        attrs={"count": AttrDef("expr", required=True),
               "packed_pairs": AttrDef("bool", default=True)},
    ),
    "ts.merge_pairs": _api_io(
        "ts.merge_pairs", TileOpCode.MRGSORT,
        inputs=("pairs", "selection_indices"), outputs=("merged_pairs",),
        attrs={"queue_count": AttrDef("expr", required=True),
               "queue_length": AttrDef("expr", required=True),
               "packed_pairs": AttrDef("bool", default=True)},
    ),
    "ts.sort32": _api_io(
        "ts.sort32",
        TileOpCode.SORT32,
        inputs=("src0", "src1"),
        outputs=("dst",),
        attrs={
            "repeat_time": AttrDef("expr", default=None),
            **_PERF_ATTRS,
        },
    ),
    "ts.mrg_sort": _api_io(
        "ts.mrg_sort",
        TileOpCode.MRGSORT,
        inputs=("src1", "src2", "src3", "src4"),
        outputs=("dst",),
        attrs={
            "element_lengths": AttrDef("list", default=None),
            "valid_bit": AttrDef("int", default=0b1111),
            "if_exhausted_suspension": AttrDef("bool", default=False),
            "repeat_time": AttrDef("expr", default=None),
            **_PERF_ATTRS,
        },
    ),
    "ts.gather_mask": _api_io(
        "ts.gather_mask",
        TileOpCode.GATHER_MASK,
        inputs=("src0",),
        outputs=("dst",),
        attrs={
            "src1_pattern": AttrDef("int", default=None),
            "reduce_mode": AttrDef("bool", default=False),
            "mask": AttrDef("int", default=0),
            "repeat_time": AttrDef("expr", default=None),
            "src0_block_stride": AttrDef("int", default=1),
            "src0_repeat_stride": AttrDef("int", default=8),
            "src1_repeat_stride": AttrDef("int", default=0),
            **_PERF_ATTRS,
        },
    ),
    "ts.extract": _api_io(
        "ts.extract",
        TileOpCode.EXTRACT,
        inputs=("sorted",),
        outputs=("dst_value", "dst_index"),
        attrs={
            "repeat_time": AttrDef("expr", default=None),
            **_PERF_ATTRS,
        },
    ),
    "ts.arith_progression": _api_io(
        "ts.arith_progression",
        TileOpCode.ARITH_PROGRESSION,
        inputs=(),
        outputs=("dst",),
        attrs={
            "first_term": AttrDef("expr", default=0),
            "common_diff": AttrDef("expr", default=1),
            "count": AttrDef("int", default=None),
            **_PERF_ATTRS,
        },
    ),
    "ts.init_global_memory": _api_io(
        "ts.init_global_memory",
        TileOpCode.INIT_GLOBAL_MEMORY,
        inputs=(),
        outputs=("dst",),
        core_units=(CoreUnit.AIV_MTE3,),
        attrs={
            "count": AttrDef("int", default=None),
            "value": AttrDef("expr", required=True),
            **_PERF_ATTRS,
        },
    ),
    "ts.strided_slice": _unary("ts.strided_slice", TileOpCode.STRIDED_SLICE),
    "ts.transpose": _unary_api("ts.transpose", TileOpCode.TRANSPOSE,
        {"permutation": AttrDef("list", default=None)}),
    "ts.cumsum": _unary("ts.cumsum", TileOpCode.CUMSUM),
    "ts.round": _unary("ts.round", TileOpCode.ROUND),
    "ts.floor": OpDef(
        name="ts.floor",
        op_code=TileOpCode.FLOOR,
        inputs=("src",),
        outputs=("dst",),
        attrs={"rounding_mode": AttrDef("str", default="floor"), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="FLOOR",
    ),
    "ts.scatter": OpDef(
        name="ts.scatter",
        op_code=TileOpCode.SCATTER,
        inputs=("src",),
        outputs=("dst",),
        attrs=dict(_PERF_ATTRS),
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.AIV_MTE3,),
        costmodel_key="SCATTER",
    ),
    "ts.assemble": OpDef(
        name="ts.assemble",
        op_code=TileOpCode.ASSEMBLE,
        inputs=("src0", "src1"),
        outputs=("dst",),
        attrs={"axis": AttrDef("int", default=0), **_PERF_ATTRS},
        effects=(
            EffectDef("src0", EffectKind.READ),
            EffectDef("src1", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(),
        costmodel_key="ASSEMBLE",
    ),
    "ts.reduce_max_with_index": OpDef(
        name="ts.reduce_max_with_index", op_code=TileOpCode.REDUCE_MAX_WITH_INDEX,
        inputs=("src", "indices"), outputs=("value", "index"),
        input_count_options=(1, 2),
        attrs={"axis": AttrDef("int", required=True),
               "tie_break": AttrDef("str", default="left"), **_PERF_ATTRS},
        effects=(EffectDef("src", EffectKind.READ), EffectDef("indices", EffectKind.READ),
                 EffectDef("value", EffectKind.WRITE),
                 EffectDef("index", EffectKind.WRITE)),
        core_units=(CoreUnit.VEC,), costmodel_key="REDUCE_MAX_WITH_INDEX",
    ),
    "ts.deinterleave": OpDef(
        name="ts.deinterleave", op_code=TileOpCode.DEINTERLEAVE,
        inputs=("src",), outputs=("dst",),
        attrs={"channel": AttrDef("int", required=True),
               "channel_count": AttrDef("int", default=2), **_PERF_ATTRS},
        effects=(EffectDef("src", EffectKind.READ), EffectDef("dst", EffectKind.WRITE)),
        core_units=(CoreUnit.VEC,), costmodel_key="DEINTERLEAVE",
    ),
    "ts.reduce_sum": OpDef(
        name="ts.reduce_sum",
        op_code=TileOpCode.REDUCE_SUM,
        inputs=("src",),
        outputs=("dst",),
        attrs={"axis": AttrDef("int", required=True), "keepdim": AttrDef("bool", default=False), "independent_reductions": AttrDef("bool", default=False), "reduction_combiner": AttrDef("str", default=None), "reduction_padding_valid": AttrDef("bool", default=None), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="REDUCE_SUM",
    ),
    "ts.reduce_max": OpDef(
        name="ts.reduce_max",
        op_code=TileOpCode.REDUCE_MAX,
        inputs=("src",),
        outputs=("dst",),
        attrs={"axis": AttrDef("int", required=True), "keepdim": AttrDef("bool", default=False), "independent_reductions": AttrDef("bool", default=False), "reduction_combiner": AttrDef("str", default=None), "reduction_padding_valid": AttrDef("bool", default=None), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="REDUCE_MAX",
    ),
    "ts.reduce_min": OpDef(
        name="ts.reduce_min",
        op_code=TileOpCode.REDUCE_MIN,
        inputs=("src",),
        outputs=("dst",),
        attrs={"axis": AttrDef("int", required=True), "keepdim": AttrDef("bool", default=False), "independent_reductions": AttrDef("bool", default=False), "reduction_combiner": AttrDef("str", default=None), "reduction_padding_valid": AttrDef("bool", default=None), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="REDUCE_MIN",
    ),
    "ts.reduce_sum_ascend_c": _ascend_reduce(
        "ts.reduce_sum_ascend_c",
        TileOpCode.REDUCE_SUM,
        with_tmp=False,
        extra_attr="is_set_mask",
    ),
    "ts.reduce_sum_ascend_c_with_tmp": _ascend_reduce(
        "ts.reduce_sum_ascend_c_with_tmp",
        TileOpCode.REDUCE_SUM,
        with_tmp=True,
        extra_attr="is_set_mask",
    ),
    "ts.reduce_max_ascend_c": _ascend_reduce(
        "ts.reduce_max_ascend_c",
        TileOpCode.REDUCE_MAX,
        with_tmp=False,
        extra_attr="cal_index",
    ),
    "ts.reduce_max_ascend_c_with_tmp": _ascend_reduce(
        "ts.reduce_max_ascend_c_with_tmp",
        TileOpCode.REDUCE_MAX,
        with_tmp=True,
        extra_attr="cal_index",
    ),
    "ts.reduce_min_ascend_c": _ascend_reduce(
        "ts.reduce_min_ascend_c",
        TileOpCode.REDUCE_MIN,
        with_tmp=False,
        extra_attr="cal_index",
    ),
    "ts.reduce_min_ascend_c_with_tmp": _ascend_reduce(
        "ts.reduce_min_ascend_c_with_tmp",
        TileOpCode.REDUCE_MIN,
        with_tmp=True,
        extra_attr="cal_index",
    ),
    "ts.sparse_cube_load": OpDef(
        name="ts.sparse_cube_load",
        op_code=TileOpCode.SPARSE_CUBE_LOAD,
        inputs=("src",),
        outputs=("dst",),
        attrs={
            "access_groups": AttrDef("expr", default=1),
            "distinct_ratio": AttrDef("expr", default=1.0),
            **_PERF_ATTRS,
        },
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.AIC_MTE2,),
        costmodel_key="SPARSE_CUBE_LOAD",
    ),
    "ts.broadcast": OpDef(
        name="ts.broadcast",
        op_code=TileOpCode.BROADCAST,
        inputs=("src",),
        outputs=("dst",),
        attrs={"axis": AttrDef("int", required=True), "broadcast_shape": AttrDef("expr", default=None), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="BROADCAST",
    ),
    "ts.mmad": OpDef(
        name="ts.mmad",
        op_code=TileOpCode.MMAD,
        inputs=("acc", "a", "b"),
        outputs=("acc",),
        attrs={
            "accumulate": AttrDef("bool", default=True),
            "transpose_a": AttrDef("bool", default=False),
            "transpose_b": AttrDef("bool", default=False),
            **_PERF_ATTRS,
        },
        effects=(
            EffectDef("a", EffectKind.READ),
            EffectDef("b", EffectKind.READ),
            EffectDef("acc", EffectKind.READ_WRITE),
        ),
        core_units=(CoreUnit.CUBE,),
        costmodel_key="MMAD",
    ),
    "ts.gemm": OpDef(
        name="ts.gemm",
        op_code=TileOpCode.GEMM,
        inputs=("a", "b"),
        outputs=("c",),
        attrs={
            "transpose_a": AttrDef("bool", default=False),
            "transpose_b": AttrDef("bool", default=False),
            # Exact semantic MACs for sparse proxies whose rectangular tensor
            # shape intentionally represents latency/execution work instead.
            "semantic_macs": AttrDef("expr", default=None),
            **_PERF_ATTRS,
        },
        effects=(
            EffectDef("a", EffectKind.READ),
            EffectDef("b", EffectKind.READ),
            EffectDef("c", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.CUBE,),
        costmodel_key="GEMM",
    ),
    # ── Conv family (theoretical path, migrated from gamma) ──
    "ts.conv2d": _conv("ts.conv2d", TileOpCode.CONV2D, (CoreUnit.CUBE,)),
    "ts.conv3d": _conv("ts.conv3d", TileOpCode.CONV3D, (CoreUnit.CUBE,)),
    "ts.conv_depthwise": _conv("ts.conv_depthwise", TileOpCode.CONV_DEPTHWISE, (CoreUnit.VEC,)),
    "ts.conv_transpose2d": _conv("ts.conv_transpose2d", TileOpCode.CONV_TRANSPOSE2D, (CoreUnit.CUBE,)),
    # ── Index / gather / scatter (theoretical path) ──
    "ts.gather": OpDef(
        name="ts.gather",
        op_code=TileOpCode.GATHER,
        inputs=("src", "index"),
        outputs=("dst",),
        attrs={"axis": AttrDef("int", default=-1), **_PERF_ATTRS},
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("index", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="GATHER",
    ),
    "ts.index_gather": OpDef(
        name="ts.index_gather",
        op_code=TileOpCode.INDEX_GATHER,
        inputs=("src", "index"),
        outputs=("dst",),
        attrs=dict(_PERF_ATTRS),
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("index", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="INDEX_GATHER",
    ),
    "ts.index_put": OpDef(
        name="ts.index_put",
        op_code=TileOpCode.INDEX_PUT,
        inputs=("self", "src", "index"),
        outputs=("dst",),
        attrs={
            **_PERF_ATTRS,
            # slice_scatter 切片写：写入体量 = value 体量（costmodel 据此计费），
            # dim/start/end/step 决定写入区域语义；select_scatter 用 dim/index。
            "slice_mode": AttrDef("str", default=None),
            "dim": AttrDef("int", default=None),
            "index": AttrDef("int", default=None),
            "start": AttrDef("int", default=None),
            "end": AttrDef("int", default=None),
            "step": AttrDef("int", default=None),
        },
        effects=(
            EffectDef("self", EffectKind.READ),
            EffectDef("src", EffectKind.READ),
            EffectDef("index", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.AIV_MTE3,),
        costmodel_key="INDEX_PUT",
    ),
    "ts.range": OpDef(
        name="ts.range",
        op_code=TileOpCode.RANGE,
        outputs=("dst",),
        attrs={"start": AttrDef("expr", default=0), "step": AttrDef("expr", default=1), **_PERF_ATTRS},
        effects=(EffectDef("dst", EffectKind.WRITE),),
        core_units=(CoreUnit.VEC,),
        costmodel_key="RANGE",
    ),
    "ts.eye": OpDef(
        name="ts.eye",
        op_code=TileOpCode.EYE,
        outputs=("dst",),
        attrs=dict(_PERF_ATTRS),
        effects=(EffectDef("dst", EffectKind.WRITE),),
        core_units=(CoreUnit.VEC,),
        costmodel_key="EYE",
    ),
    "ts.random_uniform": OpDef(
        name="ts.random_uniform",
        op_code=TileOpCode.RANDOM_UNIFORM,
        outputs=("dst",),
        attrs={
            "distribution": AttrDef("str", default="continuous_uniform"),
            "low": AttrDef("expr", default=0.0),
            "high": AttrDef("expr", default=1.0),
            "has_generator": AttrDef("bool", default=False),
            "inplace": AttrDef("bool", default=False),
            **_PERF_ATTRS,
        },
        effects=(EffectDef("dst", EffectKind.WRITE),),
        core_units=(CoreUnit.VEC,),
        costmodel_key="RANDOM_UNIFORM",
    ),
    "ts.random_normal": OpDef(
        name="ts.random_normal",
        op_code=TileOpCode.RANDOM_NORMAL,
        outputs=("dst",),
        attrs={"distribution": AttrDef("str", default="normal"), **_PERF_ATTRS},
        effects=(EffectDef("dst", EffectKind.WRITE),),
        core_units=(CoreUnit.VEC,),
        costmodel_key="RANDOM_NORMAL",
    ),
    "ts.permute": _unary("ts.permute", TileOpCode.PERMUTE),
    "ts.expand": _unary("ts.expand", TileOpCode.EXPAND),
    "ts.pad": _unary("ts.pad", TileOpCode.PAD),
    "ts.sort_indices": OpDef(
        name="ts.sort_indices",
        op_code=TileOpCode.SORT_INDICES,
        inputs=("src",),
        outputs=("dst",),
        attrs={
            "dim": AttrDef("int", default=-1),
            "descending": AttrDef("bool", default=False),
            "stable": AttrDef("bool", default=False),
            **_PERF_ATTRS,
        },
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="SORT_INDICES",
    ),
    "ts.fft": OpDef(
        name="ts.fft",
        op_code=TileOpCode.FFT,
        inputs=("src",),
        outputs=("dst",),
        attrs={
            "dim": AttrDef("list", default=None),
            "s": AttrDef("list", default=None),
            "norm": AttrDef("str", default="backward"),
            "inverse": AttrDef("bool", default=False),
            **_PERF_ATTRS,
        },
        effects=(
            EffectDef("src", EffectKind.READ),
            EffectDef("dst", EffectKind.WRITE),
        ),
        core_units=(CoreUnit.VEC,),
        costmodel_key="FFT",
    ),
    "ts.pow": _elementwise("ts.pow", TileOpCode.POW),
}


# A source HardEvent may order a transfer after a scalar/vector producer.
# The extra operand carries that dependency only; DataCopyPad still moves src.
BUILTIN_OP_DEFS["ts.data_copy_pad_after"] = _api_io(
    "ts.data_copy_pad_after", TileOpCode.DATA_COPY_PAD, inputs=("src", "dependency"),
    attrs=BUILTIN_OP_DEFS["ts.data_copy_pad"].attrs, core_units=(),
)


# One parameter declaration per API family, indexed for the two existing
# backend lookup paths. MIR overload names remain explicit: sharing a
# costmodel key alone does not opt an overload into capturing a symbol env.
# Expression evaluation and memoization stay in the duration provider.
_SYMBOLIC_ATTR_GROUPS = {
    ("ts.rsqrt",): ("count", "mask", "repeat_time"),
    ("ts.gelu",): ("data_size",),
    ("ts.adds_register",): ("count",),
    ("ts.muls_register",): ("count",),
    ("ts.data_copy",): (
        "count", "block_count", "block_len", "src_stride", "dst_stride",
        "nd_num", "n_value", "d_value", "src_d_value", "dst_nz_n_stride",
        "dst_nz_c0_stride", "src_nd_matrix_stride", "dst_nz_matrix_stride",
        "dst_d_stride", "n_size", "m_size",
    ),
    ("ts.data_copy_pad", "ts.data_copy_pad_after"): (
        "block_count", "block_len", "src_stride", "dst_stride",
        "left_padding", "right_padding", "nd_num", "n_value", "d_value",
    ),
    ("ts.softmax_flash_v2", "ts.softmax_flash_v2_with_tmp",
     "ts.softmax_flash_v2_update", "ts.softmax_flash_v2_update_with_tmp"): (
        "is_basic_block", "tiling", "shape_info",
    ),
    ("ts.load_data",): ("repeat_time", "params", "is_set_fmatrix", "l1_w"),
    ("ts.fixpipe", "ts.fixpipe_with_tmp"): ("m_size", "n_size", "src_stride", "dst_stride"),
    ("ts.load_data_with_transpose",): ("repeat_time",),
    ("ts.sort32",): ("repeat_time",),
    ("ts.mrg_sort",): ("repeat_time",),
    ("ts.gather_mask",): ("repeat_time",),
    ("ts.extract",): ("repeat_time",),
}
SYMBOLIC_ATTRS_BY_OP = {
    name: attrs for names, attrs in _SYMBOLIC_ATTR_GROUPS.items() for name in names
}
SYMBOLIC_ATTRS_BY_COSTMODEL = {
    BUILTIN_OP_DEFS[name].costmodel_key: attrs
    for name, attrs in SYMBOLIC_ATTRS_BY_OP.items()
}


def get_op_def(name: str) -> OpDef:
    """获取op def相关内容。"""
    try:
        return BUILTIN_OP_DEFS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown MIR op schema: {name}") from exc
