# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5/Arch35 MoeGatingTopK engineering model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.backend.planning.mappings import LinearIndexMapping
from core.common.entity import DType
from core.arch.loader import load_arc_config
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.moe_gating_topk.a5.dsl import moe_gating_topk_a5
from ops.eng.moe_gating_topk.a5.tiling import (
    replay_moe_gating_topk_a5_tiling,
)


_SUPPORTED_X_DTYPES = {DType.FP16, DType.BF16, DType.FP32}
_SUPPORTED_HASH_DTYPES = {DType.INT32, DType.INT64}
_VFSIM_OUT_DIR = str(
    Path(__file__).resolve().parents[4] / "output" / "vfsimulator" / "moe_gating_top_k"
)


@dataclass
class MoeGatingTopKExtraParam(OperatorExtraParam):
    k: int = -1
    k_group: int = 1
    group_count: int = 1
    group_select_mode: int = 0
    renorm: int = 0
    norm_type: int = 0
    out_flag: bool = False
    routed_scaling_factor: float = 1.0
    eps: float = 1e-20


@dataclass(frozen=True)
class _A5Case:
    x_shape: list[int]
    bias_shape: list[int] | None
    input_ids_shape: list[int] | None
    tid2eid_shape: list[int] | None
    y_shape: list[int]
    expert_idx_shape: list[int]
    out_shape: list[int]
    x_dtype: DType
    bias_dtype: DType
    input_ids_dtype: DType
    tid2eid_dtype: DType
    y_dtype: DType
    expert_idx_dtype: DType
    out_dtype: DType
    k: int
    k_group: int
    group_count: int
    group_select_mode: int
    renorm: int
    norm_type: int
    out_flag: bool
    routed_scaling_factor: float
    eps: float

    @property
    def has_bias(self) -> bool:
        return self.bias_shape is not None

    @property
    def hash_flag(self) -> bool:
        return self.input_ids_shape is not None and self.tid2eid_shape is not None


class EngMoeGatingTopKA5(EngineeringOperator):
    """Source-faithful MoeGatingTopK model for A5/Arch35."""

    extra_param_class = MoeGatingTopKExtraParam

    @property
    def core_mapping(self):
        return LinearIndexMapping(index_order=("core_id",))

    def _load_arc_config(self):
        return load_arc_config(self.op_input.target)

    def _effective_aiv_core_num(self, arc_config=None) -> int:
        arc_config = arc_config or self._load_arc_config()
        return int(self.op_input.aiv_core_num or arc_config.core_config.vec_core_num)

    @staticmethod
    def _dtype(value: Any) -> DType:
        return value if isinstance(value, DType) else DType.from_str(str(value).upper())

    def _parse_dict_case(self) -> _A5Case:
        data = self.op_input.input_dict
        raw_x_shape = data.get("input_shape", data.get("x_shape"))
        if raw_x_shape is None:
            if "row" not in data or not ({"expert_count", "col"} & set(data)):
                raise ValueError(
                    f"[EngOp.{self.op_name()}]: input_dict requires input_shape or row/expert_count"
                )
            raw_x_shape = [data["row"], data.get("expert_count", data.get("col"))]
        x_shape = [int(value) for value in raw_x_shape]
        if "input_dtype" not in data:
            raise ValueError(f"[EngOp.{self.op_name()}]: input_dict requires input_dtype")
        x_dtype = self._dtype(data["input_dtype"])

        k = int(data.get("k", getattr(self.op_input.param, "k", -1)))
        k_group = int(data.get("k_group", getattr(self.op_input.param, "k_group", 1)))
        group_count = int(
            data.get("group_count", getattr(self.op_input.param, "group_count", 1))
        )
        group_select_mode = int(
            data.get(
                "group_select_mode", getattr(self.op_input.param, "group_select_mode", 0)
            )
        )
        renorm = int(data.get("renorm", getattr(self.op_input.param, "renorm", 0)))
        norm_type = int(data.get("norm_type", getattr(self.op_input.param, "norm_type", 0)))
        out_flag = bool(data.get("out_flag", getattr(self.op_input.param, "out_flag", False)))
        routed_scaling_factor = float(
            data.get(
                "routed_scaling_factor",
                getattr(self.op_input.param, "routed_scaling_factor", 1.0),
            )
        )
        eps = float(data.get("eps", getattr(self.op_input.param, "eps", 1e-20)))

        raw_bias_shape = data.get("bias_shape")
        has_bias = raw_bias_shape is not None or bool(data.get("add_bias", False))
        bias_shape = (
            [int(value) for value in raw_bias_shape]
            if raw_bias_shape is not None
            else ([x_shape[1]] if has_bias and len(x_shape) == 2 else None)
        )
        bias_dtype = self._dtype(data.get("bias_dtype", data["input_dtype"]))

        raw_input_ids_shape = data.get("input_ids_shape")
        raw_tid2eid_shape = data.get("tid2eid_shape")
        input_ids_shape = (
            [int(value) for value in raw_input_ids_shape]
            if raw_input_ids_shape is not None
            else None
        )
        tid2eid_shape = (
            [int(value) for value in raw_tid2eid_shape]
            if raw_tid2eid_shape is not None
            else None
        )
        input_ids_dtype = self._dtype(data.get("input_ids_dtype", "INT32"))
        tid2eid_dtype = self._dtype(data.get("tid2eid_dtype", "INT32"))

        rows = x_shape[0] if len(x_shape) == 2 else 0
        experts = x_shape[1] if len(x_shape) == 2 else 0
        y_shape = [int(value) for value in data.get("output_shape", [rows, k])]
        expert_idx_shape = [
            int(value) for value in data.get("expert_idx_shape", [rows, k])
        ]
        out_shape = [int(value) for value in data.get("out_shape", [rows, experts])]
        return _A5Case(
            x_shape=x_shape,
            bias_shape=bias_shape,
            input_ids_shape=input_ids_shape,
            tid2eid_shape=tid2eid_shape,
            y_shape=y_shape,
            expert_idx_shape=expert_idx_shape,
            out_shape=out_shape,
            x_dtype=x_dtype,
            bias_dtype=bias_dtype,
            input_ids_dtype=input_ids_dtype,
            tid2eid_dtype=tid2eid_dtype,
            y_dtype=self._dtype(data.get("output_dtype", data["input_dtype"])),
            expert_idx_dtype=self._dtype(data.get("expert_idx_dtype", "INT32")),
            out_dtype=self._dtype(data.get("out_dtype", "FP32")),
            k=k,
            k_group=k_group,
            group_count=group_count,
            group_select_mode=group_select_mode,
            renorm=renorm,
            norm_type=norm_type,
            out_flag=out_flag,
            routed_scaling_factor=routed_scaling_factor,
            eps=eps,
        )

    def _parse_formal_case(self) -> _A5Case:
        input_shapes = self.op_input.input_shapes or []
        input_dtypes = self.op_input.input_dtypes or []
        output_shapes = self.op_input.output_shapes or []
        output_dtypes = self.op_input.output_dtypes or []
        if len(input_shapes) not in (1, 2, 3, 4):
            raise ValueError(
                f"[EngOp.{self.op_name()}]: A5 inputs must be x, optional bias, "
                "or x/bias/inputIds/tid2eid"
            )
        if len(input_dtypes) != len(input_shapes):
            raise ValueError(f"[EngOp.{self.op_name()}]: input dtype count mismatch")
        if len(output_shapes) != 3 or len(output_dtypes) != 3:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: A5 outputs must be y, expert_idx, and out"
            )
        param = self.op_input.param
        return _A5Case(
            x_shape=[int(value) for value in input_shapes[0]],
            bias_shape=[int(value) for value in input_shapes[1]] if len(input_shapes) >= 2 else None,
            input_ids_shape=(
                [int(value) for value in input_shapes[2]] if len(input_shapes) >= 3 else None
            ),
            tid2eid_shape=(
                [int(value) for value in input_shapes[3]] if len(input_shapes) == 4 else None
            ),
            y_shape=[int(value) for value in output_shapes[0]],
            expert_idx_shape=[int(value) for value in output_shapes[1]],
            out_shape=[int(value) for value in output_shapes[2]],
            x_dtype=input_dtypes[0],
            bias_dtype=input_dtypes[1] if len(input_dtypes) >= 2 else input_dtypes[0],
            input_ids_dtype=input_dtypes[2] if len(input_dtypes) >= 3 else DType.INT32,
            tid2eid_dtype=input_dtypes[3] if len(input_dtypes) == 4 else DType.INT32,
            y_dtype=output_dtypes[0],
            expert_idx_dtype=output_dtypes[1],
            out_dtype=output_dtypes[2],
            k=int(getattr(param, "k", -1)),
            k_group=int(getattr(param, "k_group", 1)),
            group_count=int(getattr(param, "group_count", 1)),
            group_select_mode=int(getattr(param, "group_select_mode", 0)),
            renorm=int(getattr(param, "renorm", 0)),
            norm_type=int(getattr(param, "norm_type", 0)),
            out_flag=bool(getattr(param, "out_flag", False)),
            routed_scaling_factor=float(getattr(param, "routed_scaling_factor", 1.0)),
            eps=float(getattr(param, "eps", 1e-20)),
        )

    def _parse_case(self) -> _A5Case:
        return self._parse_dict_case() if self.op_input.input_dict else self._parse_formal_case()

    def _input_check(self) -> None:
        case = self._parse_case()
        arc_config = self._load_arc_config()
        if len(case.x_shape) != 2:
            raise ValueError(f"[EngOp.{self.op_name()}]: x rank must be 2")
        rows, experts = case.x_shape
        if rows <= 0:
            raise ValueError(f"[EngOp.{self.op_name()}]: row count must be positive")
        if not 1 <= experts <= 2048:
            raise ValueError(f"[EngOp.{self.op_name()}]: expert count must be in [1, 2048]")
        if case.x_dtype not in _SUPPORTED_X_DTYPES:
            raise ValueError(f"[EngOp.{self.op_name()}]: x dtype must be FP16, BF16, or FP32")
        if case.has_bias:
            if case.bias_shape != [experts]:
                raise ValueError(f"[EngOp.{self.op_name()}]: bias shape must be [{experts}]")
            if case.bias_dtype is not case.x_dtype:
                raise ValueError(f"[EngOp.{self.op_name()}]: bias dtype must match x")
        if case.hash_flag:
            if len(case.input_ids_shape) != 1 or case.input_ids_shape[0] != rows:
                raise ValueError(f"[EngOp.{self.op_name()}]: inputIds shape must be [{rows}]")
            if (
                len(case.tid2eid_shape) != 2
                or case.tid2eid_shape[0] <= 0
                or case.tid2eid_shape[1] != case.k
            ):
                raise ValueError(
                    f"[EngOp.{self.op_name()}]: tid2eid must have positive rows and dim[1] == k"
                )
            if case.input_ids_dtype not in _SUPPORTED_HASH_DTYPES:
                raise ValueError(f"[EngOp.{self.op_name()}]: inputIds dtype must be INT32 or INT64")
            if case.tid2eid_dtype not in _SUPPORTED_HASH_DTYPES:
                raise ValueError(f"[EngOp.{self.op_name()}]: tid2eid dtype must be INT32 or INT64")
        expected_topk = [rows, case.k]
        if case.y_shape != expected_topk:
            raise ValueError(f"[EngOp.{self.op_name()}]: y shape must be {expected_topk}")
        if case.expert_idx_shape != expected_topk:
            raise ValueError(f"[EngOp.{self.op_name()}]: expert_idx shape must be {expected_topk}")
        if case.out_shape != [rows, experts]:
            raise ValueError(f"[EngOp.{self.op_name()}]: out shape must be {[rows, experts]}")
        if case.y_dtype is not case.x_dtype:
            raise ValueError(f"[EngOp.{self.op_name()}]: y dtype must match x")
        if case.expert_idx_dtype is not DType.INT32:
            raise ValueError(f"[EngOp.{self.op_name()}]: expert_idx dtype must be INT32")
        if case.out_dtype is not DType.FP32:
            raise ValueError(f"[EngOp.{self.op_name()}]: out dtype must be FP32")

        if not arc_config.core_config.cv_bind:
            raise ValueError(f"[EngOp.{self.op_name()}]: A5 path requires CV binding")
        vec_capacity = self._effective_aiv_core_num(arc_config)
        if vec_capacity <= 0:
            raise ValueError(f"[EngOp.{self.op_name()}]: AIV core count must be positive")

        replay_moe_gating_topk_a5_tiling(
            row_count=rows,
            expert_count=experts,
            k=case.k,
            k_group=case.k_group,
            group_count=case.group_count,
            group_select_mode=case.group_select_mode,
            renorm=case.renorm,
            norm_type=case.norm_type,
            out_flag=case.out_flag,
            routed_scaling_factor=case.routed_scaling_factor,
            eps=case.eps,
            add_bias=case.has_bias,
            input_dtype=case.x_dtype.name,
            input_ids_dtype=case.input_ids_dtype.name if case.hash_flag else None,
            tid2eid_dtype=case.tid2eid_dtype.name if case.hash_flag else None,
            total_core_num=vec_capacity,
        )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        case = self._parse_case()
        rows, experts = case.x_shape
        arc_config = self._load_arc_config()
        tiling = replay_moe_gating_topk_a5_tiling(
            row_count=rows,
            expert_count=experts,
            k=case.k,
            k_group=case.k_group,
            group_count=case.group_count,
            group_select_mode=case.group_select_mode,
            renorm=case.renorm,
            norm_type=case.norm_type,
            out_flag=case.out_flag,
            routed_scaling_factor=case.routed_scaling_factor,
            eps=case.eps,
            add_bias=case.has_bias,
            input_dtype=case.x_dtype.name,
            input_ids_dtype=case.input_ids_dtype.name if case.hash_flag else None,
            tid2eid_dtype=case.tid2eid_dtype.name if case.hash_flag else None,
            total_core_num=self._effective_aiv_core_num(arc_config),
        )
        self._selected_dsl = moe_gating_topk_a5
        self._tiling_result = tiling
        dtype_kind = {DType.FP32: 0, DType.FP16: 1, DType.BF16: 2}[case.x_dtype]
        k_align = math.ceil(case.k / 64) * 64
        expert_align = tiling.groupCount * tiling.perGroupExpertCountAlign
        return {
            "ROW": rows,
            "EXPERT": experts,
            "K": case.k,
            "K_ALIGN": k_align,
            "EXPERT_ALIGN": expert_align,
            "NUM_CORES": tiling.needCoreNum,
            "PER_CORE_ROWS": tiling.perCoreRowCount,
            "K_GROUP": tiling.kGroup,
            "GROUP_COUNT": tiling.groupCount,
            "PER_GROUP_EXPERT": tiling.perGroupExpertCount,
            "PER_GROUP_EXPERT_ALIGN": tiling.perGroupExpertCountAlign,
            "GROUP_SELECT_MODE": tiling.groupSelectMode,
            "NORM_TYPE": tiling.normType,
            "NEED_NORM": tiling.needNorm,
            "BIAS_FLAG": tiling.addBias,
            "OUT_FLAG": tiling.outFlag,
            "HASH_FLAG": tiling.hashFlag,
            "HASH_TABLE_ROWS": case.tid2eid_shape[0] if case.hash_flag else 1,
            "DTYPE_KIND": dtype_kind,
            "TID_DTYPE_KIND": 2 if case.tid2eid_dtype is DType.INT64 else 1,
            "VMS_COUNT": tiling.vmsCount,
            "SMALL_K": int(case.k <= 64),
            "ROUTED_SCALING_FACTOR": tiling.routedScalingFactor,
            "EPSILON": tiling.eps,
            "VFSIM_OUT_DIR": _VFSIM_OUT_DIR,
            "dtype_x": case.x_dtype,
            "dtype_bias": case.bias_dtype,
            "dtype_input_ids": case.input_ids_dtype,
            "dtype_tid2eid": case.tid2eid_dtype,
            "dtype_y": case.y_dtype,
            "dtype_idx": case.expert_idx_dtype,
            "dtype_out": case.out_dtype,
        }

    @property
    def operator_dsl(self):
        return getattr(self, "_selected_dsl", None)
