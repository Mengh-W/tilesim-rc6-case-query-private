# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Engineering wrapper for Ascend 950 KvQuantSparseAttnSharedkv."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Any

from core.arch.loader import load_arc_config
from core.backend.planning.core_mapping import CoreBinding, MappingContext
from core.backend.planning.policies import WavefrontPolicy
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.kv_quant_sparse_attn_sharedkv.a5.dsl import kv_quant_sparse_attn_sharedkv
from ops.eng.kv_quant_sparse_attn_sharedkv.a5.tiling import (
    KV_PACKED_DIM,
    Q_HEAD_DIM,
    S1_BASE,
    S2_BASE,
    KvQuantSparseAttnSharedkvTiling,
    replay_a5_tiling,
)


@dataclass
class KvQuantSparseAttnSharedkvExtraParam(OperatorExtraParam):
    layout_q: str = "BSND"
    layout_kv: str = "PA_ND"
    kv_quant_mode: int = 1
    tile_size: int = 64
    rope_head_dim: int = 64
    softmax_scale: float = 0.04419417
    cmp_ratio: int = 1
    ori_mask_mode: int = 4
    cmp_mask_mode: int = 3
    ori_win_left: int = 127
    ori_win_right: int = 0
    return_softmax_lse: bool = False
    actual_q_lengths: list[int] | None = None
    actual_kv_lengths: list[int] | None = None
    ori_selected_tokens: int | None = None
    cmp_selected_tokens: int | None = None
    model_notes: list[str] = field(default_factory=list)


@op_registry.register(OpType.KvQuantSparseAttnSharedkv, BackendType.ENG)
class EngKvQuantSparseAttnSharedkv(EngineeringOperator):
    """Source-grounded structural model for all host-reachable template modes."""

    operator_dsl = kv_quant_sparse_attn_sharedkv
    extra_param_class = KvQuantSparseAttnSharedkvExtraParam
    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.ASCEND_C_API,
        fallback_suite=CostModelSuite.DEFAULT,
    )

    @property
    def scheduling_policy(self) -> WavefrontPolicy:
        # The source consumes the SWA tile before compressed/sparse tiles and
        # advances online-softmax state in token order.  A task-name-first
        # schedule can fill the bounded pipes with later tokens before token 0
        # exists, leaving no runnable task.  Keep each query as one wavefront
        # and prefer its source pipeline stages in execution order.
        return WavefrontPolicy(task_priority={
            "kvqsa_dequant_ori": 0,
            "kvqsa_dequant_cmp": 1,
            "kvqsa_load_qk": 1,
            "kvqsa_bmm1": 2,
            "kvqsa_vec1_first": 3,
            "kvqsa_vec1_update": 4,
            "kvqsa_bmm2": 5,
            "kvqsa_vec2_single": 6,
            "kvqsa_vec2_first": 6,
            "kvqsa_vec2_middle": 7,
            "kvqsa_vec2_last": 8,
        })

    @property
    def tiling(self) -> KvQuantSparseAttnSharedkvTiling:
        shape = self._shape_values()
        arc = load_arc_config(self.op_input.target)
        cube_cores = int(self.op_input.aic_core_num or arc.core_config.cube_core_num)
        return replay_a5_tiling(
            query_items=shape["q_items"],
            query_heads=shape["n1"],
            ori_tokens=shape["ori_selected_tokens"],
            cmp_tokens=shape["cmp_selected_tokens"],
            has_cmp=shape["has_cmp"],
            has_sparse=shape["has_sparse"],
            sparse_count=shape["sparse_count"],
            cmp_max_blocks=shape["cmp_max_blocks"],
            cmp_block_size=shape["cmp_block_size"],
            cube_core_num=cube_cores,
        )

    @property
    def core_mapping(self):
        tiling = self.tiling

        def kvqsa_mapping(ctx: MappingContext) -> CoreBinding:
            index = dict(zip(ctx.index_names, ctx.index))
            q = int(index.get("q", index.get("qg", 0)))
            gp = int(index.get("gp", 0))
            # Keep Split-G peers on a fixed AIC pair, including when an odd
            # core override leaves one unpaired AIC unused.
            workspace_groups = ctx.cv_group_num // tiling.g_parts
            cv_group = (q % workspace_groups) * tiling.g_parts + gp
            if ctx.core_type == "AIV":
                return CoreBinding(
                    cv_group=cv_group,
                    lane=int(index.get("lane", 0)) % max(1, ctx.aiv_lanes_per_group),
                )
            return CoreBinding(cv_group=cv_group)

        kvqsa_mapping.__name__ = "kv_quant_sparse_attn_sharedkv_metadata_envelope"
        return kvqsa_mapping

    def _input_check(self):
        shape = self._shape_values()
        if shape["layout_q"] not in {"BSND", "TND"}:
            raise ValueError("layout_q must be BSND or TND")
        if shape["layout_kv"] != "PA_ND":
            raise ValueError("layout_kv must be PA_ND")
        if shape["q_dtype"] is not DType.BF16:
            raise ValueError("q and attention_out must be BF16")
        if shape["kv_dtype"] is not DType.FP8:
            raise ValueError("ori_kv/cmp_kv must use FLOAT8_E4M3FN or HIFLOAT8 storage")
        if shape["n1"] not in {64, 128} or shape["n2"] != 1:
            raise ValueError("N1 must be 64 or 128 and N2 must be 1")
        if shape["q_head_dim"] != Q_HEAD_DIM or shape["kv_packed_dim"] != KV_PACKED_DIM:
            raise ValueError("q D must be 512 and packed KV D must be 640")
        if shape["kv_quant_mode"] not in {1, 10}:
            raise ValueError("kv_quant_mode must be 1 (FP8) or 10 (HIFLOAT8)")
        if shape["kv_quant_mode"] == 1 and shape["tile_size"] != 64:
            raise ValueError("FP8 per-tile quantization requires tile_size=64")
        if shape["rope_head_dim"] != 64:
            raise ValueError("rope_head_dim must be 64")
        if shape["ori_mask_mode"] != 4 or shape["cmp_mask_mode"] != 3:
            raise ValueError("ori_mask_mode=4 and cmp_mask_mode=3 are required")
        if shape["ori_win_left"] != 127 or shape["ori_win_right"] != 0:
            raise ValueError("only the 127-left/0-right sliding window is reachable")
        if shape["cmp_ratio"] not in ({1, 4, 128} if not shape["has_cmp"] else {4, 128}):
            raise ValueError("cmp_ratio is invalid for the selected SWA/CFA/SCFA mode")
        if shape["return_softmax_lse"]:
            raise ValueError("return_softmax_lse=true is not supported by the current kernel")
        if not shape["has_ori"] or not shape["has_sinks"] or not shape["has_metadata"]:
            raise ValueError("ori_kv, sinks and metadata are required by the reachable host path")
        if shape["has_sparse"] and not shape["has_cmp"]:
            raise ValueError("cmp_sparse_indices requires cmp_kv")
        if shape["has_cmp"] and shape["cmp_block_size"] <= 0:
            raise ValueError("cmp_kv requires a valid paged block size")
        for block_size in (shape["ori_block_size"], shape["cmp_block_size"] if shape["has_cmp"] else 16):
            if block_size < 16 or block_size > 1024 or block_size % 16:
                raise ValueError("KV block sizes must be multiples of 16 in [16, 1024]")
        if shape["q_items"] <= 0 or shape["b"] <= 0:
            raise ValueError("query work must be non-empty")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        return {
            "Q_ITEMS": shape["q_items"],
            "N1": shape["n1"],
            "G_PARTS": tiling.g_parts,
            "G_TILE": tiling.g_tile,
            "D_Q": Q_HEAD_DIM,
            "D_PACK": KV_PACKED_DIM,
            "D_KV": Q_HEAD_DIM,
            "ORI_BLOCK_NUM": max(1, shape["ori_block_num"]),
            "ORI_BLOCK_SIZE": max(16, shape["ori_block_size"]),
            "CMP_BLOCK_NUM": max(1, shape["cmp_block_num"]),
            "CMP_BLOCK_SIZE": max(16, shape["cmp_block_size"]),
            "ORI_MAX_BLOCKS": max(1, shape["ori_max_blocks"]),
            "CMP_MAX_BLOCKS": max(1, shape["cmp_max_blocks"]),
            "SPARSE_COUNT": max(1, shape["sparse_count"]),
            "ORI_TOKENS": max(1, tiling.ori_tokens),
            "CMP_TOKENS": max(1, tiling.cmp_tokens),
            "ORI_TILES": tiling.ori_tiles,
            "CMP_TILES": tiling.cmp_tiles,
            "TOTAL_TILES": max(1, tiling.total_tiles),
            "HAS_CMP": int(shape["has_cmp"]),
            "HAS_SPARSE": int(shape["has_sparse"]),
            "SPLIT_G": int(tiling.split_g),
            "IS_VECTOR_ADDR": int(tiling.vectorized_sparse_address),
            "SINGLE_TILE": int(tiling.total_tiles == 1),
            "MULTI_TILE": int(tiling.total_tiles > 1),
            "MIDDLE_TILES": max(0, tiling.total_tiles - 2),
            "S1_BASE": S1_BASE,
            "S2_BASE": S2_BASE,
            "SM_SCALE": shape["softmax_scale"],
            "KV_TYPE": "int8",  # Byte storage proxy; public FP8/HiFloat8 contract is checked above.
            "CV_GROUPS": self.op_input.aic_core_num,
        }

    def branch_summary(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        arc = load_arc_config(self.op_input.target)
        return {
            "branch_id": (
                f"{tiling.template_mode.lower()}_{shape['layout_q'].lower()}_"
                f"{'splitg' if tiling.split_g else 'nosplit'}_"
                f"{'hif8' if shape['kv_quant_mode'] == 10 else 'fp8'}"
            ),
            "arch": arc.spec_name,
            "template_mode": tiling.template_mode,
            "split_g": tiling.split_g,
            "vectorized_sparse_address": tiling.vectorized_sparse_address,
            "query_groups": tiling.query_groups,
            "selected_tokens": {"ori": tiling.ori_tokens, "cmp": tiling.cmp_tokens},
            "tile_counts": {"ori": tiling.ori_tiles, "cmp": tiling.cmp_tiles},
            "launch_cv_groups": tiling.launch_cv_groups,
            "active_cv_groups": tiling.active_cv_groups,
            "workspace_payload_bytes": tiling.workspace_payload_bytes,
            "metadata_model": "shape-visible total work with round-robin placement",
        }

    def _shape_values(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            return _from_dict(self.op_input.input_dict)
        return _from_formal(self.op_input)


def _from_dict(data: dict[str, Any]) -> dict[str, Any]:
    layout_q = str(data.get("layout_q", "BSND")).upper()
    layout_kv = str(data.get("layout_kv", "PA_ND")).upper()
    b = int(data.get("b", 1))
    n1 = int(data.get("n1", 64))
    if layout_q == "BSND":
        s1 = int(data.get("s1", 1))
        q_items = sum(_lengths(data.get("actual_q_lengths"), b, s1))
    else:
        q_items = int(data.get("t1", data.get("s1", 1)))
    actual_kv = _lengths(data.get("actual_kv_lengths", data.get("seqused_kv")), b, int(data.get("s2", 128)))
    max_kv = max(actual_kv)
    has_ori = bool(data.get("has_ori", True))
    has_cmp = bool(data.get("has_cmp", False))
    has_sparse = bool(data.get("has_sparse", False))
    cmp_ratio = int(data.get("cmp_ratio", 4 if has_cmp else 1))
    sparse_count = int(data.get("sparse_count", data.get("k", 512 if has_sparse else 1)))
    ori_tokens = int(data.get("ori_selected_tokens", min(max_kv, 128) if has_ori else 0))
    cmp_default = min(sparse_count, _ceildiv(max_kv, cmp_ratio)) if has_sparse else _ceildiv(max_kv, cmp_ratio)
    cmp_tokens = int(data.get("cmp_selected_tokens", cmp_default if has_cmp else 0))
    ori_block_size = int(data.get("ori_block_size", 128))
    cmp_block_size = int(data.get("cmp_block_size", 128 if has_cmp else 16))
    ori_block_num = int(data.get("ori_block_num", _ceildiv(max(1, max_kv), ori_block_size)))
    cmp_block_num = int(data.get("cmp_block_num", _ceildiv(max(1, cmp_tokens), cmp_block_size)))
    return {
        "layout_q": layout_q,
        "layout_kv": layout_kv,
        "b": b,
        "q_items": q_items,
        "n1": n1,
        "n2": int(data.get("n2", 1)),
        "q_head_dim": int(data.get("d", Q_HEAD_DIM)),
        "kv_packed_dim": int(data.get("kv_d", KV_PACKED_DIM)),
        "q_dtype": _dtype(data.get("q_dtype", "BF16")),
        "kv_dtype": _dtype(data.get("kv_dtype", "FP8")),
        "kv_quant_mode": int(data.get("kv_quant_mode", 1)),
        "tile_size": int(data.get("tile_size", 64)),
        "rope_head_dim": int(data.get("rope_head_dim", 64)),
        "softmax_scale": float(data.get("softmax_scale", 0.04419417)),
        "cmp_ratio": cmp_ratio,
        "ori_mask_mode": int(data.get("ori_mask_mode", 4)),
        "cmp_mask_mode": int(data.get("cmp_mask_mode", 3)),
        "ori_win_left": int(data.get("ori_win_left", 127)),
        "ori_win_right": int(data.get("ori_win_right", 0)),
        "return_softmax_lse": bool(data.get("return_softmax_lse", False)),
        "has_ori": has_ori,
        "has_cmp": has_cmp,
        "has_sparse": has_sparse,
        "has_sinks": bool(data.get("has_sinks", True)),
        "has_metadata": bool(data.get("has_metadata", True)),
        "ori_block_num": ori_block_num,
        "ori_block_size": ori_block_size,
        "ori_max_blocks": int(data.get("ori_max_blocks", ori_block_num)),
        "cmp_block_num": cmp_block_num,
        "cmp_block_size": cmp_block_size,
        "cmp_max_blocks": int(data.get("cmp_max_blocks", cmp_block_num)),
        "sparse_count": sparse_count,
        "ori_selected_tokens": ori_tokens,
        "cmp_selected_tokens": cmp_tokens,
    }


def _from_formal(op_input) -> dict[str, Any]:
    shapes = op_input.input_shapes or []
    dtypes = op_input.input_dtypes or []
    outputs = op_input.output_shapes or []
    if len(shapes) != 14 or len(dtypes) != 14 or len(outputs) != 2:
        raise ValueError("formal KvQuantSparseAttnSharedkv metadata requires 14 inputs and 2 outputs")
    attrs = {str(k).lower(): v for k, v in ((op_input.param.tuning_candidates or [{}])[0]).items()}
    q = shapes[0]
    layout_q = str(attrs.get("layout_q", "BSND")).upper()
    if layout_q == "BSND":
        if len(q) != 4:
            raise ValueError("BSND q must be rank 4")
        b, s1, n1, d = q
        q_items = b * s1
    else:
        if len(q) != 3:
            raise ValueError("TND q must be rank 3")
        q_items, n1, d = q
        b = max(1, shapes[7][0] - 1) if _present(shapes[7]) else 1
    ori = shapes[1]
    cmp = shapes[2]
    sparse = shapes[4]
    if not _present(ori) or len(ori) != 4:
        raise ValueError("ori_kv must be a present rank-4 PA_ND tensor")
    ori_block_num, ori_block_size, n2, kv_d = ori
    has_cmp = _present(cmp)
    has_sparse = _present(sparse)
    sparse_count = sparse[-1] if has_sparse else 1
    default_kv = shapes[11][0] if _present(shapes[11]) else ori_block_num * ori_block_size
    actual_kv = int(attrs.get("actual_kv_length", default_kv))
    data = {
        "layout_q": layout_q,
        "layout_kv": attrs.get("layout_kv", "PA_ND"),
        "b": b,
        "s1": q_items // b if layout_q == "BSND" else q_items,
        "t1": q_items,
        "n1": n1,
        "n2": n2,
        "d": d,
        "kv_d": kv_d,
        "q_dtype": dtypes[0],
        "kv_dtype": dtypes[1],
        "has_ori": True,
        "has_cmp": has_cmp,
        "has_sparse": has_sparse,
        "has_sinks": _present(shapes[12]),
        "has_metadata": _present(shapes[13]),
        "ori_block_num": ori_block_num,
        "ori_block_size": ori_block_size,
        "ori_max_blocks": shapes[5][1] if _present(shapes[5]) else ori_block_num,
        "cmp_block_num": cmp[0] if has_cmp else 1,
        "cmp_block_size": cmp[1] if has_cmp else 16,
        "cmp_max_blocks": shapes[6][1] if _present(shapes[6]) else 1,
        "sparse_count": sparse_count,
        "actual_kv_lengths": [actual_kv] * b,
        **attrs,
    }
    result = _from_dict(data)
    if outputs[0] != q:
        raise ValueError("attention_out shape must equal q shape")
    return result


def _present(shape: list[int]) -> bool:
    return bool(shape) and prod(shape) > 0


def _lengths(value: Any, batch: int, default: int) -> list[int]:
    if value is None:
        return [default] * batch
    if isinstance(value, int):
        return [int(value)] * batch
    result = [int(item) for item in value]
    if len(result) != batch or any(item < 0 for item in result):
        raise ValueError(f"sequence lengths must contain {batch} non-negative values")
    return result


def _dtype(value: Any) -> DType:
    if isinstance(value, DType):
        return value
    text = str(value).upper()
    # TileSim has one 8-bit float storage dtype; kv_quant_mode distinguishes
    # FLOAT8_E4M3FN from HIFLOAT8 in this operator's kernel specialization.
    return DType.FP8 if text in {"HIFLOAT8", "HF8"} else DType.from_str(text)


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor
