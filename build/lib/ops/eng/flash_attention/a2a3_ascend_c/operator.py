# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Engineering wrapper for the AscendC FlashAttentionScore (arch22 s1s2_bn2gs1).

Derived from the ``flash_attention_score`` AscendC host tiling + arch22 kernel. Covers ONLY the
reachable anchor branch ``s1s2_bn2gs1`` (host priority 96). Shapes that route to
higher-priority templates (``s1s2_bn2gs1_sab`` priority 95: D%16!=0, D==96,
128<D<196; ``s1_bn2gs1`` 97: S2<=1024; TND/var-len 94; empty 90) are rejected.

Resource model (``flash_attention_score_s1s2_bn2gs1.h:378-382``): 1 AIC + 2 AIV per
CV group; each AIV handles a complete logical q-block. Dense L1 reuse
pairs alternating query blocks within a head and a contiguous CV span.
"""
from __future__ import annotations

import math
from typing import Any

from core.arch.loader import load_arc_config
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.backend.planning.core_mapping import CoreBinding, MappingContext
from core.common.backend_config import EvalConfig, ResolvedBackend
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.flash_attention.a2a3_ascend_c.dsl import flash_attention_ascend_c

DEFAULT_KV_TILE = 1024   # s2BasicBlock(128) * nRatio(8)
S2_THRESHOLD = 1024      # s1s2_bn2gs1 IsCapable: S2 > 1024
SOFTMAX_REDUCE_DIM = 8   # arch22 softmaxReduceSize (softmaxMax/Sum last dim)
# arch22 FA input dtypes this model actually implements (cube accum -> FP32).
_SUPPORTED_DTYPES = {DType.FP16, DType.BF16}
_DEVICE_AIV_NUM_CACHE: dict[str, int] = {}


@op_registry.register(OpType.FlashAttentionAscendC, BackendType.ENG)
class EngFlashAttentionAscendC(EngineeringOperator):
    """FlashAttentionScore (arch22 s1s2_bn2gs1) engineering model."""

    operator_dsl = flash_attention_ascend_c
    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.ASCEND_C_API,
        # Every modeled instruction must resolve in the API suite. A missing
        # handler is a coverage error, not an implicit plain COPY estimate.
        fallback_suite=None,
    )
    def _set_eval_config(self) -> EvalConfig:
        eval_config = super()._set_eval_config()
        # Workspace residency remains a bandwidth-model assumption. The old
        # role-based L2 override matched no roles in this DSL and had no effect.
        eval_config.enable_vector_chain_model = True
        return eval_config

    # ---- host tiling rule (arch22 s1BasicBlock) ----
    def _device_aiv_num(self) -> int:
        # device AIV count from the arc config (NOT the launch aiv_core_num).
        cached = getattr(self, "_cached_device_aiv_num", None)
        if cached is not None:
            return cached
        cache_key = str(self.op_input.hardware.config_path)
        cached = _DEVICE_AIV_NUM_CACHE.get(cache_key)
        if cached is not None:
            self._cached_device_aiv_num = cached
            return cached
        try:
            value = int(load_arc_config(self.op_input.target).core_config.vec_core_num)
        except Exception:
            value = 40
        _DEVICE_AIV_NUM_CACHE[cache_key] = value
        self._cached_device_aiv_num = value
        return value

    def _host_block_m(self, b: int, n: int, s1: int) -> int:
        # tiling_general.cpp:3255-3266: default 64; upgrade to 128 if
        # B*N1*G*ceil(S1/64) > aivNum. G=1 here.
        return 128 if b * n * math.ceil(s1 / 64) > self._device_aiv_num() else 64

    def _enable_l1_reuse(self, shape: dict[str, Any]) -> bool:
        # SetEnableL1Reuse(): the supported dense D<=128 branch. BNSD/D64
        # has an earlier exclusion for irregular S2, even without a mask.
        layout = str((self.op_input.input_dict or {}).get(
            "layout", self.op_input.layout_format or "BSND")).upper()
        return not (layout == "BNSD" and shape["d"] == 64
                    and shape["s2"] % 256 != 0 and shape["s2"] not in (4032, 42192))

    @property
    def tiling_summary(self) -> dict[str, Any]:
        s = self._shape_values()
        q_tiles = _ceildiv(s["s1"], s["block_m"])
        total_q = s["b"] * s["n"] * q_tiles
        dev_aiv = self._device_aiv_num()
        requested_aiv = max(1, min(total_q, dev_aiv))
        split_factor = max(1, _ceildiv(total_q, requested_aiv))
        reuse = self._enable_l1_reuse(s)
        active_aic = _ceildiv(total_q, split_factor * 2)
        active_aiv = _ceildiv(total_q, split_factor)
        if reuse:
            # Count lanes with real payload; a fake pair only exchanges control.
            active_aiv = active_aic
            for group in range(active_aic):
                first = group * split_factor * 2
                end = min(first + split_factor * 2, total_q)
                head_end = min((first // q_tiles + 1) * q_tiles, end)
                if head_end - first >= 2 or (q_tiles >= 2 and end - head_end >= 2):
                    active_aiv += 1
        return {
            "block_m": s["block_m"], "block_m_source": s["block_m_source"],
            "kv_tile": s["kv_tile"], "n_ratio": s["kv_tile"] // 128,
            "q_tiles": q_tiles, "kv_tiles": _ceildiv(s["s2"], s["kv_tile"]),
            "total_q_blocks": total_q, "device_aiv": dev_aiv,
            "split_factor": split_factor * (2 if reuse else 1), "enable_l1_reuse": reuse, "active_aiv": active_aiv,
            "active_aic": active_aic,
            "launch_aiv": requested_aiv, "launch_aic": _ceildiv(requested_aiv, 2),
        }

    # Process(): L1 reuse doubles splitFactorSize and assigns its contiguous
    # span to a CV group; lanes alternate, restarting at each head boundary.
    @property
    def core_mapping(self):
        shape = self._shape_values()
        q_tiles = _ceildiv(shape["s1"], shape["block_m"])
        heads = shape["n"]
        total_q_blocks = shape["b"] * heads * q_tiles
        reuse = self._enable_l1_reuse(shape)

        def fa_bn2gs1_mapping(ctx: MappingContext) -> CoreBinding:
            if len(ctx.index) < 3:
                return CoreBinding()
            b, n, qb = int(ctx.index[0]), int(ctx.index[1]), int(ctx.index[2])
            logical_id = (b * heads + n) * q_tiles + qb
            total_aiv = max(1, ctx.cv_group_num * ctx.aiv_lanes_per_group)
            requested_aiv = max(1, min(total_q_blocks, total_aiv))
            split_factor = max(1, _ceildiv(total_q_blocks, requested_aiv))
            span = split_factor * max(1, ctx.aiv_lanes_per_group)
            cv_group = logical_id // span
            # Process(): each CV group owns splitFactorSize query blocks;
            # lane assignment restarts at each head or CV-group boundary.
            first = max(cv_group * span, (b * heads + n) * q_tiles)
            if ctx.core_type == "AIV":
                lane = ((logical_id - first) % max(1, ctx.aiv_lanes_per_group) if reuse
                        else (logical_id % span) // split_factor)
                return CoreBinding(cv_group=cv_group, lane=lane)
            return CoreBinding(cv_group=cv_group)

        fa_bn2gs1_mapping.__name__ = "fa_bn2gs1_cv_mapping"
        return fa_bn2gs1_mapping

    # ---- input validation ----
    def _input_check(self):
        if self.op_input.input_dict:
            d = self.op_input.input_dict
            if not {"b", "s1", "s2", "n", "d", "dtype"}.issubset(d):
                raise ValueError("input_dict must contain b/s1/s2/n/d/dtype")
            self._validate_branch(self._shape_values())
            return
        ish = self.op_input.input_shapes
        if len(ish) != 3:
            raise ValueError("inputs len must be 3 (Q,K,V)")
        osh = self.op_input.output_shapes
        if osh is not None and len(osh) not in (0, 1):
            raise ValueError("outputs len must be 0 or 1 (attentionOut)")
        if any(len(s) != 4 for s in ish):
            raise ValueError("Q/K/V must be rank-4 (BSND/BNSD)")
        if (self.op_input.layout_format or "BSND").upper() not in {"BSND", "BNSD"}:
            raise ValueError("formal input only supports BSND/BNSD")
        # batch + K/V consistency
        if ish[1] != ish[2]:
            raise ValueError("K and V shapes must match ([B,S2,N,D])")
        if ish[0][0] != ish[1][0]:
            raise ValueError("Q/K/V batch must match")
        # G=1: query N must equal kv N (no GQA)
        layout = (self.op_input.layout_format or "BSND").upper()
        qn = ish[0][2] if layout == "BSND" else ish[0][1]
        kn = ish[1][2] if layout == "BSND" else ish[1][1]
        if qn != kn:
            raise ValueError("GQA (query N != kv N) not supported; this model is G=1")
        self._validate_branch(self._shape_values())

    def _validate_branch(self, shape: dict[str, Any]):
        dtype = shape["dtype"]
        if dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"dtype {dtype} not supported (model implements FP16/BF16)")
        b, n, s1, s2, d = shape["b"], shape["n"], shape["s1"], shape["s2"], shape["d"]
        if min(b, n, s1, s2, d) <= 0:
            raise ValueError(f"all dims must be positive (got b={b} n={n} s1={s1} s2={s2} d={d})")
        if s2 <= S2_THRESHOLD:
            raise ValueError(f"S2={s2}<=1024 selects s1_bn2gs1 (deferred); need S2>1024")
        # s1s2_bn2gs1_sab (priority 95) triggers -> reject so we don't model the wrong kernel.
        if d % 16 != 0:
            raise ValueError(f"D={d} (not %16) routes to s1s2_bn2gs1_sab (deferred)")
        if d == 96:
            raise ValueError("D==96 routes to s1s2_bn2gs1_sab (deferred)")
        if 128 < d < 196:
            raise ValueError(f"D={d} in (128,196) routes to s1s2_bn2gs1_sab (deferred)")
        if d > 192:
            raise ValueError(f"D={d} > 192 not supported by this model")
        if (d != 64 and s2 % 64) or (d == 64 and s2 % 16):
            raise ValueError("S2 requires alignment 64 for D!=64 (otherwise BMM1 NZ), or 16 for D=64; NZ/padded tails are deferred")
        # nRatio special ranges (would change KV_TILE!=1024) -> defer.
        if 1024 < s2 <= 1040:
            raise ValueError(f"S2={s2} in (1024,1040] triggers nRatio=5 (deferred)")
        if 2049 <= s2 <= 2304 and d == 64:
            raise ValueError(f"S2={s2},D=64 triggers nRatio=6 (deferred)")
        if shape["block_m"] not in (64, 128):
            raise ValueError(f"block_m must be 64 or 128, got {shape['block_m']}")

    # ---- dynamic symbols ----
    def _dynamic_shape_assign(self) -> dict[str, Any]:
        s = self._shape_values()
        c_type = s["dtype"]
        v_type = DType.FP32 if c_type in (DType.FP16, DType.BF16) else c_type
        dd = s["d"]
        # bmm1 SetFixSplit(baseM, BMM1_BASE_N, D) when 64 < D <= 128 (source line ~3367).
        # D=64 fallback: IsSpecialShape -> SetFixSplit(128, 256, 64) -> baseN=256.
        bmm1_base_n = 128 if (64 < dd <= 128) else 256
        # bmm2 split is still under accuracy investigation. Keep the current default
        # (128) but allow explicit diagnostic overrides from input_dict/tuning_candidates.
        bmm2_base_k = int(s.get("bmm2_base_k", 128))
        # §115: vec1S1BaseSize = min(1024 / s2AlignedSize * 8, s1RealSize).
        # For typical KV_TILE=1024: vec1_s1_block = 8.
        kv = s["kv_tile"]
        vec1_s1_block = min(1024 // kv * 8, s["block_m"]) if kv > 0 else s["block_m"]
        # §115.6: vec2S1BaseSize = 1024 / align16(D) * 8 if D>64 else s1RealSize.
        vec2_s1_block = min(1024 // dd * 8, s["block_m"]) if dd > 64 else s["block_m"]
        layout = str((self.op_input.input_dict or {}).get(
            "layout", self.op_input.layout_format or "BSND")).upper()
        backend = ResolvedBackend(self.op_input.hardware, self.costmodel_selection, self._set_eval_config())
        total_q = s["b"] * s["n"] * _ceildiv(s["s1"], s["block_m"])
        lanes = backend.aiv_lanes_per_group
        split_factor = _ceildiv(total_q, min(total_q, backend.cv_group_num * lanes))
        return {
            "GM_ROW_STRIDE": s["n"] * dd if layout == "BSND" else dd,
            "GM_Q_HEAD_STRIDE": dd if layout == "BSND" else s["s1"] * dd,
            "GM_KV_HEAD_STRIDE": dd if layout == "BSND" else s["s2"] * dd,
            "B": s["b"], "S1": s["s1"], "S2": s["s2"], "N": s["n"], "D": dd,
            "C_TYPE": c_type, "V_TYPE": v_type,
            "CAST_MODE": "CAST_ROUND",
            "BLOCK_M": s["block_m"], "KV_TILE": kv,
            "PIPE_CAP": s["pipe_cap"], "SCALE": (1.0 / dd) ** 0.5,
            "SM_DIM": SOFTMAX_REDUCE_DIM,
            "BMM1_BASE_N": bmm1_base_n, "BMM2_BASE_K": bmm2_base_k,
            "CORE_SPAN": split_factor * lanes,
            "L1_REUSE": self._enable_l1_reuse(s),
            "VEC1_S1_BLOCK": vec1_s1_block, "VEC2_S1_BLOCK": vec2_s1_block,
        }

    def _shape_values(self) -> dict[str, Any]:
        d = self.op_input.input_dict or {}
        if d:
            b = int(d["b"]); n = int(d.get("n", 1))
            s1 = int(d.get("s1", d.get("s", 0)))
            s2 = int(d.get("s2", d.get("s2Size", 0)))
            dd = int(d.get("d", d.get("d1", 0)))
            dtype = _dtype(d["dtype"])
            host_bm = self._host_block_m(b, n, s1)
            block_m = int(d.get("block_m", host_bm))  # explicit override only for debug
            src = "explicit" if "block_m" in d else "host_rule"
            return {"b": b, "n": n, "s1": s1, "s2": s2, "d": dd, "dtype": dtype,
                    "block_m": block_m, "block_m_source": src,
                    "kv_tile": int(d.get("kv_tile", DEFAULT_KV_TILE)),
                    "pipe_cap": int(d.get("pipe_cap", 2)),
                    "bmm2_base_k": int(d.get("bmm2_base_k", 128))}

        q = self.op_input.input_shapes[0]
        layout = (self.op_input.layout_format or "BSND").upper()
        if layout == "BNSD":
            b, n, s1, dd = q; s2 = self.op_input.input_shapes[1][2]
        else:
            b, s1, n, dd = q; s2 = self.op_input.input_shapes[1][1]
        dtype = self.op_input.input_dtypes[0]
        cand = (self.op_input.param.tuning_candidates or [{}])[0]
        nrm = {str(k).lower(): v for k, v in cand.items()}
        host_bm = self._host_block_m(b, n, s1)
        block_m = int(nrm.get("block_m", host_bm))
        src = "explicit" if "block_m" in nrm else "host_rule"
        return {"b": b, "n": n, "s1": s1, "s2": s2, "d": dd, "dtype": dtype,
                "block_m": block_m, "block_m_source": src,
                "kv_tile": int(nrm.get("kv_tile", DEFAULT_KV_TILE)),
                "pipe_cap": int(nrm.get("pipe_cap", 2)),
                "bmm2_base_k": int(nrm.get("bmm2_base_k", 128))}


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _dtype(value: Any) -> DType:
    if isinstance(value, DType):
        return value
    return DType.from_str(str(value).upper())
