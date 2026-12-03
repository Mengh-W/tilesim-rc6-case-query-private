#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.causal_conv1d.a2a3 import EngCausalConv1d
from ops.eng.fused_infer_attention.a2a3 import EngFusedInferAttention
from ops.eng.add_rms_norm.a5 import EngAddRmsNormA5
from ops.eng.add_rms_norm_bias.a2a3 import EngAddRmsNormBias
from ops.eng.ascend_quant_v2.a2a3 import EngAscendQuantV2
from ops.eng.clip_by_value_v2.a2a3 import EngClipByValueV2
from ops.eng.concat.a2a3 import EngConcat
from ops.eng.cumsum.a2a3 import EngCumSum
from ops.eng.dynamic_quant.a2a3 import EngDynamicQuant
from ops.eng.kv_rms_norm_rope_cache.a2a3 import EngKvRmsRopeCache
from ops.eng.layer_norm_v3.a2a3 import EngLayerNormV3
from ops.eng.moe_distribute_combine.a2a3 import EngMoeDistributeCombine
from ops.eng.moe_gating_topk.a2a3 import EngMoeGatingTopK
from ops.eng.moe_init_routing.a2a3 import EngMoeInitRouting
from ops.eng.rms_norm.a2a3 import EngRmsNorm


ARC_CONFIG = BuiltinHardwareTarget(ArchName.N910B1)


@dataclass(frozen=True)
class Case:
    name: str
    op_cls: type
    make_input: Callable[[], OperatorInput]


def _op_input(
    input_shapes,
    output_shapes,
    *,
    input_dtypes=None,
    output_dtypes=None,
    aic_core_num=1,
    aiv_core_num=2,
    input_dict=None,
) -> OperatorInput:
    return OperatorInput(
        target=BuiltinHardwareTarget(
            ARC_CONFIG.arch,
            aic_core_num=aic_core_num,
            aiv_core_num=aiv_core_num,
        ),
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        input_dtypes=input_dtypes,
        output_dtypes=output_dtypes,
        layout_format="ND",
        param=OperatorExtraParam(),
        input_dict=input_dict or {},
    )


def _cases() -> list[Case]:
    fp16 = DType.FP16
    fp32 = DType.FP32
    int32 = DType.INT32
    return [
        Case("clip_by_value_dsl", EngClipByValueV2, lambda: _op_input(
            [[8, 16], [8, 16], [8, 16]], [[8, 16]],
            input_dtypes=[fp16, fp16, fp16], output_dtypes=[fp16],
        )),
        Case("concat", EngConcat, lambda: _op_input(
            [[8, 8], [8, 16]], [[8, 24]],
            input_dtypes=[fp16, fp16], output_dtypes=[fp16],
        )),
        Case("cumsum", EngCumSum, lambda: _op_input([[8, 16]], [[8, 16]], input_dtypes=[fp16], output_dtypes=[fp16])),
        Case("dynamic_quant", EngDynamicQuant, lambda: _op_input(
            [[8, 16]], [[8, 1], [8, 16]], input_dtypes=[fp16], output_dtypes=[fp16, fp16],
        )),
        Case("moe_gating_topk", EngMoeGatingTopK, lambda: _op_input([[8, 16]], [[8, 16]], input_dtypes=[fp16], output_dtypes=[fp16])),
        Case("rms_norm", EngRmsNorm, lambda: _op_input(
            [[8, 16], [16], [1], [1], [1]], [[8, 16], [8, 1]],
            input_dtypes=[fp16, fp16, fp16, fp16, fp16], output_dtypes=[fp16, fp32],
        )),
        Case("layer_norm_v3", EngLayerNormV3, lambda: _op_input(
            [[8, 16], [16], [16], [1], [1], [1]], [[8, 16], [8, 1], [8, 1]],
            input_dtypes=[fp16, fp16, fp16, fp16, fp16, fp16], output_dtypes=[fp16, fp32, fp32],
        )),
        Case("add_rms_norm_bias", EngAddRmsNormBias, lambda: _op_input(
            [[8, 16], [8, 16], [16], [1], [16]], [[8, 16], [8, 1]],
            input_dtypes=[fp16, fp16, fp16, fp16, fp16], output_dtypes=[fp16, fp32],
        )),
        Case("add_rms_norm_a5", EngAddRmsNormA5, lambda: _op_input(
            [[8, 16], [8, 16], [16]], [[8, 16], [8, 1], [8, 16]],
            input_dtypes=[fp16, fp16, fp16], output_dtypes=[fp16, fp32, fp16],
        )),
        Case("kv_rms_norm_rope_cache", EngKvRmsRopeCache, lambda: _op_input(
            [[8, 16], [1], [16], [16, 16], [16, 16]], [[8, 16]],
            input_dtypes=[fp16, fp16, fp16, fp16, fp16], output_dtypes=[fp16],
        )),
        Case("moe_init_routing", EngMoeInitRouting, lambda: _op_input(
            [[8, 16], [8]], [[8, 16], [8], [4], [4]],
            input_dtypes=[fp16, int32], output_dtypes=[fp16, int32, int32, int32],
        )),
        Case("moe_distribute_combine_dsl", EngMoeDistributeCombine, lambda: _op_input(
            [[8, 16], [1], [8, 16]], [[8, 16]],
            input_dtypes=[fp16, fp16, fp16], output_dtypes=[fp16],
        )),
        Case("ascend_quant_dsl", EngAscendQuantV2, lambda: _op_input(
            [[8, 16], [16], [16]], [[8, 16]],
            input_dtypes=[fp16, fp32, fp32], output_dtypes=[fp16],
        )),
        Case("causal_conv1d", EngCausalConv1d, lambda: _op_input(
            [[2, 16, 32], [16, 16, 3]], [[2, 16, 32]],
            input_dtypes=[fp16, fp16], output_dtypes=[fp16], aic_core_num=1,
        )),
        Case("fused_infer_attention", EngFusedInferAttention, lambda: _op_input(
            [], [], input_dtypes=None, output_dtypes=None, aic_core_num=1, aiv_core_num=2,
            input_dict={"b": 1, "s1": 32, "s2": 32, "d1": 16, "d2": 16, "input_dtype": "FP16", "output_dtype": "FP16"},
        )),
    ]


def _run_dsl(case: Case):
    assert getattr(case.op_cls, "operator_dsl", None) is not None, f"{case.name} missing operator_dsl"
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = case.op_cls(case.make_input()).run()
    deprecated = [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert not deprecated, f"{case.name} fell back to legacy DSL"
    assert result.latency > 0, f"{case.name} latency must be positive"
    return result


def main() -> int:
    rows: list[tuple[str, float, dict, str]] = []
    for case in _cases():
        dsl_result = _run_dsl(case)
        note = "dsl"
        rows.append((case.name, dsl_result.latency, dsl_result.tuning_result["event_summary"]["op_counts"], note))

    for name, latency, op_counts, note in rows:
        print(f"{name:28s} latency={latency:.6f}us note={note} ops={op_counts}")
    print(f"PASS: {len(rows)} engineering DSL operators run on DSL/EventEval")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
