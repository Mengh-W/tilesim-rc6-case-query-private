# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""算子类 .run() 调用：输入转换、显式 tiling、归一化、AscendC 混合流水。"""
from __future__ import annotations

import tilesim as ts
from ops.eng.add.a2a3 import EngAdd
from ops.eng.flash_attention.a2a3_ascend_c import EngFlashAttentionAscendC
from ops.eng.layer_norm_v4.a2a3_ascend_c import EngLayerNormV4AscendC
from ops.eng.matmul_l0.a2a3 import EngMatmulL0
from ops.eng.rms_norm.a2a3 import EngRmsNorm
from ops.eng.softmax.a2a3 import EngSoftmax

from .common import output_options, parse_args, summarize, target, write_results


def run(output_dir):
    results = {}
    # op_input_convert 接收 dtype 字符串；直接构造 shapes/dtypes 输入时需要 DType。
    add_input = EngAdd.op_input_convert({
        "target": target(),
        "input_shapes": [[13, 1024], [13, 1024]],
        "output_shapes": [[13, 1024]],
        "input_dtypes": ["FLOAT16", "FLOAT16"],
        "output_dtypes": ["FLOAT16"],
    })
    add_input.param.output = output_options(output_dir / "add")
    results["add"] = summarize("models/add", EngAdd(add_input).run())

    for name, operator in (("softmax", EngSoftmax), ("rms_norm", EngRmsNorm)):
        op_input = ts.OperatorInput(
            target=target(),
            input_dict={"row": 13, "col": 1024, "input_dtype": "FLOAT16"},
            param=ts.OperatorExtraParam(output=output_options(output_dir / name)),
        )
        results[name] = summarize(f"models/{name}", operator(op_input).run())

    # 手动逐个评估候选；当前 MatMul wrapper 只读取 tuning_candidates[0]。
    for tile in (32, 64):
        name = f"matmul_tile_{tile}"
        op_input = ts.OperatorInput(
            target=target(),
            input_dict={
                "m": 128, "k": 64, "n": 128,
                "input_dtype": "FLOAT16", "output_dtype": "FLOAT32",
            },
            param=ts.OperatorExtraParam(
                tuning_candidates=[{"tm": tile, "tn": tile, "tk1": 64, "tk0": 64}],
                output=output_options(output_dir / name),
            ),
        )
        results[name] = summarize(f"models/{name}", EngMatmulL0(op_input).run())

    # AscendC API costmodel 的 LayerNormV4；17 行包含尾块。
    layer_norm = EngLayerNormV4AscendC(ts.OperatorInput(
        target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1),
        input_dict={"rows": 17, "cols": 1024},
        param=ts.OperatorExtraParam(output=output_options(output_dir / "layer_norm")),
    ))
    results["layer_norm"] = summarize("models/layer_norm", layer_norm.run())

    # 正式 FlashAttentionScore 模型的可达分支：S2 > 1024，FP16，D=64。
    # qk -> softmax -> pv -> update 的跨 AIC/AIV 依赖由模型中的 pipe 描述。
    attention = EngFlashAttentionAscendC(ts.OperatorInput(
        target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1),
        input_dict={
            "b": 1, "n": 1, "s1": 128, "s2": 2048, "d": 64,
            "dtype": "fp16", "layout": "BSND",
        },
        param=ts.OperatorExtraParam(output=output_options(output_dir / "attention")),
    ))
    results["attention"] = summarize("models/attention", attention.run())
    results["attention"]["tiling"] = attention.tiling_summary
    return write_results(output_dir, results)


if __name__ == "__main__":
    args = parse_args(__doc__)
    run(args.output_dir.resolve() / "models")
