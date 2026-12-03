# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""simulate_operator 裸 DSL 调用：动态 shape、尾块、AIV Add 和 AIC MatMul。"""
from __future__ import annotations

import tilesim as ts
from tilesim import T
from ops.eng.matmul_l0.a2a3.dsl import matmul_l0

from .common import output_options, parse_args, summarize, target, write_results

N, BLOCK = T.define_symbol(2)


@T.prim_func
def vector_add(
    a: T.Tensor((N,), "float16"),
    b: T.Tensor((N,), "float16"),
    c: T.Tensor((N,), "float16"),
):
    with T.task("add", grid=(T.ceildiv(N, BLOCK),), core_type="AIV") as tile:
        start = tile * BLOCK
        end = T.min(start + BLOCK, N)
        a_ub = T.alloc.ub((BLOCK,), "float16")
        b_ub = T.alloc.ub((BLOCK,), "float16")
        T.copy(a[start:end], a_ub[0:end - start])
        T.copy(b[start:end], b_ub[0:end - start])
        c_ub = T.compute.add(a_ub[0:end - start], b_ub[0:end - start])
        T.copy(c_ub, c[start:end])


def run(output_dir):
    results = {}
    # 1000 不能被 128 整除：最后一个 tile 只搬运、计算有效元素。
    result = ts.simulate_operator(
        vector_add,
        dynamic_shape={"N": 1000, "BLOCK": 128},
        target=target(),
        output_options=output_options(output_dir / "add"),
    )
    results["add"] = summarize("dsl/add", result)

    # 裸 DSL 需要自行给全符号；正式 wrapper 可以从 shape 推导它们。
    result = ts.simulate_operator(
        matmul_l0,
        dynamic_shape={
            "M": 128, "N": 128, "K": 64,
            "input_dtype": "float16", "output_dtype": "float32",
            "tm": 64, "tn": 64, "tk1": 64, "tk0": 64,
        },
        backend_config=ts.build_backend_config(
            target=target(),
            costmodel_selection=ts.CostModelSelection(suite=ts.CostModelSuite.PLAIN),
        ),
        output_options=output_options(output_dir / "matmul"),
    )
    results["matmul"] = summarize("dsl/matmul", result)
    return write_results(output_dir, results)


if __name__ == "__main__":
    args = parse_args(__doc__)
    run(args.output_dir.resolve() / "dsl")
