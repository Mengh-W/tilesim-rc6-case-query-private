# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""simulate_operator 进阶调用：自定义 YAML、分核/调度、固定执行计划和快速估算。"""
from __future__ import annotations

from importlib import import_module

import tilesim as ts

# 只有构造 ExecutionPlan 需要进入实现层；普通调用无需导入这些模块。
from core.backend.planning import DefaultExecutionPlanner
from core.backend.planning.symbols import SymbolEnv
from core.frontend.dsl.ast_to_mir import dsl_to_mir

from .common import REPO_ROOT, output_options, parse_args, summarize, target, write_results

# 数字开头的示例模块使用 import_module 导入。
vector_add = import_module(".01_simulate_operator", package=__package__).vector_add


def run(output_dir):
    results = {}
    shape = {"N": 1000, "BLOCK": 128}
    # 用仓库自带 YAML 演示 CustomHardwareTarget；可替换为自己的配置文件。
    config = ts.BackendConfig(
        target=ts.CustomHardwareTarget(
            REPO_ROOT / "core/config/arc_config/910B1/910B1.yaml",
            aic_core_num=2, aiv_core_num=4,
        ),
        eval_config=ts.EvalConfig(),
        costmodel=ts.CostModelSelection(suite=ts.CostModelSuite.PLAIN, fallback_suite=None),
    )
    mapping = ts.by_index(lambda tile: tile % 4, name="four_aiv")
    policy = ts.LexicographicPolicy(task_priority={"add": 0})
    result = ts.simulate_operator(
        vector_add, dynamic_shape=shape, backend_config=config,
        core_mapping=mapping, scheduling_policy=policy, cache_mode="record",
        output_options=output_options(output_dir / "mapped"),
    )
    results["mapped"] = summarize("options/mapped", result)

    # 复用已经构建的计划。符号、CV group 数量必须与本次输入和硬件一致。
    module = dsl_to_mir(vector_add, shape)
    plan = DefaultExecutionPlanner(
        cv_group_num=2, aiv_lanes_per_group=2,
        core_mapping=mapping, scheduling_policy=policy, symbols=SymbolEnv(shape),
    ).build_func(module.funcs[0])
    result = ts.simulate_operator(
        vector_add, dynamic_shape=shape, backend_config=config,
        execution_plan=plan,
        output_options=output_options(output_dir / "planned"),
    )
    results["planned"] = summarize("options/planned", result)

    # fast_mode 按静态最重核估算；关闭 trace，避免为详细输出保留事件。
    result = ts.simulate_operator(
        vector_add, dynamic_shape=shape, target=target(), fast_mode=True,
        output_options=ts.OutputOptions(retain_trace=False),
    )
    results["fast"] = summarize("options/fast (estimate)", result)
    return write_results(output_dir, results)


if __name__ == "__main__":
    args = parse_args(__doc__)
    run(args.output_dir.resolve() / "options")
