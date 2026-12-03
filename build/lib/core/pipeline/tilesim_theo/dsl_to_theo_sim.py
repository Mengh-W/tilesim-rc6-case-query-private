# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 dsl_to_theo_sim 相关实现。"""
from __future__ import annotations

from core.backend.theoretical_costmodel.evaluation.roofline_eval import TheoreticalRooflineEval
from core.backend.theoretical_costmodel.logical_graph import mir_to_logical_graph
from core.common.backend_config import ResolvedBackend
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.core import Module
from core.pipeline.basic_operator import OperatorResult
from core.common.entity import BackendType
from core.pipeline.kernel_launch import record_kernel_launch_overhead


def dsl_to_theo_sim(operator, backend: ResolvedBackend, dynamic_shape: dict | None = None) -> OperatorResult:
    """处理 `dsl_to_theo_sim` 的职责。"""
    module = dsl_to_mir(operator, dynamic_shape=dynamic_shape)
    return mir_module_to_theo_sim(module, backend)


def mir_module_to_theo_sim(module: Module, backend: ResolvedBackend) -> OperatorResult:
    """处理 `mir_module_to_theo_sim` 的职责。"""
    from dataclasses import replace
    from core.common.backend_config import theoretical_eval_config
    backend = replace(backend, eval_config=theoretical_eval_config(backend.eval_config))
    graph = mir_to_logical_graph(module)
    evaluator = TheoreticalRooflineEval(backend)
    result = evaluator.eval(graph)
    return record_kernel_launch_overhead(result, backend, BackendType.THEO)
