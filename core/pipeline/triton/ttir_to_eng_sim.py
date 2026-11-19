# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 ttir_to_eng_sim 相关实现。"""
import ast

from core.frontend.ir.mir.core import ForOp, TaskOp, MirOp
from core.frontend.ir.mir.scalar import ScalarAssign
from core.backend.planning.symbols import SymbolEnv
from core.common.backend_config import ResolvedBackend
from core.frontend.adaptor.ttir.ttir_to_ir import build_mir_from_ttir, ttir_symbol_name
from core.pipeline.basic_operator import OperatorResult
from core.pipeline.mir_to_eng import mir_module_to_eng_sim
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam


def _check_loop_bindings(nodes, bound_names):
    """Reject missing runtime bounds before the generic evaluator can default them to one."""
    bound_names = set(bound_names)
    for node in nodes:
        if isinstance(node, MirOp) and isinstance(node.scalar_effect, ScalarAssign):
            bound_names.add(node.scalar_effect.result)
        if isinstance(node, ForOp):
            for expression in (node.start, node.end, node.step):
                if not isinstance(expression, str):
                    continue
                names = {item.id for item in ast.walk(ast.parse(expression, mode="eval"))
                         if isinstance(item, ast.Name) and item.id.startswith("ttir_")}
                missing = names - bound_names
                if missing:
                    parameters = sorted("%" + name.removeprefix("ttir_") for name in missing)
                    raise ValueError(f"TTIR loop requires input_dict bindings for {parameters}")
            _check_loop_bindings(node.body, bound_names | {node.index.name} | {carry.name for carry in node.scalar_carries})
            bound_names.update(carry.result for carry in node.scalar_carries)
        elif isinstance(node, TaskOp):
            _check_loop_bindings(node.body, bound_names | {index.name for index in node.indices})


def ttir_to_eng_sim(mlir, backend: ResolvedBackend, dynamic_shape: dict[str, int | float] = None,
                    param: TTIRExtraParam = None) -> OperatorResult:
    """处理 `ttir_to_eng_sim` 的职责。"""
    module = build_mir_from_ttir(mlir, param, backend, dynamic_shape=dynamic_shape)
    module.attrs["source_ir"] = {"text": mlir, "kind": "TTIR", "file": str(getattr(param, "ttir_path", None) or "<TTIR>"), "output_dir": getattr(getattr(param, "output", None), "output_dir", None)}
    symbols = SymbolEnv({ttir_symbol_name(name): value for name, value in (dynamic_shape or {}).items()})
    for func in module.funcs:
        _check_loop_bindings(func.body, set(symbols.values))
    # Honor the same output policy as EngineeringOperator. No output policy
    # keeps the historical direct-pipeline defaults; explicit export flags may
    # require collection even when retain flags are disabled.
    output = getattr(param, "output", None)
    return mir_module_to_eng_sim(
        module, backend, symbols=symbols,
        retain_analysis_inputs=output.retain_analysis_inputs if output else False,
        collect_small_packets=output.collect_small_packets if output else False,
        retain_trace=output.requires_trace() if output is not None else True,
        collect_pipe_utilization=output.requires_pipe_utilization() if output is not None else True,
        collect_debug_timeline=output.requires_debug_timeline() if output is not None else True,
    )
