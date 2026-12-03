# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 ttir_to_eng_sim 相关实现。"""
import ast
from copy import copy

from core.frontend.ir.mir.core import ForOp, TaskOp, MirOp
from core.frontend.ir.mir.scalar import ScalarAssign
from core.backend.planning.symbols import SymbolEnv
from core.backend.tile_op_costmodel.triton.contracts import validate_module
from core.common.backend_config import ResolvedBackend
from core.frontend.adaptor.ttir.semantics import UnsupportedTTIR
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
    """Lower TTIR to MIR and evaluate it on the selected backend."""
    output = getattr(param, 'output', None)
    is_triton = backend.costmodel.is_triton
    bindings = dynamic_shape or {}
    if is_triton:
        param = copy(param) if param is not None else TTIRExtraParam()
        bindings = {name.lstrip('%'): value for name, value in getattr(param, 'bindings', {}).items()}
        for name, value in (dynamic_shape or {}).items():
            name = name.lstrip('%')
            if name in bindings and bindings[name] != value:
                raise ValueError('Conflicting TTIR scalar binding: ' + name)
            bindings[name] = value
        param.bindings = bindings
    module = build_mir_from_ttir(mlir, param, backend, dynamic_shape=bindings)
    module.attrs["source_ir"] = {
        "text": mlir, "kind": "TTIR",
        "file": str(getattr(param, "ttir_path", None) or "<TTIR>"),
        "output_dir": getattr(output, "output_dir", None),
    }
    if is_triton:
        target = module.attrs.get('ttir_context', {}).get('target')
        if target and target != 'Ascend' + backend.hardware.config.spec_name:
            raise ValueError('TTIR target conflicts with selected hardware')
    symbols = SymbolEnv({ttir_symbol_name(name): value for name, value in bindings.items()})
    for func in module.funcs:
        _check_loop_bindings(func.body, set(symbols.values))
    if is_triton:
        try:
            validate_module(module)
        except ValueError as exc:
            raise UnsupportedTTIR(str(exc)) from exc
    # Honor the same output policy as EngineeringOperator. No output policy
    # keeps the historical direct-pipeline defaults; explicit export flags may
    # require collection even when retain flags are disabled.
    return mir_module_to_eng_sim(
        module, backend, symbols=symbols,
        retain_analysis_inputs=output.retain_analysis_inputs if output else False,
        collect_small_packets=output.collect_small_packets if output else False,
        retain_trace=output.requires_trace() if output is not None else True,
        collect_pipe_utilization=output.requires_pipe_utilization() if output is not None else True,
        collect_debug_timeline=output.requires_debug_timeline() if output is not None else True,
    )
