# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
HIVM MLIR到工程仿真Pipeline

直接将HIVM MLIR转换为TS-MIR，然后执行工程仿真。
"""
from copy import copy
from dataclasses import replace
from functools import partial
import math
from types import SimpleNamespace

from core.backend.planning.core_mapping import CoreBinding
from core.backend.planning.default_planner import DefaultExecutionPlanner
from core.backend.planning.subtask_graph import SubTaskGraph
from core.frontend.ir.mir.verifier import verify_module, VerifyOptions

from core.backend.planning.symbols import SymbolEnv
from core.common.backend_config import ResolvedBackend
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm
from core.pipeline.basic_operator import MirAnalysisInput, OperatorResult
from core.pipeline.mir_to_eng import mir_module_to_eng_sim


def hivm_to_eng_sim(
        mlir: str,
        backend: ResolvedBackend,
        dynamic_shape: dict[str, int] = None,
        param=None
) -> OperatorResult:
    """
    HIVM MLIR到工程仿真的入口函数

    直接将HIVM MLIR解析为TS-MIR，然后进入EventEval工程仿真。

    Args:
        mlir: HIVM MLIR代码字符串
        backend: 已解析的后端配置
        dynamic_shape: 动态形状参数字典
        param: 额外参数

    Returns:
        OperatorResult对象，包含仿真结果
    """

    # The public operator passes scalar bindings separately from extra params.
    # Copy before merging so repeated predictions cannot mutate caller inputs.
    if dynamic_shape:
        param = copy(param) if param is not None else SimpleNamespace()
        bindings = dict(getattr(param, 'input_dict', {}) or {})
        bindings.update(dynamic_shape)
        param.input_dict = bindings
    module = build_mir_from_hivm(mlir, param, backend)
    module.attrs["source_ir"] = {"text": mlir, "kind": "HIVM", "file": str(getattr(param, "hivm_path", None) or "<HIVM>"), "output_dir": getattr(getattr(param, "output", None), "output_dir", None)}
    fast_mode = bool(param is not None and getattr(param, "fast_mode", False))
    tensor_data = getattr(param, "tensor_data", {}) or {}
    symbols = SymbolEnv({"hivm_data_" + name.lstrip('%'): values for name, values in tensor_data.items()})
    # Honor the same output policy as EngineeringOperator. No output policy
    # keeps the historical direct-pipeline defaults; explicit export flags may
    # require collection even when retain flags are disabled.
    output = getattr(param, "output", None)
    result = mir_module_to_eng_sim(
        module, backend, symbols=symbols,
        retain_analysis_inputs=output.retain_analysis_inputs if output else False,
        collect_small_packets=output.collect_small_packets if output else False,
        retain_trace=output.requires_trace() if output is not None else True,
        collect_pipe_utilization=output.requires_pipe_utilization() if output is not None else True,
        collect_debug_timeline=output.requires_debug_timeline() if output is not None else True,
        fast_mode=fast_mode,
    )

    if result.mir_inputs:
        item = result.mir_inputs[0]
        # Analysis runs synchronously and borrows the same parameters/control data
        # as the retained symbols. Do not deepcopy arbitrary user input objects.
        item.load_balance_factory = partial(_full_grid_analysis_input, mlir, param, item)
    return result


def _full_grid_analysis_input(mlir, param, original, max_tasks):
    """Re-lower block IDs for analysis without changing the prediction policy.

    Grid expansion is not equivalent to splitting a persistent loop into movable
    tiles. The lightweight analyzer interprets cooperative control flow but
    does not prove that logical tiles can be moved safely.
    """
    backend = original.backend
    module = build_mir_from_hivm(mlir, param, backend, full_grid=True)
    count = sum(math.prod(original.symbols.require_int(r) for r in task.ranges)
                for task in module.funcs[0].body)
    if count > max_tasks:
        raise ValueError(f"Full-grid task count {count} exceeds analysis budget {max_tasks}")

    def mapping(ctx):
        values = dict(zip(ctx.index_names, ctx.index))
        block = values['hivm_block_idx']
        if ctx.core_type == 'AIC':
            return CoreBinding(cv_group=block % backend.cv_group_num)
        lane = values.get('hivm_sub_block_idx')
        if lane is not None:
            return CoreBinding(cv_group=block % backend.cv_group_num, lane=lane)
        return CoreBinding(cv_group=(block // backend.aiv_lanes_per_group) % backend.cv_group_num,
                           lane=block % backend.aiv_lanes_per_group)

    verify_module(module, options=VerifyOptions(aiv_lanes_per_group=backend.aiv_lanes_per_group))
    plan = DefaultExecutionPlanner(cv_group_num=backend.cv_group_num,
        aiv_lanes_per_group=backend.aiv_lanes_per_group,
        core_mapping=mapping, symbols=original.symbols).build_func(module.funcs[0])
    graph = SubTaskGraph.from_func(module.funcs[0], backend.cv_group_num,
        backend.aiv_lanes_per_group, placement_bindings=plan.placement.bindings,
        symbols=original.symbols)
    # The cooperative executor requires one complete launch group per physical
    # CV group. Persistent/multi-wave programs require a richer work-unit model.
    peers = [(t.cv_group, t.core_type, t.lane) for t in graph.subtasks
             if t.task_attrs.get('hivm_shared_state')]
    if len(peers) != len(set(peers)):
        raise ValueError("Cooperative full-grid analysis requires one launch group per physical CV group")
    return MirAnalysisInput(module, backend, original.symbols,
                            replace(original.evaluation_request, execution=plan))
