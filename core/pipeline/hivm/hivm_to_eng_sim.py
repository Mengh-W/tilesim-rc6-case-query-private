# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
HIVM MLIR到工程仿真Pipeline

直接将HIVM MLIR转换为TS-MIR，然后执行工程仿真。
"""
from core.backend.planning.symbols import SymbolEnv
from core.common.backend_config import ResolvedBackend
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm
from core.pipeline.basic_operator import OperatorResult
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

    module = build_mir_from_hivm(mlir, param, backend)
    module.attrs["source_ir"] = {"text": mlir, "kind": "HIVM", "file": str(getattr(param, "hivm_path", None) or "<HIVM>"), "output_dir": getattr(getattr(param, "output", None), "output_dir", None)}
    fast_mode = bool(param is not None and getattr(param, "fast_mode", False))
    tensor_data = getattr(param, "tensor_data", {}) or {}
    symbols = SymbolEnv({"hivm_data_" + name.lstrip('%'): values for name, values in tensor_data.items()})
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
        fast_mode=fast_mode,
    )
