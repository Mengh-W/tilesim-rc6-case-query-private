# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""演示运行时标量及控制 tensor 内容如何决定 HiVM 循环次数。"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

# 支持从任意工作目录直接运行本文件。
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.pipeline.hivm.hivm_to_eng_sim import hivm_to_eng_sim


def main():
    """对同一个 IR 运行三组绑定，输出预期循环次数及实际仿真结果。"""
    example_dir = Path(__file__).resolve().parent
    mlir = (example_dir / "hivm_code/runtime_control.hivm.mlir").read_text(encoding="utf-8")
    bindings = json.loads((example_dir / "runtime_input_bindings.json").read_text(encoding="utf-8"))
    rows = []
    for binding in bindings:
        # 每组创建独立后端，避免运行间共享可变的仿真配置。
        backend = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName.N950PR_9579)))
        param = SimpleNamespace(
            input_dict=binding["input_dict"],
            tensor_data=binding["tensor_data"],
            fast_mode=True,
        )
        result = hivm_to_eng_sim(mlir, backend, param=param)
        groups = binding["input_dict"]["%arg1"]
        expected_loads = sum(binding["tensor_data"]["arg0"][:groups])
        actual_bytes = result.data_transfer.get("GM_2_UB", 0)
        if actual_bytes != expected_loads * 128 * 2:
            raise RuntimeError(
                f"{binding['name']}: expected {expected_loads * 128 * 2} B, got {actual_bytes} B"
            )
        rows.append({
            **binding,
            "expected_load_iterations": expected_loads,
            "expected_logical_load_bytes": expected_loads * 128 * 2,
            "latency_us": result.latency,
            "aiv_mte2_time_us": result.aiv_mte2_time,
            "data_transfer": result.data_transfer,
        })
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
