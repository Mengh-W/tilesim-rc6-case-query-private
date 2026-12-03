# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""op_latency_predict 服务调用：字典/JSON 批量请求、dataclass 请求、优化提示导出。"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

from api.operator_api.models.operator_api_models import HardwareTargetSpec, OperatorPredictRequest
from api.operator_api.op_latency_predict import op_latency_predict, save_optimization_hints_csv

from .common import (
    DEFAULT_OUTPUT, EXAMPLE_DIR, check_service_result, output_options, write_results,
)


def run(output_dir, input_path=EXAMPLE_DIR / "service_inputs.json"):
    input_path = Path(input_path).resolve()
    requests = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(requests, list) or not requests:
        raise ValueError("input JSON must contain a non-empty request list")
    results = {}
    for index, raw_request in enumerate(requests):
        request = copy.deepcopy(raw_request)
        name = f"{index:02d}_{request['op_name']}"
        case_dir = output_dir / name
        # JSON 中的相对路径以 JSON 文件所在目录为准，不依赖命令行 cwd。
        hardware = request["target"]
        if hardware["type"] == "custom":
            config_path = Path(hardware["config_path"])
            if not config_path.is_absolute():
                hardware["config_path"] = str((input_path.parent / config_path).resolve())
        options = asdict(output_options(case_dir))
        options["output_dir"] = str(case_dir)
        request["extra_param"] = dict(request.get("extra_param") or {})
        request["extra_param"]["output"] = options
        result = check_service_result(name, op_latency_predict(request))
        results[name] = result
        if result.get("optimization_hints"):
            save_optimization_hints_csv(result["optimization_hints"], str(case_dir / "optimization_hints.csv"))

    # dataclass 与 JSON 请求使用相同服务入口。字段 precision 是服务层命名。
    request = OperatorPredictRequest(
        op_name="Softmax", backend_type="eng",
        input_shapes=[[13, 1024]], output_shapes=[[13, 1024]],
        input_precision=["FLOAT16"], output_precision=["FLOAT16"],
        target=HardwareTargetSpec.builtin("910B1", aic_core_num=2, aiv_core_num=4),
        extra_param={"output": {
            "output_dir": str(output_dir / "typed_softmax"),
            "export_chrome_trace": True,
            "export_pipe_utilization": True,
        }},
    )
    results["typed_softmax"] = check_service_result("typed_softmax", op_latency_predict(request))
    return write_results(output_dir, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLE_DIR / "service_inputs.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output_dir.resolve() / "service", args.input)
