# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""运行本目录全部示例；遇到错误立即失败。"""
from importlib import import_module

from .common import parse_args, write_results


def run(output_dir):
    results = {}
    for name, module_name in (
        ("dsl", "01_simulate_operator"),
        ("models", "02_operator_run"),
        ("predict", "03_predict_operator"),
        ("service", "04_op_latency_predict"),
        ("options", "05_simulate_operator_advanced"),
    ):
        example = import_module(f".{module_name}", package=__package__)
        results[name] = example.run(output_dir / name)
    return write_results(output_dir, results)


if __name__ == "__main__":
    args = parse_args(__doc__)
    run(args.output_dir.resolve())
