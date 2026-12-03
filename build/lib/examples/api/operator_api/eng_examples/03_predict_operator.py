# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""predict_operator 的类、实例、名称、请求字典和裸 DSL 调用形式。"""
from __future__ import annotations

from importlib import import_module

import tilesim as ts

from .common import parse_args, summarize, target, write_results

# 数字开头的示例模块使用 import_module 导入。
vector_add = import_module(".01_simulate_operator", package=__package__).vector_add


@ts.register_operator("example.eng.VectorAdd")
class VectorAdd(ts.EngineeringOperator):
    operator_dsl = vector_add

    def _input_check(self):
        shape = self.op_input.input_dict
        if not shape or shape.get("n", 0) <= 0 or shape.get("block", 0) <= 0:
            raise ValueError("input_dict requires positive n and block")

    def _dynamic_shape_assign(self):
        shape = self.op_input.input_dict
        return {"N": shape["n"], "BLOCK": shape["block"]}


# 公共 registry 同样支持裸 DSL；名称刻意使用示例前缀。
ts.register_operator("example.eng.vector_add_dsl")(vector_add)


def run(output_dir):
    results = {}
    op_input = ts.OperatorInput(
        target=target(),
        input_dict={"n": 1000, "block": 128},
        param=ts.OperatorExtraParam(),
    )
    # 1. 类 + OperatorInput。
    results["class_input"] = summarize("predict/class_input", ts.predict_operator(VectorAdd, op_input))
    # 2. 类 + kwargs：target/input_dict/param 被组装为 OperatorInput。
    results["class_kwargs"] = summarize("predict/class_kwargs", ts.predict_operator(
        VectorAdd, target=target(), input_dict={"n": 1000, "block": 128},
    ))
    # 3. 类 + 字典：经该类的 op_input_convert 转换。
    request = {
        "target": target(),
        "input_dict": {"n": 1000, "block": 128},
        "extra_param": {"output": {"retain_trace": True}},
    }
    results["class_dict"] = summarize("predict/class_dict", ts.predict_operator(VectorAdd, request))
    # 4. 实例：使用实例持有的输入配置；额外的 simulate kwargs 不会覆盖它。
    results["instance"] = summarize("predict/instance", ts.predict_operator(VectorAdd(op_input)))
    # 5/6. 已注册名称，支持位置参数和 op_name 关键字。
    results["name"] = summarize("predict/name", ts.predict_operator("example.eng.VectorAdd", op_input))
    results["op_name"] = summarize("predict/op_name", ts.predict_operator(
        op_name="example.eng.VectorAdd", op_input=op_input,
    ))
    # 7. 请求字典仍是 Python 对象：target 不是 JSON 的 {"type": ...}。
    results["request"] = summarize("predict/request", ts.predict_operator({
        "op_name": "example.eng.VectorAdd", **request,
    }))
    # 8/9. 裸 DSL 和已注册 DSL：符号由 dynamic_shape 提供。
    results["dsl"] = summarize("predict/dsl", ts.predict_operator(
        vector_add, target=target(), dynamic_shape={"N": 1000, "BLOCK": 128},
    ))
    results["registered_dsl"] = summarize("predict/registered_dsl", ts.predict_operator(
        op_name="example.eng.vector_add_dsl",
        target=target(), dynamic_shape={"N": 1000, "BLOCK": 128},
    ))
    return write_results(output_dir, results)


if __name__ == "__main__":
    args = parse_args(__doc__)
    run(args.output_dir.resolve() / "predict")
