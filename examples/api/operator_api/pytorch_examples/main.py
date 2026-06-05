"""
PyTorch Adaptor 示例入口。

用法：
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path>
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path> --accelerator core/config/arc_config/910B1/910B1.yaml

脚本格式要求：
    目标 .py 文件必须暴露：
      - class Model(nn.Module): 实现 forward()
      - def get_inputs() -> list[Tensor]

    详见 docs/PYTORCH_ADAPTOR.md
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))


def run_script(args):
    import torch
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    script_path = os.path.abspath(args.script)
    script_dir = os.path.dirname(script_path)
    sys.path.insert(0, script_dir)
    mod = __import__(os.path.splitext(os.path.basename(script_path))[0])
    model_fn = mod.Model()
    sample_inputs = mod.get_inputs()

    print(f"── {os.path.basename(args.script)} ──")
    dtype_map = {torch.float16: "fp16", torch.float32: "fp32", torch.bfloat16: "bf16", torch.int8: "int8"}
    for i, inp in enumerate(sample_inputs):
        print(f"  input[{i}]: {tuple(inp.shape)} {dtype_map.get(inp.dtype, str(inp.dtype))}")

    result = pt_to_roofline(
        model_fn=model_fn,
        sample_inputs=sample_inputs,
        op_name=os.path.basename(args.script),
        accelerator=args.accelerator,
    )

    print(f"  Latency:      {result.latency:.2f} us")
    print(f"  AIC time:     {result.aic_time:.2f} us")
    print(f"  AIV time:     {result.aiv_time:.2f} us")
    print(f"  AIC CUBE:     {result.aic_cube_time:.2f} us")
    print(f"  AIV VEC:      {result.aiv_vec_time:.2f} us")


def main():
    parser = argparse.ArgumentParser(
        description="PyTorch -> tilesim roofline evaluation",
        epilog=(
            "Script format: Must define 'class Model(nn.Module)' and "
            "'def get_inputs() -> list[Tensor]'. "
            "See docs/PYTORCH_ADAPTOR.md for details."
        ),
    )
    parser.add_argument("--script", required=True, help="Path to PyTorch model script")
    parser.add_argument(
        "--accelerator",
        default="core/config/arc_config/910B4/910B4.yaml",
        help="Accelerator config path (default: 910B4)",
    )

    args = parser.parse_args()
    run_script(args)


if __name__ == "__main__":
    main()
