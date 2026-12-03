"""
PyTorch Adaptor 示例入口。

用法：
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path>
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path> --arch 910B1
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path> --config-path configs/custom.yaml

脚本格式要求：
    目标 .py 文件必须暴露：
      - class Model(nn.Module): 实现 forward()
      - def get_inputs() -> list[Tensor]

    详见 docs/PYTORCH_ADAPTOR.md
"""

import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))


def run_script(args):
    import torch
    from core.arch import ArchName, BuiltinHardwareTarget, CustomHardwareTarget
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline, TheoFrontendConfig

    target = (
        CustomHardwareTarget(Path(args.config_path))
        if args.config_path is not None
        else BuiltinHardwareTarget(ArchName.from_value(args.arch or ArchName.N910B3))
    )

    script_path = os.path.abspath(args.script)
    script_dir = os.path.dirname(script_path)
    sys.path.insert(0, script_dir)
    mod = __import__(os.path.splitext(os.path.basename(script_path))[0])
    model_fn = mod.Model()
    sample_inputs = mod.get_inputs()

    print(f"── {os.path.basename(args.script)} ──")
    dtype_map = {torch.float16: "fp16", torch.float32: "fp32", torch.bfloat16: "bf16"}
    for i, inp in enumerate(sample_inputs):
        print(f"  input[{i}]: {tuple(inp.shape)} {dtype_map.get(inp.dtype, str(inp.dtype))}")

    result = pt_to_roofline(
        model_fn=model_fn,
        sample_inputs=sample_inputs,
        op_name=os.path.basename(args.script),
        target=target,
        theo_frontend_config=TheoFrontendConfig(
            export_whitebox_review=args.export_whitebox_review,
            whitebox_review_dir=args.whitebox_review_dir,
        ),
    )

    print(f"  Latency:      {result.latency:.2f} us")
    print(f"  AIC time:     {result.aic_time:.2f} us")
    print(f"  AIV time:     {result.aiv_time:.2f} us")
    print(f"  AIC CUBE:     {result.aic_cube_time:.2f} us")
    print(f"  AIV VEC:      {result.aiv_vec_time:.2f} us")
    if getattr(result, "whitebox_review_path", None):
        print(f"  Whitebox CSV: {result.whitebox_review_path}")


def main():
    from core.arch import builtin_arch_names

    parser = argparse.ArgumentParser(
        description="PyTorch -> tilesim roofline evaluation",
        epilog=(
            "Script format: Must define 'class Model(nn.Module)' and "
            "'def get_inputs() -> list[Tensor]'. "
            "See docs/PYTORCH_ADAPTOR.md for details."
        ),
    )
    parser.add_argument("--script", required=True, help="Path to PyTorch model script")
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument(
        "--arch",
        choices=tuple(arch.value for arch in builtin_arch_names()),
        help="Bundled hardware architecture (default: 910B3)",
    )
    target_group.add_argument(
        "--config-path",
        type=Path,
        help="Path to a custom hardware YAML configuration",
    )
    parser.add_argument(
        "--entry",
        default=None,
        help="Name of the entry function in the script (e.g. 'compute'). "
             "If not set, auto-detect Model class or model() function.",
    )
    parser.add_argument(
        "--inputs-spec",
        nargs="+",
        default=None,
        help="Input tensor specs in 'shape:dtype' format (e.g. 2,64,512:f16 2,512,256:f16). "
             "If not set, uses get_inputs() from the script.",
    )
    parser.add_argument(
        "--export-whitebox-review",
        action="store_true",
        help="Export a CSV that expands torch ops into backend TileOps, memory, and cycles.",
    )
    parser.add_argument(
        "--whitebox-review-dir",
        default=None,
        help="Directory for whitebox_review.csv. Defaults to output/<script_name>/.",
    )

    args = parser.parse_args()
    run_script(args)


if __name__ == "__main__":
    main()
