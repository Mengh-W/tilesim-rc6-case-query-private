"""
PyTorch Adaptor 示例入口。

用法：
    # 格式 1: nn.Module + get_inputs
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path>

    # 格式 2: 函数格式 (def model(...) + def get_inputs())
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path>

    # 格式 3: 自由格式 (--entry + --inputs-spec)
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path> \
        --entry <function_name> --inputs-spec <spec>

    # 宽松模式 (跳过未支持的算子)
    python -m examples.api.operator_api.pytorch_examples.main --script <model_path> --lenient

脚本格式（按优先级探测）：
    1. nn.Module 格式：class Model(nn.Module) + def get_inputs() -> list[Tensor]
    2. 函数格式：def model(*args) -> Tensor + def get_inputs() -> list[Tensor]
    3. 自由格式：通过 --entry 指定入口函数，--inputs-spec 指定输入规格

    --inputs-spec 格式: shape:dtype shape:dtype ...
        shape: 逗号分隔的维度，如 2,64,512
        dtype: f16/fp16/f32/fp32/bf16

    详见 docs/PYTORCH_ADAPTOR.md
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))


# ── Input spec parser ──

_DTYPE_MAP = {
    "f16": "torch.float16",
    "fp16": "torch.float16",
    "f32": "torch.float32",
    "fp32": "torch.float32",
    "bf16": "torch.bfloat16",
}


def _parse_inputs_spec(specs):
    """Parse --inputs-spec strings into meta tensors.

    Each spec is 'dim,dim,...:dtype', e.g. '2,64,512:f16'.
    Returns a list of torch.Tensor carrying shape/dtype only, without real storage.
    """
    import torch

    dtype_str_map = {
        "f16": torch.float16, "fp16": torch.float16,
        "f32": torch.float32, "fp32": torch.float32,
        "bf16": torch.bfloat16,
    }

    tensors = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(
                f"Invalid inputs-spec '{spec}'. Expected format: 'dim,dim,...:dtype' (e.g. '2,64,512:f16')"
            )
        shape_str, dtype_key = spec.rsplit(":", 1)
        shape = tuple(int(d) for d in shape_str.split(","))
        dtype_key = dtype_key.lower()
        if dtype_key not in dtype_str_map:
            raise ValueError(
                f"Unknown dtype '{dtype_key}' in spec '{spec}'. "
                f"Supported: {list(dtype_str_map.keys())}"
            )
        tensors.append(torch.empty(shape, dtype=dtype_str_map[dtype_key], device="meta"))
    return tensors


# ── Script format detection ──

def _load_script(script_path: str):
    """Dynamically import a script file and return the module object."""
    abs_path = os.path.abspath(script_path)
    script_dir = os.path.dirname(abs_path)
    sys.path.insert(0, script_dir)
    mod_name = os.path.splitext(os.path.basename(abs_path))[0]
    return __import__(mod_name), abs_path


def _resolve_model_and_inputs(args, mod):
    """Resolve model_fn and sample_inputs from the script module based on detected format.

    Priority:
        1. Explicit --entry + --inputs-spec (free format)
        2. class Model(nn.Module) + get_inputs()
        3. def model(...) + get_inputs() (function format)
    """
    import torch.nn as nn

    # Format 3: Free format via CLI args
    if args.entry:
        if not hasattr(mod, args.entry):
            raise AttributeError(
                f"Script does not define '{args.entry}'. "
                f"Available names: {[n for n in dir(mod) if not n.startswith('_')]}"
            )
        entry_fn = getattr(mod, args.entry)
        if not callable(entry_fn):
            raise TypeError(f"'{args.entry}' is not callable in the script.")

        if args.inputs_spec:
            sample_inputs = _parse_inputs_spec(args.inputs_spec)
        elif hasattr(mod, "get_inputs"):
            sample_inputs = mod.get_inputs()
        else:
            raise ValueError(
                "No input specification found. Use --inputs-spec or define get_inputs() in the script."
            )

        return entry_fn, sample_inputs

    # Format 1: nn.Module format
    if hasattr(mod, "Model"):
        ModelClass = getattr(mod, "Model")
        if isinstance(ModelClass, type) and issubclass(ModelClass, nn.Module):
            if not hasattr(mod, "get_inputs"):
                raise AttributeError(
                    "Script defines class Model(nn.Module) but missing get_inputs(). "
                    "Define 'def get_inputs() -> list[Tensor]' or use --inputs-spec."
                )
            return ModelClass(), mod.get_inputs()

    # Format 2: Function format (def model(...) + def get_inputs())
    if hasattr(mod, "model"):
        model_fn = getattr(mod, "model")
        if callable(model_fn) and not isinstance(model_fn, type):
            if not hasattr(mod, "get_inputs"):
                raise AttributeError(
                    "Script defines model() function but missing get_inputs(). "
                    "Define 'def get_inputs() -> list[Tensor]' or use --inputs-spec."
                )
            return model_fn, mod.get_inputs()

    # Nothing found
    available = [n for n in dir(mod) if not n.startswith("_")]
    raise ValueError(
        f"Cannot detect model entry point in script.\n"
        f"Expected one of:\n"
        f"  1. class Model(nn.Module) with forward() + def get_inputs()\n"
        f"  2. def model(...) -> Tensor + def get_inputs()\n"
        f"  3. Use --entry <func_name> to specify entry function\n"
        f"Available names in script: {available}"
    )


def run_script(args):
    import torch
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    mod, abs_path = _load_script(args.script)
    model_fn, sample_inputs = _resolve_model_and_inputs(args, mod)

    print(f"── {os.path.basename(args.script)} ──")
    dtype_map = {torch.float16: "fp16", torch.float32: "fp32", torch.bfloat16: "bf16", torch.int8: "int8"}
    for i, inp in enumerate(sample_inputs):
        print(f"  input[{i}]: {tuple(inp.shape)} {dtype_map.get(inp.dtype, str(inp.dtype))}")

    result = pt_to_roofline(
        model_fn=model_fn,
        sample_inputs=sample_inputs,
        op_name=os.path.basename(args.script),
        accelerator=args.accelerator,
        strict=not args.lenient,
        effective_program_count=args.effective_program_count,
        frontend=args.frontend,
        decomposition=args.decomposition,
        export_strict=not args.export_nonstrict,
        dump_exported_graph=args.dump_exported_graph,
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
            "Script formats (auto-detected by priority):\n"
            "  1. Module: class Model(nn.Module) + def get_inputs() -> list[Tensor]\n"
            "  2. Function: def model(*args) -> Tensor + def get_inputs() -> list[Tensor]\n"
            "  3. Free: use --entry <func> and optionally --inputs-spec <spec...>\n\n"
            "Inputs-spec format: 'dim,dim,...:dtype' per tensor (e.g. 2,64,512:f16)\n"
            "Supported dtypes: f16/fp16, f32/fp32, bf16\n\n"
            "See docs/PYTORCH_ADAPTOR.md for details."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--script", required=True, help="Path to PyTorch model script")
    parser.add_argument(
        "--accelerator",
        default="core/config/arc_config/910B1/910B1.yaml",
        help="Accelerator config path (default: 910B1)",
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
        "--lenient",
        action="store_true",
        help="Lenient mode: skip unsupported ops with warnings instead of errors.",
    )
    parser.add_argument(
        "--effective-program-count",
        type=int,
        default=None,
        help="Cap effective parallel programs for small-grid fused kernels. "
             "On Ascend, AIV is capped to this value and AIC is set to keep AIV/AIC=2.",
    )
    parser.add_argument(
        "--enhanced-avg-pool3d-backward",
        action="store_true",
        help="Deprecated compatibility flag. avg_pool3d_backward now uses the composite "
             "approximation (clear + scale + distribute + scatter) by default.",
    )
    parser.add_argument(
        "--frontend",
        choices=("export", "legacy_fx"),
        default="export",
        help="PyTorch frontend. 'export' uses torch.export ATen FX Graph; "
             "'legacy_fx' uses the old FX/concrete tracing flow.",
    )
    parser.add_argument(
        "--decomposition",
        choices=("none", "aten", "core_aten", "custom"),
        default="none",
        help="Decomposition mode for torch.export ExportedProgram. "
             "'custom' is available through the Python API with decomposition_table.",
    )
    parser.add_argument(
        "--export-nonstrict",
        action="store_true",
        help="Pass strict=False to torch.export.export.",
    )
    parser.add_argument(
        "--dump-exported-graph",
        default=None,
        help="Optional directory to dump exported ATen FX graph debug artifacts.",
    )

    args = parser.parse_args()
    run_script(args)


if __name__ == "__main__":
    main()
