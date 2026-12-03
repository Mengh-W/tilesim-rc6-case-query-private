#!/usr/bin/env python3
"""
Golden ST harness for the PyTorch theoretical-path migration.

Walks the ascendc-kernelgen-data ``npu_benchmark`` workloads (level1..level4),
traces each golden ``Model`` through the theoretical pipeline
(PyTorch -> TS-MIR -> roofline) and emits a per-case report.

Design notes
------------
* Torch-gated: if torch is not importable the harness exits cleanly (no-op) so
  it can live in the repo without breaking torch-free CI / lint runs.
* Per-case resilience: a failure on one workload is recorded and the harness
  continues (the migration intentionally skips ops it cannot yet model).
* Meta-tensor tracing: golden inputs are real tensors; for tracing they are
  converted to meta tensors (shape/dtype preserved, no data) which is what the
  ``export`` frontend expects.
* Path: model -> adaptor nodes -> TS-MIR/LogicalGraph -> theoretical evaluation
  -> OperatorResult. The legacy ``KernelIR``/``backend_entity_build`` path is
  intentionally NOT used here.

Usage
-----
    python scripts/validation/theoretical/pytorch_golden_st.py \
        --golden-root /path/to/ascendc-kernelgen-data/npu_benchmark \
        --accelerator core/config/arc_config/910B3/910B3.yaml \
        --out output/st/pytorch_theoretical_golden.json
"""

from __future__ import annotations

import argparse
import inspect
import importlib.util
import json
import os
import re
import sys
import traceback
from pathlib import Path

# --------------------------------------------------------------------------- #
# Repo bootstrap
# --------------------------------------------------------------------------- #
REPO_ROOT = str(Path(__file__).resolve().parents[3])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

GOLDEN_MODEL_RE = re.compile(r"^(?P<idx>\d+)_(?P<name>.+)\.py$")


def _log(msg: str) -> None:
    print(msg, flush=True)


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Golden workload discovery
# --------------------------------------------------------------------------- #
def discover_golden_models(golden_root: str):
    """Yield golden workloads, excluding archived ``*_old.py`` references."""
    found = []
    if not os.path.isdir(golden_root):
        return found
    for level in sorted(os.listdir(golden_root)):
        level_dir = os.path.join(golden_root, level)
        if not os.path.isdir(level_dir):
            continue
        for fname in sorted(os.listdir(level_dir)):
            m = GOLDEN_MODEL_RE.match(fname)
            if not m or m.group("name").lower().endswith("_old"):
                continue
            stem = m.group("name")
            py_path = os.path.join(level_dir, fname)
            json_path = os.path.join(level_dir, f"{m.group('idx')}_{stem}.json")
            if not os.path.exists(json_path):
                continue
            found.append((level, stem, py_path, json_path))
    return found


def load_golden_module(py_path: str, stem: str):
    mod_name = f"_golden_{stem}"
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def get_golden_case_inputs(mod, case_idx: int):
    # 惰性构造：golden 的 get_input_groups 支持 case_idx 时只造被请求的 case，
    # 避免为 1 个 case 生成全部 case 的随机张量（大 shape 时数十秒级）。
    try:
        input_groups = mod.get_input_groups(case_idx)  # List[List[Tensor]]
    except TypeError:
        input_groups = mod.get_input_groups()
    if case_idx >= len(input_groups):
        case_idx = 0
    return list(input_groups[case_idx])


def _case_inputs_from_json(json_path, case_idx: int, torch, mod):
    """Build case inputs from the golden JSON aligned by MODEL SIGNATURE NAMES.

    按 forward + __init__ 的参数名对齐 json 条目（与 json 排列顺序无关）：
    tensor 条目 -> torch.empty(shape, dtype, device="meta")，attr 条目 -> value；
    json 缺失的参数以 None 占位（走模型默认语义，模型对 None 敏感时会在
    export 阶段失败并被调用方回退到真实张量路径）。
    若 json 条目名对不上任何签名参数（打包参数结构等），抛 ValueError
    让调用方回退 prepare_golden_case。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]
    case = cases[case_idx if case_idx < len(cases) else 0]
    by_name = {inp["name"]: inp for inp in case["inputs"]}

    model_cls = mod.Model
    init_params = _call_params(model_cls.__init__, skip_self=True)
    forward_params = _forward_params(model_cls.forward)
    allowed = {p.name for p in init_params + forward_params}
    orphans = sorted(set(by_name) - allowed)
    if orphans:
        raise ValueError(f"json entries not aligned to model signature: {orphans}")

    dtype_map = {
        "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16,
        "int8": torch.int8, "int16": torch.int16, "int32": torch.int32,
        "int64": torch.int64, "uint8": torch.uint8, "bool": torch.bool,
    }

    def build(param):
        inp = by_name.get(param.name)
        if inp is None:
            if param.default is not inspect.Parameter.empty:
                return param.default
            return None
        if inp.get("type") == "tensor" and inp.get("shape") is not None:
            dt = dtype_map.get(inp.get("dtype"), torch.float32)
            return torch.empty(tuple(inp["shape"]), dtype=dt, device="meta")
        return inp.get("value")

    forward_vals = [build(p) for p in forward_params]
    init_vals = [build(p) for p in init_params]
    case_inputs = forward_vals + init_vals
    model, forward_inputs = instantiate_golden_model(mod, case_inputs)
    return model, [_to_meta_input(value, torch) for value in forward_inputs]


def prepare_meta_case(mod, case_idx: int, torch, json_path: str):
    """Instantiate the model and return meta forward inputs from the JSON only.

    Does NOT call golden get_input_groups (no random-number generation).
    Some goldens transform JSON entries inside get_input_groups (e.g. wrap a
    weight tensor into a list); such cases fail at export and the caller falls
    back to prepare_golden_case with real tensors.
    """
    return _case_inputs_from_json(json_path, case_idx, torch, mod)


def instantiate_golden_model(mod, case_inputs: list):
    """Instantiate a golden Model and return the forward-argument slice.

    Kernelgen level3 conv modules place constructor attributes after the real
    tensor input in ``get_input_groups()``. Level4 modules usually put all
    values directly in ``forward``. Split by the declared signatures instead of
    assuming every input group item is a tensor or a forward argument.
    """
    model_cls = mod.Model
    init_params = _call_params(model_cls.__init__, skip_self=True)
    forward_params = _forward_params(model_cls.forward)
    forward_vararg = _forward_vararg(model_cls.forward)
    forward_count = len(forward_params)
    init_count = len(init_params)

    if init_count:
        init_args = case_inputs[forward_count:forward_count + init_count]
        forward_inputs = case_inputs[:forward_count]
    else:
        init_args = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        forward_inputs = case_inputs
    model = model_cls(*init_args)
    prepare_for_trace = getattr(model, "prepare_for_trace", None)
    if callable(prepare_for_trace):
        prepare_for_trace(*forward_inputs)
    return (
        _wrap_exportable_model(
            model, forward_params, len(forward_inputs),
            forward_vararg=forward_vararg,
        ),
        forward_inputs,
    )


def make_meta_inputs(mod, case_idx: int, torch):
    """Build a meta-preserving forward-input list for the given case index."""
    case_inputs = get_golden_case_inputs(mod, case_idx)
    _, forward_inputs = instantiate_golden_model(mod, case_inputs)
    return [_to_meta_input(value, torch) for value in forward_inputs]


def prepare_golden_case(mod, case_idx: int, torch):
    """Return ``(model, sample_inputs)`` for one golden case.

    sample_inputs keep the golden's real tensor values: the legacy/concrete-trace
    fallback needs real values to resolve data-dependent branches
    (.item()/indexing); meta-ized inputs would fabricate empty (0-element)
    branches for varlen/recurrent goldens. Use ``make_meta_inputs`` when only
    shape/dtype are needed.
    """
    case_inputs = get_golden_case_inputs(mod, case_idx)
    model, forward_inputs = instantiate_golden_model(mod, case_inputs)
    return model, list(forward_inputs)


def _call_params(fn, skip_self: bool) -> list:
    params = list(inspect.signature(fn).parameters.values())
    if skip_self and params and params[0].name == "self":
        params = params[1:]
    return [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]


def _forward_params(fn) -> list:
    params = list(inspect.signature(fn).parameters.values())
    if params and params[0].name == "self":
        params = params[1:]
    return [
        p for p in params
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]


def _forward_vararg(fn):
    """Return the ``*args`` parameter declared by ``fn``, if any."""
    params = list(inspect.signature(fn).parameters.values())
    return next(
        (p for p in params if p.kind is inspect.Parameter.VAR_POSITIONAL),
        None,
    )


def _wrap_exportable_model(
    model, forward_params: list, n_inputs: int = None, forward_vararg=None,
):
    """Wrap keyword-only golden forwards into a positional export surface.

    The wrapper only declares the parameters actually provided by the input
    group (a prefix of the forward signature); the remaining forward
    parameters fall back to their defaults. For a golden that declares
    ``*args``, the wrapper exposes every concrete input as a fixed positional
    argument and forwards the tail to the variadic parameter. This gives
    torch.export a stable signature while preserving the golden call contract.
    """
    import torch.nn as nn

    positional_params = [
        p for p in forward_params
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    keyword_only_params = [
        p for p in forward_params
        if p.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    if forward_vararg is not None and keyword_only_params:
        raise TypeError(
            "golden forward signatures combining *args with keyword-only "
            "inputs are not supported"
        )

    n_total = len(forward_params)
    if forward_vararg is not None:
        n = n_total if n_inputs is None else max(0, int(n_inputs))
    else:
        n = n_total if n_inputs is None else max(0, min(int(n_inputs), n_total))
    args = ", ".join(f"x{i}" for i in range(n))
    call_parts = []
    fixed_count = min(n, len(forward_params))
    for i, param in enumerate(forward_params[:fixed_count]):
        if param.kind is inspect.Parameter.KEYWORD_ONLY:
            call_parts.append(f"{param.name}=x{i}")
        else:
            call_parts.append(f"x{i}")
    if forward_vararg is not None:
        call_parts.extend(f"x{i}" for i in range(len(positional_params), n))
    call = ", ".join(call_parts)
    if args:
        code = f"def forward(self, {args}):\n    return self.inner({call})"
    else:
        code = "def forward(self):\n    return self.inner()"
    ns = {}
    exec(code, ns)

    class _GoldenExportWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

    _GoldenExportWrapper.forward = ns["forward"]
    return _GoldenExportWrapper(model)


def _to_meta_input(value, torch):
    if torch.is_tensor(value):
        return torch.empty(tuple(value.shape), dtype=value.dtype, device="meta")
    if isinstance(value, list):
        return [_to_meta_input(item, torch) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_meta_input(item, torch) for item in value)
    return value


# --------------------------------------------------------------------------- #
# Per-model run
# --------------------------------------------------------------------------- #
def run_one(model, sample_inputs, accelerator: str, frontend: str, strict: bool,
            fallback_to_legacy_fx: bool = True):
    """Run pt_to_roofline and return (result, frontend_report, error)."""
    from core.common.backend_config import BackendConfig
    from core.frontend.adaptor.pytorch.pipeline import TheoFrontendConfig, pt_to_roofline

    result = pt_to_roofline(
        model_fn=model,
        sample_inputs=sample_inputs,
        backend_config=BackendConfig(accelerator=accelerator),
        theo_frontend_config=TheoFrontendConfig(
            frontend=frontend, strict=strict,
            fallback_to_legacy_fx=fallback_to_legacy_fx,
        ),
    )
    report = getattr(result, "frontend_report", {}) or {}
    return result, report, None


def summarize_report(report: dict) -> dict:
    """Compact the frontend_report into stable fields for the JSON output."""
    return {
        "frontend": report.get("frontend"),
        "fallback_from": report.get("fallback_from"),
        "decomposition": report.get("decomposition"),
        "compute_nodes": report.get("compute_nodes"),
        "node_infos": report.get("node_infos"),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--golden-root",
        default=os.environ.get(
            "KERNELGEN_GOLDEN_ROOT",
            "/Users/wangxingkai/PycharmProjects/ascendc-kernelgen-data/npu_benchmark",
        ),
        help="Root directory of the npu_benchmark golden workloads.",
    )
    parser.add_argument(
        "--accelerator",
        default="core/config/arc_config/910B3/910B3.yaml",
        help="Accelerator config yaml (resolved relative to repo root if not absolute).",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(REPO_ROOT, "output", "st", "pytorch_theoretical_golden.json"),
        help="Output JSON report path.",
    )
    parser.add_argument("--frontend", default="export", choices=["export", "legacy_fx"])
    parser.add_argument("--all-cases", action="store_true",
                        help="Run every JSONL case per model (default: first case only).")
    parser.add_argument("--levels", default="",
                        help="Comma-separated levels to run, e.g. level3,level4 (default: all).")
    args = parser.parse_args(argv)

    if not _torch_available():
        _log("[golden-st] torch is not importable in this environment -> no-op exit (0).")
        _log("[golden-st] install torch + torch_npu and re-run to execute the golden suite.")
        return 0

    import torch

    accelerator = args.accelerator
    if not os.path.isabs(accelerator):
        accelerator = os.path.join(REPO_ROOT, accelerator)

    wanted_levels = {lv.strip() for lv in args.levels.split(",") if lv.strip()}

    models = discover_golden_models(args.golden_root)
    if wanted_levels:
        models = [m for m in models if m[0] in wanted_levels]

    _log(f"[golden-st] discovered {len(models)} golden models under {args.golden_root}")
    _log(f"[golden-st] accelerator={accelerator} frontend={args.frontend} strict=True")

    records = []
    stats = {"total": 0, "ok": 0, "error": 0, "unmapped": 0, "by_level": {}}

    for level, stem, py_path, json_path in models:
        # How many cases to run?
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                case_count = sum(1 for line in f if line.strip())
        except Exception:
            case_count = 1
        case_indexes = range(case_count) if args.all_cases else (0,)

        for case_idx in case_indexes:
            stats["total"] += 1
            stats.setdefault("by_level", {}).setdefault(level, {"total": 0, "ok": 0, "error": 0})
            stats["by_level"][level]["total"] += 1
            rec = {
                "level": level,
                "name": stem,
                "case": case_idx,
                "status": "error",
                "latency": None,
                "report": None,
                "error": None,
            }
            try:
                mod = load_golden_module(py_path, stem)
                # 快路径：JSON 直构 meta 输入（跳过 golden 随机数生成）跑 export。
                # export 失败（含 golden 对 JSON 输入做变换导致 meta 输入不匹配的
                # 情况）才退回真实张量路径（原 shape，走 export+legacy fallback）。
                try:
                    model, meta_inputs = prepare_meta_case(mod, case_idx, torch, json_path)
                    result, report, err = run_one(
                        model, meta_inputs, accelerator, args.frontend, True,
                        fallback_to_legacy_fx=False,
                    )
                    if err is not None:
                        raise RuntimeError(err)
                except Exception:
                    model, sample_inputs = prepare_golden_case(mod, case_idx, torch)
                    result, report, err = run_one(
                        model, sample_inputs, accelerator, args.frontend, True
                    )
                    if err is not None:
                        raise RuntimeError(err)
                rec["status"] = "ok"
                rec["latency"] = getattr(result, "latency", None)
                rec["report"] = summarize_report(report)
                stats["ok"] += 1
                stats["by_level"][level]["ok"] += 1
            except Exception as exc:
                rec["status"] = "error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                stats["error"] += 1
                stats["by_level"][level]["error"] += 1
                etype = type(exc).__name__
                if "ValueError" in etype or "unmapped" in str(exc).lower():
                    stats["unmapped"] += 1
            records.append(rec)

    # Write report
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    report_doc = {
        "golden_root": args.golden_root,
        "accelerator": os.path.relpath(accelerator, REPO_ROOT) if not os.path.isabs(args.accelerator) else args.accelerator,
        "frontend": args.frontend,
        "strict": True,
        "stats": stats,
        "records": records,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report_doc, f, ensure_ascii=False, indent=2)

    _log(f"[golden-st] total={stats['total']} ok={stats['ok']} error={stats['error']} "
         f"unmapped={stats['unmapped']}")
    for lv, lv_stats in sorted(stats["by_level"].items()):
        _log(f"  {lv}: ok={lv_stats['ok']} error={lv_stats['error']} / {lv_stats['total']}")
    _log(f"[golden-st] report written to {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        _log("[golden-st] interrupted")
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
