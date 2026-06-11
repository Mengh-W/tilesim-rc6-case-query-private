"""ATK_CIDA golden-source adapter for PyTorch roofline simulation.

This module executes only the Python golden logic under ``BaseApi.__call__``.
It installs lightweight ATK stubs, loads golden files, builds inputs from the
case JSON files, wraps ``InputDataset.kwargs`` as a normal callable, and feeds
that callable to the existing PyTorch -> KernelIR -> THEO roofline pipeline.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class GoldenCaseResult:
    api_type: str
    file: str
    case_id: Any = None
    status: str = "unknown"
    latency: float | None = None
    aic_time: float | None = None
    aiv_time: float | None = None
    component_latency: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    input_shapes: list[tuple[int, ...]] = field(default_factory=list)


class _InputDataset:
    def __init__(self, kwargs=None):
        self.kwargs = kwargs or {}


class _BaseApi:
    device = "cpu"

    def __init__(self, *args, **kwargs):
        self.device = "cpu"


class _AclnnBaseApi(_BaseApi):
    pass


class _TensorPtr:
    pass


class _AclScalar:
    def __init__(self, value=None):
        self.value = value


class _AclFormat:
    ACL_FORMAT_ND = "ND"
    ACL_FORMAT_FRACTAL_NZ = "FRACTAL_NZ"
    ACL_FORMAT_NCL = "NCL"


class _AclDataType:
    pass


class _AclTensor:
    pass


class _AclTensorStruct:
    pass


class _AclTensorlistStruct:
    pass


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        value = type(name, (), {})
        setattr(self, name, value)
        return value


def install_atk_stubs() -> dict[str, type]:
    """Install enough ATK modules to import golden executor files."""
    registry: dict[str, type] = {}

    def register(api_type):
        def deco(cls):
            cls.__atk_api_type__ = api_type
            registry[api_type] = cls
            return cls
        return deco

    modules = {
        "atk": _StubModule("atk"),
        "atk.common": _StubModule("atk.common"),
        "atk.common.log": _StubModule("atk.common.log"),
        "atk.common.utils": _StubModule("atk.common.utils"),
        "atk.configs": types.ModuleType("atk.configs"),
        "atk.configs.dataset_config": types.ModuleType("atk.configs.dataset_config"),
        "atk.configs.results_config": types.ModuleType("atk.configs.results_config"),
        "atk.tasks": types.ModuleType("atk.tasks"),
        "atk.tasks.api_execute": types.ModuleType("atk.tasks.api_execute"),
        "atk.tasks.api_execute.base_api": types.ModuleType("atk.tasks.api_execute.base_api"),
        "atk.tasks.api_execute.aclnn_base_api": types.ModuleType("atk.tasks.api_execute.aclnn_base_api"),
        "atk.tasks.backends": types.ModuleType("atk.tasks.backends"),
        "atk.tasks.backends.lib_interface": types.ModuleType("atk.tasks.backends.lib_interface"),
        "atk.tasks.backends.lib_interface.acl_wrapper": types.ModuleType("atk.tasks.backends.lib_interface.acl_wrapper"),
        "atk.tasks.dataset": types.ModuleType("atk.tasks.dataset"),
        "atk.tasks.dataset.base_dataset": types.ModuleType("atk.tasks.dataset.base_dataset"),
        "common": types.ModuleType("common"),
        "common.op_testcase": types.ModuleType("common.op_testcase"),
        "torch_npu": _StubModule("torch_npu"),
        "torch_npu.npu": _StubModule("torch_npu.npu"),
    }
    modules["atk.configs.dataset_config"].InputDataset = _InputDataset
    modules["atk.configs.results_config"].TaskResult = type("TaskResult", (), {})
    modules["atk.tasks.api_execute"].register = register
    modules["atk.tasks.api_execute.base_api"].BaseApi = _BaseApi
    modules["atk.tasks.api_execute.aclnn_base_api"].AclnnBaseApi = _AclnnBaseApi
    acl = modules["atk.tasks.backends.lib_interface.acl_wrapper"]
    acl.AclFormat = _AclFormat
    acl.TensorPtr = _TensorPtr
    acl.AclScalar = _AclScalar
    acl.AclDataType = _AclDataType
    acl.AclTensor = _AclTensor
    acl.AclTensorStruct = _AclTensorStruct
    acl.AclTensorlistStruct = _AclTensorlistStruct
    acl.aclnn = _StubModule("aclnn")
    acl.nnopbase = object
    modules["atk.common.log"].logger = type("Logger", (), {
        "info": staticmethod(lambda *args, **kwargs: None),
        "warning": staticmethod(lambda *args, **kwargs: None),
        "error": staticmethod(lambda *args, **kwargs: None),
    })()
    modules["atk.tasks.dataset.base_dataset"].OpsDataset = type("OpsDataset", (), {})
    modules["common.op_testcase"].OpTestCase = type("OpTestCase", (), {})
    modules["torch_npu"].npu = modules["torch_npu.npu"]
    modules["torch_npu.npu"].set_compile_mode = lambda *args, **kwargs: None

    for name, module in modules.items():
        module.__file__ = f"<{name}>"
        if isinstance(module, _StubModule) or name in {"atk", "common", "torch_npu"}:
            module.__path__ = []
        sys.modules.setdefault(name, module)
    return registry


def _load_module(path: Path, registry: dict[str, type]):
    before = set(registry)
    name = "atk_golden_" + str(abs(hash(str(path))))
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    added = {k: registry[k] for k in set(registry) - before}
    for obj in module.__dict__.values():
        if isinstance(obj, type) and hasattr(obj, "__call__") and hasattr(obj, "__atk_api_type__"):
            added.setdefault(obj.__atk_api_type__, obj)
    return module, added


def _iter_json_cases(directory: Path):
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(data, dict):
            data = [data]
        if isinstance(data, list):
            for case in data:
                if isinstance(case, dict) and "inputs" in case:
                    yield path, case


def _torch_dtype(dtype: str):
    import torch
    key = str(dtype or "fp32").lower()
    return {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float": torch.float32,
        "float32": torch.float32,
        "fp64": torch.float32,
        "float64": torch.float32,
        "double": torch.float32,
        "int64": torch.int64,
        "int32": torch.int32,
        "int": torch.int64,
        "uint8": torch.uint8,
        "bool": torch.bool,
    }.get(key, torch.float32)


def _first_value(value, default=None):
    if isinstance(value, list) and value:
        return value[0]
    if isinstance(value, tuple) and value:
        return value[0]
    if value is None:
        return default
    return value


def _build_tensor(spec: dict, use_meta: bool):
    import torch
    shape = spec.get("shape") or []
    if isinstance(shape, int):
        shape = [shape]
    dtype = _torch_dtype(spec.get("dtype"))
    device = "meta" if use_meta else "cpu"
    return torch.empty(tuple(int(d) for d in shape), dtype=dtype, device=device)


def _build_attr(spec: dict):
    dtype = str(spec.get("dtype") or "").lower()
    value = _first_value(spec.get("range_values"), None)
    if value is None:
        value = _first_value(spec.get("value"), None)
    if dtype in {"int", "int64", "int32"}:
        return int(value if value is not None else 0)
    if dtype in {"float", "fp32", "fp16", "bf16", "double"}:
        return float(value if value is not None else 0.0)
    if dtype in {"bool", "boolean"}:
        return bool(value)
    return value


def _case_inputs(case: dict, max_elements: int, use_meta: bool):
    kwargs = {}
    tensor_names = []
    sample_inputs = []
    total_elements = 0
    raw_inputs = case.get("inputs") or []
    specs = []
    for item in raw_inputs:
        if isinstance(item, list):
            specs.extend(x for x in item if isinstance(x, dict))
        elif isinstance(item, dict):
            specs.append(item)
    for spec in specs:
        name = spec.get("name")
        if not name:
            continue
        kind = str(spec.get("type") or "").lower()
        if kind == "tensor":
            shape = spec.get("shape") or []
            elements = math.prod(shape) if shape else 1
            total_elements += elements
            if total_elements > max_elements:
                raise ValueError(f"skip large case: {total_elements} elements > {max_elements}")
            tensor = _build_tensor(spec, use_meta=use_meta)
            kwargs[name] = tensor
            tensor_names.append(name)
            sample_inputs.append(tensor)
        elif kind == "attr":
            kwargs[name] = _build_attr(spec)
    return kwargs, tensor_names, sample_inputs


def _make_model(api_cls: type, base_kwargs: dict, tensor_names: list[str]) -> Callable:
    def model(*tensors):
        kwargs = dict(base_kwargs)
        for name, tensor in zip(tensor_names, tensors):
            kwargs[name] = tensor
        api = api_cls()
        api.device = "cpu"
        return api(_InputDataset(kwargs), False)
    return model


def _is_normal_api(api_type: str, cls: type) -> bool:
    lowered = api_type.lower()
    name = cls.__name__.lower()
    if "abnormal" in lowered or lowered.endswith("_ab") or "abnormal" in name:
        return False
    return True


def _component_latency_from_result(pred) -> dict[str, float]:
    return {
        "CUBE": getattr(pred, "aic_cube_time", 0.0),
        "MTE1": getattr(pred, "aic_mte1_time", 0.0),
        "MTE2": getattr(pred, "aic_mte2_time", 0.0),
        "FIXPIPE": getattr(pred, "aic_fixpipe_time", 0.0),
        "VEC": getattr(pred, "aiv_vec_time", 0.0),
        "MTE2_AIV": getattr(pred, "aiv_mte2_time", 0.0),
        "MTE3": getattr(pred, "aiv_mte3_time", 0.0),
        "AIC_MEM_ACCESS": getattr(pred, "aic_mte1_time", 0.0) + getattr(pred, "aic_mte2_time", 0.0),
        "AIV_MEM_ACCESS": getattr(pred, "aiv_mte2_time", 0.0) + getattr(pred, "aiv_mte3_time", 0.0),
    }


def write_results_csv(results: list[GoldenCaseResult], output_csv: str | Path):
    """Write golden simulation results in a flat CSV format."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    component_keys = ["CUBE", "MTE1", "MTE2", "FIXPIPE", "VEC", "MTE2_AIV", "MTE3", "AIC_MEM_ACCESS", "AIV_MEM_ACCESS"]
    fieldnames = [
        "golden_file",
        "api_type",
        "case_id",
        "status",
        "latency_us",
        "aic_time_us",
        "aiv_time_us",
        *[f"component_{key}_us" for key in component_keys],
        "input_shapes",
        "error",
    ]
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            row = {
                "golden_file": res.file,
                "api_type": res.api_type,
                "case_id": res.case_id,
                "status": res.status,
                "latency_us": res.latency,
                "aic_time_us": res.aic_time,
                "aiv_time_us": res.aiv_time,
                "input_shapes": json.dumps([list(s) for s in res.input_shapes], ensure_ascii=False),
                "error": res.error,
            }
            for key in component_keys:
                row[f"component_{key}_us"] = res.component_latency.get(key)
            writer.writerow(row)


def run_golden_tree(
    root: str | Path,
    limit: int | None = None,
    cases_per_api: int = 1,
    strict: bool = False,
    accelerator: str = "core/config/arc_config/910B4/910B4.yaml",
    max_elements: int = 20_000_000,
    use_meta: bool = False,
) -> list[GoldenCaseResult]:
    """Run roofline prediction for discoverable golden cases under ``root``."""
    registry = install_atk_stubs()
    root = Path(root)
    results: list[GoldenCaseResult] = []
    processed = 0

    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    for py_file in sorted(root.rglob("*.py")):
        if py_file.name.endswith("_testcase.py"):
            continue
        try:
            _, apis = _load_module(py_file, registry)
        except Exception as exc:
            results.append(GoldenCaseResult(api_type="", file=str(py_file), status="import_error", error=str(exc)))
            continue
        if not apis:
            continue
        cases = list(_iter_json_cases(py_file.parent))
        for api_type, cls in sorted(apis.items()):
            if not _is_normal_api(api_type, cls):
                continue
            matched = [case for _, case in cases if case.get("api_type") == api_type]
            if not matched:
                continue
            for case in matched[:cases_per_api]:
                result = GoldenCaseResult(api_type=api_type, file=str(py_file), case_id=case.get("id"))
                try:
                    kwargs, tensor_names, sample_inputs = _case_inputs(case, max_elements=max_elements, use_meta=use_meta)
                    result.input_shapes = [tuple(t.shape) for t in sample_inputs]
                    model = _make_model(cls, kwargs, tensor_names)
                    pred = pt_to_roofline(
                        model_fn=model,
                        sample_inputs=sample_inputs,
                        op_name=f"{api_type}_{case.get('id', 'case')}",
                        accelerator=accelerator,
                        strict=strict,
                    )
                    result.status = "ok"
                    result.latency = pred.latency
                    result.aic_time = pred.aic_time
                    result.aiv_time = pred.aiv_time
                    result.component_latency = _component_latency_from_result(pred)
                except Exception as exc:
                    result.status = "error"
                    result.error = str(exc).splitlines()[-1][:500]
                results.append(result)
                processed += 1
                if limit is not None and processed >= limit:
                    return results
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run tilesim THEO roofline over ATK_CIDA golden sources.")
    parser.add_argument("--root", required=True, help="ATK_CIDA Aclnn root or subdirectory")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--cases-per-api", type=int, default=1)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--accelerator", default="core/config/arc_config/910B4/910B4.yaml")
    parser.add_argument("--max-elements", type=int, default=20_000_000)
    parser.add_argument("--meta-inputs", action="store_true", help="Use meta tensors to avoid allocation.")
    parser.add_argument(
        "--output-csv",
        default="golden_theo_results.csv",
        help="CSV path for simulation results (default: ./golden_theo_results.csv).",
    )
    args = parser.parse_args(argv)

    results = run_golden_tree(
        root=args.root,
        limit=args.limit,
        cases_per_api=args.cases_per_api,
        strict=args.strict,
        accelerator=args.accelerator,
        max_elements=args.max_elements,
        use_meta=args.meta_inputs,
    )
    for res in results:
        if res.status == "ok":
            print(f"OK {res.api_type} case={res.case_id} latency={res.latency:.4f}us shapes={res.input_shapes}")
        else:
            print(f"{res.status.upper()} {res.api_type} case={res.case_id} file={res.file} error={res.error}")
    ok = sum(1 for r in results if r.status == "ok")
    if args.output_csv:
        write_results_csv(results, args.output_csv)
        print(f"WROTE CSV {args.output_csv}")
    print(f"SUMMARY total={len(results)} ok={ok} failed={len(results) - ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
