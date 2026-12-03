#!/usr/bin/env python3
"""Convert eager golden cases into torch.export-friendly wrappers.

The golden sources usually expose ``BaseApi.__call__(input_data)`` and
read tensors from ``input_data.kwargs``.  That eager-only shape is awkward for
torch.export/Dynamo, whose public entry should be a pure tensor callable.  This
script generates one wrapper per JSON case.  Non-tensor inputs are fixed as
Python constants, tensor inputs become positional ``forward`` arguments, and
shape-dependent control flow is specialized by emitting separate wrappers for
different input-shape signatures.

The generated wrappers import the original golden source at runtime; they do
not modify the original source in place.  Use ``--simulate`` to immediately run the
wrappers through tilesim's PyTorch export frontend.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import pprint
import re
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.frontend.adaptor.pytorch.golden_adapter import (  # noqa: E402
    _InputDataset,
    _case_inputs,
    _is_normal_api,
    _iter_json_cases,
    _load_module,
    _make_api,
    _make_semantic_model,
    _special_shape_only_output,
    install_atk_stubs,
)


DEFAULT_ROOTS = [
    Path("gdd/Aclnn"),
    Path("ascend/Aclnn"),
]


def _dynamo_safe_value(value):
    if isinstance(value, dict):
        return {k: _dynamo_safe_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_dynamo_safe_value(v) for v in value)
    if isinstance(value, list):
        return [_dynamo_safe_value(v) for v in value]
    if type(value).__name__ == "_ScalarFloat":
        return float(value)
    if type(value).__name__ == "_ScalarInt":
        return int(value)
    if type(value).__name__ == "_ScalarComplex":
        return complex(value)
    return value


def _patch_api_globals_for_dynamo(api):
    call = getattr(api, "__call__", None)
    globals_dict = getattr(call, "__globals__", None)
    if isinstance(globals_dict, dict):
        globals_dict.setdefault("print", lambda *args, **kwargs: None)


def _materialize_export_inputs(sample_inputs: list[Any], max_real_input_bytes: int) -> list[Any]:
    import torch

    materialized = []
    for tensor in sample_inputs:
        if not torch.is_tensor(tensor) or tensor.device.type != "meta":
            materialized.append(tensor)
            continue
        numel = 1
        for dim in tensor.shape:
            numel *= int(dim)
        bytes_required = numel * max(tensor.element_size(), 1)
        if bytes_required > max_real_input_bytes:
            materialized.append(tensor)
            continue
        materialized.append(torch.empty(tuple(int(d) for d in tensor.shape), dtype=tensor.dtype))
    return materialized


@dataclass
class ConvertedCase:
    api_type: str
    case_id: Any
    source_file: Path
    json_file: Path
    wrapper_file: Path | None = None
    tensor_names: list[str] = field(default_factory=list)
    input_shapes: list[tuple[int, ...]] = field(default_factory=list)
    shape_signature: str = ""
    has_control_flow: bool = False
    status: str = "generated"
    decomposition: str = "none"
    latency_us: float | None = None
    aic_time_us: float | None = None
    aiv_time_us: float | None = None
    skipped_ops: list[str] = field(default_factory=list)
    error: str | None = None


def _safe_name(value: Any, max_len: int = 80) -> str:
    text = re.sub(r"[^0-9A-Za-z_]+", "_", str(value)).strip("_")
    return (text or "case")[:max_len]


def _stable_id(*parts: Any) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(str(part).encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return h.hexdigest()[:10]


def _json_literal(value: Any) -> str:
    return pprint.pformat(value, width=120, sort_dicts=True)


def _case_shape_signature(tensor_names: list[str], sample_inputs: list[Any]) -> str:
    items = []
    for name, tensor in zip(tensor_names, sample_inputs):
        shape = "x".join(str(int(d)) for d in tensor.shape) or "scalar"
        dtype = str(tensor.dtype).replace("torch.", "")
        items.append(f"{name}:{dtype}[{shape}]")
    return ";".join(items)


def _source_has_control_flow(api_cls: type) -> bool:
    try:
        source = inspect.getsource(api_cls)
    except OSError:
        return False
    patterns = [
        r"\bif\b",
        r"\belif\b",
        r"\bfor\b",
        r"\bwhile\b",
        r"\.shape\b",
        r"\bcase_id\b",
    ]
    return any(re.search(pattern, source) for pattern in patterns)


def _short_error(exc: BaseException, limit: int = 500) -> str:
    headline = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    clues = []
    for line in reversed("".join(lines).splitlines()):
        stripped = line.strip()
        if not stripped or stripped.startswith("Set TORCH_LOGS"):
            continue
        if stripped.startswith("File ") or stripped.startswith("Traceback "):
            continue
        clues.append(stripped)
        if len(clues) >= 2:
            break
    detail = " | ".join(reversed(clues))
    return (headline if not detail or detail in headline else f"{headline} | {detail}")[:limit]


def _wrapper_source(case: dict, source_file: Path, api_type: str, api_class_name: str) -> str:
    case_id = case.get("id", "case")
    return f'''# Auto-generated by examples/api/operator_api/pytorch_examples/convert_eager_to_dynamo.py
# Source: {source_file}
# API: {api_type}
# Case: {case_id}
#
# This file is intentionally a thin per-case wrapper.  It turns the eager
# InputDataset style into a flat tensor-only forward signature for
# torch.export/Dynamo.  Non-tensor JSON inputs are fixed in _CASE.

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path({str(REPO_ROOT)!r})
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.frontend.adaptor.pytorch.golden_adapter import (
    _InputDataset,
    _case_inputs,
    _load_module,
    _make_api,
    _make_semantic_model,
    _special_shape_only_output,
    install_atk_stubs,
)


def _dynamo_safe_value(value):
    if isinstance(value, dict):
        return {{k: _dynamo_safe_value(v) for k, v in value.items()}}
    if isinstance(value, tuple):
        return tuple(_dynamo_safe_value(v) for v in value)
    if isinstance(value, list):
        return [_dynamo_safe_value(v) for v in value]
    if type(value).__name__ in {{"_ScalarFloat"}}:
        return float(value)
    if type(value).__name__ in {{"_ScalarInt"}}:
        return int(value)
    if type(value).__name__ in {{"_ScalarComplex"}}:
        return complex(value)
    return value


def _patch_api_globals_for_dynamo(api):
    call = getattr(api, "__call__", None)
    globals_dict = getattr(call, "__globals__", None)
    if isinstance(globals_dict, dict):
        globals_dict.setdefault("print", lambda *args, **kwargs: None)

_SOURCE_FILE = Path({str(source_file)!r})
_API_TYPE = {api_type!r}
_API_CLASS_NAME = {api_class_name!r}
_CASE = {_json_literal(case)}


def _load_api_class():
    registry = install_atk_stubs()
    _module, apis = _load_module(_SOURCE_FILE, registry)
    cls = apis.get(_API_TYPE)
    if cls is None:
        raise RuntimeError(f"API {{_API_TYPE!r}} was not registered by {{_SOURCE_FILE}}")
    return cls


def sample_inputs():
    _kwargs, _tensor_names, tensors = _case_inputs(_CASE)
    return tensors


def tensor_names():
    _kwargs, names, _tensors = _case_inputs(_CASE)
    return names


def make_model():
    cls = _load_api_class()
    kwargs, names, _tensors = _case_inputs(_CASE)
    kwargs = _dynamo_safe_value(kwargs)
    semantic = _make_semantic_model(_API_TYPE, kwargs, names)
    if semantic is not None:
        return semantic

    api = _make_api(cls, api_type=_API_TYPE, case_id=_CASE.get("id"))
    api.device = "cpu"
    _patch_api_globals_for_dynamo(api)

    def model(*tensors):
        bound = dict(kwargs)
        for name, tensor in zip(names, tensors):
            bound[name] = tensor
        special = _special_shape_only_output(_API_TYPE, bound)
        if special is not None:
            return special
        input_data = _InputDataset(bound)
        if hasattr(api, "init_by_input_data"):
            api.init_by_input_data(input_data)
        return api(input_data, True)

    return model


class DynamoGoldenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._model = make_model()

    def forward(self, *tensors):
        return self._model(*tensors)
'''


def _write_wrapper(out_dir: Path, case: dict, py_file: Path, api_type: str, api_cls: type) -> Path:
    case_id = case.get("id", "case")
    uniq = _stable_id(py_file, api_type, case_id, json.dumps(case, sort_keys=True, default=str))
    file_name = f"{_safe_name(api_type)}__case_{_safe_name(case_id)}__{uniq}.py"
    wrapper_file = out_dir / file_name
    wrapper_file.parent.mkdir(parents=True, exist_ok=True)
    wrapper_file.write_text(_wrapper_source(case, py_file, api_type, api_cls.__name__), encoding="utf-8")
    return wrapper_file


def discover_and_convert(roots: list[Path], output_dir: Path, cases_per_api: int) -> list[ConvertedCase]:
    converted: list[ConvertedCase] = []

    for root in roots:
        for py_file in sorted(root.rglob("*.py")):
            if py_file.name.endswith("_testcase.py"):
                continue
            registry = install_atk_stubs()
            try:
                _module, apis = _load_module(py_file, registry)
            except Exception as exc:
                converted.append(
                    ConvertedCase(
                        api_type="",
                        case_id=None,
                        source_file=py_file,
                        json_file=py_file.parent,
                        status="import_error",
                        error=_short_error(exc),
                    )
                )
                continue

            if not apis:
                continue

            json_cases = list(_iter_json_cases(py_file.parent))
            if not json_cases:
                continue

            for api_type, api_cls in sorted(apis.items()):
                if not _is_normal_api(api_type, api_cls):
                    continue
                matched = [(json_file, case) for json_file, case in json_cases if case.get("api_type") == api_type]
                if not matched:
                    continue

                seen_shapes: set[str] = set()
                emitted = 0
                for json_file, case in matched:
                    if cases_per_api > 0 and emitted >= cases_per_api:
                        break
                    item = ConvertedCase(
                        api_type=api_type,
                        case_id=case.get("id"),
                        source_file=py_file,
                        json_file=json_file,
                        has_control_flow=_source_has_control_flow(api_cls),
                    )
                    try:
                        _kwargs, tensor_names, sample_inputs = _case_inputs(case)
                        item.tensor_names = tensor_names
                        item.input_shapes = [tuple(int(d) for d in tensor.shape) for tensor in sample_inputs]
                        item.shape_signature = _case_shape_signature(tensor_names, sample_inputs)
                        if item.has_control_flow and item.shape_signature in seen_shapes:
                            item.status = "skipped_duplicate_shape"
                            converted.append(item)
                            continue
                        seen_shapes.add(item.shape_signature)
                        item.wrapper_file = _write_wrapper(output_dir, case, py_file, api_type, api_cls)
                        item.status = "generated"
                        emitted += 1
                    except Exception as exc:
                        item.status = "convert_error"
                        item.error = _short_error(exc)
                    converted.append(item)
    return converted


def _make_case_model(item: ConvertedCase):
    registry = install_atk_stubs()
    _module, apis = _load_module(item.source_file, registry)
    api_cls = apis[item.api_type]
    case = json.loads(item.wrapper_file.read_text(encoding="utf-8").split("_CASE = ", 1)[1]) if False else None
    del case
    for json_file, candidate in _iter_json_cases(item.source_file.parent):
        if json_file == item.json_file and candidate.get("api_type") == item.api_type and candidate.get("id") == item.case_id:
            kwargs, tensor_names, sample_inputs = _case_inputs(candidate)
            model = _make_dynamo_model(api_cls, item.api_type, kwargs, tensor_names, case_id=item.case_id)
            return model, sample_inputs
    raise RuntimeError(f"Cannot find JSON case for {item.api_type} case={item.case_id}")


def _make_dynamo_model(api_cls: type, api_type: str, base_kwargs: dict, tensor_names: list[str], case_id=None):
    base_kwargs = _dynamo_safe_value(base_kwargs)
    semantic = _make_semantic_model(api_type, base_kwargs, tensor_names)
    if semantic is not None:
        return semantic

    api = _make_api(api_cls, api_type=api_type, case_id=case_id)
    api.device = "cpu"
    _patch_api_globals_for_dynamo(api)

    def model(*tensors):
        kwargs = dict(base_kwargs)
        for name, tensor in zip(tensor_names, tensors):
            kwargs[name] = tensor
        special = _special_shape_only_output(api_type, kwargs)
        if special is not None:
            return special
        input_data = _InputDataset(kwargs)
        if hasattr(api, "init_by_input_data"):
            api.init_by_input_data(input_data)
        return api(input_data, True)

    return model


def simulate(
    converted: list[ConvertedCase],
    decomposition: str,
    retry_decomposition: str | None,
    strict: bool,
    max_real_input_bytes: int,
):
    from core.arch import ArchName
    from core.arch.target import BuiltinHardwareTarget
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    for item in converted:
        if item.status != "generated":
            continue
        attempts = [decomposition]
        if retry_decomposition and retry_decomposition not in attempts:
            attempts.append(retry_decomposition)
        last_error = None
        for mode in attempts:
            try:
                model, sample_inputs = _make_case_model(item)
                sample_inputs = _materialize_export_inputs(sample_inputs, max_real_input_bytes)
                pred = pt_to_roofline(
                    model_fn=model,
                    sample_inputs=sample_inputs,
                    op_name=f"{item.api_type}_{item.case_id}",
                    strict=strict,
                    decomposition=mode,
                    target=BuiltinHardwareTarget(ArchName.N910B3),
                )
                item.status = "sim_ok"
                item.decomposition = mode
                item.latency_us = pred.latency
                item.aic_time_us = pred.aic_time
                item.aiv_time_us = pred.aiv_time
                item.skipped_ops = list(getattr(pred, "skipped_ops", []))
                item.error = None
                break
            except Exception as exc:
                last_error = exc
        else:
            item.status = "sim_error"
            item.error = _short_error(last_error) if last_error else "unknown error"


def write_report(converted: list[ConvertedCase], csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "status",
        "api_type",
        "case_id",
        "decomposition",
        "source_file",
        "json_file",
        "wrapper_file",
        "tensor_names",
        "input_shapes",
        "shape_signature",
        "has_control_flow",
        "latency_us",
        "aic_time_us",
        "aiv_time_us",
        "skipped_ops",
        "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in converted:
            writer.writerow({
                "status": item.status,
                "api_type": item.api_type,
                "case_id": item.case_id,
                "decomposition": item.decomposition,
                "source_file": str(item.source_file),
                "json_file": str(item.json_file),
                "wrapper_file": str(item.wrapper_file or ""),
                "tensor_names": json.dumps(item.tensor_names, ensure_ascii=False),
                "input_shapes": json.dumps([list(s) for s in item.input_shapes], ensure_ascii=False),
                "shape_signature": item.shape_signature,
                "has_control_flow": item.has_control_flow,
                "latency_us": item.latency_us,
                "aic_time_us": item.aic_time_us,
                "aiv_time_us": item.aiv_time_us,
                "skipped_ops": json.dumps(item.skipped_ops, ensure_ascii=False),
                "error": item.error,
            })


def print_summary(converted: list[ConvertedCase]):
    counts: dict[str, int] = {}
    for item in converted:
        counts[item.status] = counts.get(item.status, 0) + 1
    print("summary:")
    for key in sorted(counts):
        print(f"  {key}: {counts[key]}")
    generated = [x for x in converted if x.status in {"generated", "sim_ok", "sim_error"}]
    with_cf = sum(1 for x in generated if x.has_control_flow)
    print(f"  generated_or_simulated: {len(generated)}")
    print(f"  generated_with_control_flow: {with_cf}")


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        action="append",
        type=Path,
        help="Aclnn root. May be specified multiple times. Defaults to gdd/Aclnn and ascend/Aclnn.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/dynamo_wrappers"),
        help="Directory for generated per-case wrappers.",
    )
    parser.add_argument(
        "--report-csv",
        type=Path,
        default=Path("build/dynamo_wrappers/report.csv"),
        help="CSV report path.",
    )
    parser.add_argument("--cases-per-api", type=int, default=1, help="0 means all cases.")
    parser.add_argument("--simulate", action="store_true", help="Run tilesim pt_to_roofline after conversion.")
    parser.add_argument("--strict", action="store_true", help="Use strict op mapping during simulation.")
    parser.add_argument("--decomposition", default="none", choices=["none", "aten", "core_aten", "custom"])
    parser.add_argument(
        "--max-real-input-bytes",
        type=int,
        default=64 * 1024 * 1024,
        help="Materialize meta sample inputs up to this many bytes to avoid FakeTensor meta .to() failures.",
    )
    parser.add_argument(
        "--retry-decomposition",
        default="aten",
        choices=["none", "aten", "core_aten", "custom"],
        help="Fallback decomposition mode when the first simulation attempt fails.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    roots = args.root or DEFAULT_ROOTS
    converted = discover_and_convert(roots, args.output_dir, args.cases_per_api)
    if args.simulate:
        retry = None if args.retry_decomposition == args.decomposition else args.retry_decomposition
        simulate(
            converted,
            args.decomposition,
            retry_decomposition=retry,
            strict=args.strict,
            max_real_input_bytes=args.max_real_input_bytes,
        )
    write_report(converted, args.report_csv)
    print_summary(converted)
    print(f"wrappers: {args.output_dir}")
    print(f"report: {args.report_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
