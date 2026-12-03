"""golden-source adapter for PyTorch roofline simulation.

This module executes only the Python golden logic under ``BaseApi.__call__``.
It installs lightweight ATK stubs, loads golden files, builds inputs from the
case JSON files, wraps ``InputDataset.kwargs`` as a normal callable, and feeds
that callable to the existing PyTorch -> KernelIR -> THEO roofline pipeline.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import inspect
import importlib.machinery
import importlib.util
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

if not hasattr(torch, "uint16"):
    torch.uint16 = torch.int32
if not hasattr(torch, "uint32"):
    torch.uint32 = torch.int64
if not hasattr(torch, "uint64"):
    torch.uint64 = torch.int64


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
    modeling_mode: str = "unknown"
    skipped_ops: list[str] = field(default_factory=list)


class _InputDataset:
    def __init__(self, kwargs=None):
        self.kwargs = kwargs or {}
        self.args = []


class _CaseConfig:
    id = None


class _TaskResult:
    def __init__(self):
        self.case_config = _CaseConfig()
        self.output_info_list = []


class _Backend:
    def convert_input_data(self, value, index=None, name=None):
        return [value]

    def convert_output_data(self, value, index=None):
        return [value]


class _OpsDataset:
    @staticmethod
    def seed_everything(*args, **kwargs):
        return None


class _Logger:
    def get_logger(self):
        return self

    @staticmethod
    def info(*args, **kwargs):
        return None

    @staticmethod
    def warning(*args, **kwargs):
        return None

    @staticmethod
    def error(*args, **kwargs):
        return None


class _BaseApi:
    device = "cpu"

    def __init__(self, *args, **kwargs):
        self.device = "cpu"
        self.device_id = 0
        self.task_result = args[0] if args else _TaskResult()
        self.backend = args[1] if len(args) > 1 else _Backend()
        self.api_name = None
        self.output = None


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


class _AclSysParamOptTypes:
    ACL_OPT_DETERMINISTIC = 1


class _AclOptDeterministicTypes:
    ACL_OPT_DETERMINISTIC_ENABLE = 1


class _AclrtMemcpyKind:
    ACL_MEMCPY_HOST_TO_DEVICE = 0
    ACL_MEMCPY_DEVICE_TO_HOST = 1
    ACL_MEMCPY_DEVICE_TO_DEVICE = 2


class _AclrtMemMallocPolicy:
    ACL_MEM_MALLOC_HUGE_FIRST = 0


class _ACLRuntimeError(RuntimeError):
    pass


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        value = type(name, (), {})
        setattr(self, name, value)
        return value


def _bbox_overlaps(bboxes, gtboxes, mode="iou", aligned=False, eps=1):
    """Small torch-only replacement for mmcv.ops.bbox_overlaps used by golden import."""
    if aligned:
        lt = torch.maximum(bboxes[:, :2], gtboxes[:, :2])
        rb = torch.minimum(bboxes[:, 2:], gtboxes[:, 2:])
        wh = (rb - lt).clamp(min=0)
        overlap = wh[:, 0] * wh[:, 1]
        area1 = ((bboxes[:, 2] - bboxes[:, 0]).clamp(min=0) *
                 (bboxes[:, 3] - bboxes[:, 1]).clamp(min=0))
        area2 = ((gtboxes[:, 2] - gtboxes[:, 0]).clamp(min=0) *
                 (gtboxes[:, 3] - gtboxes[:, 1]).clamp(min=0))
    else:
        lt = torch.maximum(bboxes[:, None, :2], gtboxes[None, :, :2])
        rb = torch.minimum(bboxes[:, None, 2:], gtboxes[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        overlap = wh[..., 0] * wh[..., 1]
        area1 = ((bboxes[:, 2] - bboxes[:, 0]).clamp(min=0) *
                 (bboxes[:, 3] - bboxes[:, 1]).clamp(min=0))[:, None]
        area2 = ((gtboxes[:, 2] - gtboxes[:, 0]).clamp(min=0) *
                 (gtboxes[:, 3] - gtboxes[:, 1]).clamp(min=0))[None, :]
    union = area1 + area2 - overlap
    if mode == "iof":
        union = area1
    return overlap / (union + eps)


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
        "tensorflow": _StubModule("tensorflow"),
        "mmcv": _StubModule("mmcv"),
        "mmcv.ops": types.ModuleType("mmcv.ops"),
        "torch_npu": _StubModule("torch_npu"),
        "torch_npu.npu": _StubModule("torch_npu.npu"),
    }
    modules["atk.configs.dataset_config"].InputDataset = _InputDataset
    modules["atk.configs.results_config"].TaskResult = _TaskResult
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
    acl.pointer = lambda *args, **kwargs: None
    acl.AclnnStatus = type("AclnnStatus", (), {})
    acl.Uint64 = int
    acl.Int64 = int
    acl.AclIntArray = list
    acl.ctypes = types.SimpleNamespace()
    acl.aclnn = _StubModule("aclnn")
    acl.ascendcl = _StubModule("ascendcl")
    acl.nnopbase = object
    acl.OpExecutor = type("OpExecutor", (), {})
    acl.AclSysParamOptTypes = _AclSysParamOptTypes
    acl.AclOptDeterministicTypes = _AclOptDeterministicTypes
    acl.AclrtMemcpyKind = _AclrtMemcpyKind
    acl.AclrtMemMallocPolicy = _AclrtMemMallocPolicy
    acl.check_signature_type_diff = lambda *args, **kwargs: None
    acl.check_signature_type_diff_and_relist = lambda *args, **kwargs: None
    acl.TORCH_TO_ACLTYPE = {}
    acl.ACLRuntimeError = _ACLRuntimeError
    modules["atk.common.log"].logger = _Logger()
    modules["atk.common.log"].Logger = _Logger
    modules["atk.tasks.dataset.base_dataset"].OpsDataset = _OpsDataset
    modules["common.op_testcase"].OpTestCase = type("OpTestCase", (), {})
    modules["mmcv"].ops = modules["mmcv.ops"]
    modules["mmcv.ops"].bbox_overlaps = _bbox_overlaps
    modules["torch_npu"].npu = modules["torch_npu.npu"]
    modules["torch_npu.npu"].set_compile_mode = lambda *args, **kwargs: None

    for name, module in modules.items():
        module.__file__ = f"<{name}>"
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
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
        "int16": torch.int32,
        "int": torch.int64,
        "int64_t": torch.int64,
        "uint8": torch.uint8,
        "uint16": torch.int32,
        "uint32": torch.int64,
        "uint64": torch.int64,
        "bool": torch.bool,
        "complex64": torch.float32,
        "complex128": torch.float32,
    }.get(key, torch.float32)


def _first_value(value, default=None):
    if isinstance(value, list) and value:
        return value[0]
    if isinstance(value, tuple) and value:
        return value[0]
    if value is None:
        return default
    return value


def _build_tensor(spec: dict):
    shape = spec.get("shape") or []
    if isinstance(shape, int):
        shape = [shape]
    dtype = _torch_dtype(spec.get("dtype"))
    return torch.empty(tuple(int(d) for d in shape), dtype=dtype, device="meta")


def _build_attr(spec: dict):
    dtype = str(spec.get("dtype") or "").lower()
    value = _first_value(spec.get("range_values"), None)
    if value is None:
        value = _first_value(spec.get("value"), None)
    if dtype in {"int", "int64", "int32", "int64_t", "int32_t"}:
        return _ScalarInt(value if value is not None else 0)
    if dtype in {"float", "fp32", "fp16", "bf16", "double", "fp64", "float64"}:
        return _ScalarFloat(value if value is not None else 0.0)
    if dtype in {"complex64", "complex128"}:
        return _ScalarComplex(value if value is not None else 0)
    if dtype in {"bool", "boolean"}:
        return bool(value)
    return value


class _ScalarFloat(float):
    def item(self):
        return float(self)


class _ScalarInt(int):
    def item(self):
        return int(self)


class _ScalarComplex(complex):
    def item(self):
        return complex(self)


def _build_scalar(spec: dict):
    value = _build_attr(spec)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return _ScalarInt(value)
    if isinstance(value, float):
        return _ScalarFloat(value)
    if isinstance(value, complex):
        return _ScalarComplex(value)
    return value


def _case_inputs(case: dict):
    kwargs = {}
    tensor_names = []
    sample_inputs = []
    tuple_attrs: dict[str, list[Any]] = {}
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
            tensor = _build_tensor(spec)
            kwargs[name] = tensor
            tensor_names.append(name)
            sample_inputs.append(tensor)
        elif kind == "attr":
            kwargs[name] = _build_attr(spec)
        elif kind in {"attr_tuple", "attrs"}:
            tuple_attrs.setdefault(name, []).append(_build_attr(spec))
        elif kind == "scalar":
            kwargs[name] = _build_scalar(spec)
    for name, values in tuple_attrs.items():
        kwargs[name] = tuple(values)
    return kwargs, tensor_names, sample_inputs


_API_NAME_OVERRIDES = {
    "execute_cummin": "torch.cummin",
    "execute_aclnn_nan_median_dim": "torch.nanmedian",
}


@contextmanager
def _meta_safe_torch_ops():
    orig_to = torch.Tensor.to
    orig_cpu = torch.Tensor.cpu
    orig_item = torch.Tensor.item
    orig_equal = torch.equal

    def meta_to(tensor, *args, **kwargs):
        if tensor.device.type != "meta":
            return orig_to(tensor, *args, **kwargs)
        dtype = kwargs.get("dtype")
        for arg in args:
            if isinstance(arg, torch.dtype):
                dtype = arg
        return torch.empty(tuple(tensor.shape), dtype=dtype or tensor.dtype, device="meta")

    def meta_cpu(tensor, *args, **kwargs):
        if tensor.device.type == "meta":
            return tensor
        return orig_cpu(tensor, *args, **kwargs)

    def meta_item(tensor, *args, **kwargs):
        if tensor.device.type == "meta":
            return 0
        return orig_item(tensor, *args, **kwargs)

    def meta_equal(left, right, *args, **kwargs):
        if torch.is_tensor(left) and left.device.type == "meta":
            return False
        if torch.is_tensor(right) and right.device.type == "meta":
            return False
        return orig_equal(left, right, *args, **kwargs)

    torch.Tensor.to = meta_to
    torch.Tensor.cpu = meta_cpu
    torch.Tensor.item = meta_item
    torch.equal = meta_equal
    try:
        yield
    finally:
        torch.Tensor.to = orig_to
        torch.Tensor.cpu = orig_cpu
        torch.Tensor.item = orig_item
        torch.equal = orig_equal


def _make_api(api_cls: type, api_type: str, case_id=None):
    task_result = _TaskResult()
    task_result.case_config.id = case_id
    attempts = [
        (),
        (task_result,),
        (task_result, _Backend()),
    ]
    for args in attempts:
        try:
            api = api_cls(*args)
            api.api_name = _API_NAME_OVERRIDES.get(api_type, getattr(api, "api_name", None))
            if getattr(api, "output", None) is None:
                api.output = None
            return api
        except TypeError:
            continue
    sig = inspect.signature(api_cls)
    raise TypeError(f"Cannot instantiate {api_cls.__name__} with supported stub args; signature={sig}")


def _reduced_shape(shape, dim=None, keepdim=False):
    shape = list(shape)
    if dim is None:
        return ()
    dim = int(dim)
    if dim < 0:
        dim += len(shape)
    if keepdim:
        shape[dim] = 1
    else:
        shape.pop(dim)
    return tuple(shape)


def _special_shape_only_output(api_type: str, kwargs: dict):
    if api_type == "ascend_function_expand_into_jagged_permute":
        permute = kwargs["permute"]
        return torch.empty((int(kwargs["output_size"]),), dtype=permute.dtype, device="meta")

    if api_type == "function_aclnn_kthvalue":
        self_tensor = kwargs["self"]
        shape = _reduced_shape(self_tensor.shape, kwargs.get("dim"), kwargs.get("keepdim", False))
        values = torch.empty(shape, dtype=self_tensor.dtype, device="meta")
        indices = torch.empty(shape, dtype=torch.int64, device="meta")
        return values, indices

    if api_type == "executor_apply_adam_w_quant":
        var_ref = kwargs["varRef"]
        return torch.empty(tuple(var_ref.shape), dtype=var_ref.dtype, device="meta")

    if api_type == "executor_aclnn_iou_atk":
        bboxes = kwargs["bboxes"]
        gtboxes = kwargs["gtboxes"]
        if kwargs.get("aligned"):
            shape = (bboxes.shape[0], 1)
        else:
            shape = (bboxes.shape[0], gtboxes.shape[0])
        return torch.empty(tuple(int(d) for d in shape), dtype=bboxes.dtype, device="meta")

    return None


def _is_shape_only_fallback(api_type: str) -> bool:
    return api_type in {
        "ascend_function_expand_into_jagged_permute",
        "function_aclnn_kthvalue",
        "executor_apply_adam_w_quant",
        "executor_aclnn_iou_atk",
    }


def _make_model(api_cls: type, api_type: str, base_kwargs: dict, tensor_names: list[str], case_id=None) -> Callable:
    def model(*tensors):
        kwargs = dict(base_kwargs)
        for name, tensor in zip(tensor_names, tensors):
            kwargs[name] = tensor
        special = _special_shape_only_output(api_type, base_kwargs)
        if special is not None:
            return special
        api = _make_api(api_cls, api_type=api_type, case_id=case_id)
        api.device = "cpu"
        input_data = _InputDataset(kwargs)
        with _meta_safe_torch_ops():
            if hasattr(api, "init_by_input_data"):
                api.init_by_input_data(input_data)
            return api(input_data, True)
    return model


def _bound_kwargs(base_kwargs: dict, tensor_names: list[str], tensors: tuple) -> dict:
    kwargs = dict(base_kwargs)
    for name, tensor in zip(tensor_names, tensors):
        kwargs[name] = tensor
    return kwargs


def _reduction_name(value) -> str:
    if isinstance(value, int):
        return ["none", "mean", "sum"][value] if 0 <= value <= 2 else "mean"
    return value or "mean"


def _make_semantic_model(api_type: str, base_kwargs: dict, tensor_names: list[str]) -> Callable | None:
    """Return a meta-friendly model when golden source falls through to allocation-only logic.

    These overrides are intentionally small and only cover APIs whose semantics can be
    expressed by existing PyTorch ops that already map to tilesim THEO operators.
    """
    import torch.nn.functional as F

    if api_type == "ascend_function_expand_into_jagged_permute":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            permute = kwargs["permute"]
            return torch.arange(
                int(kwargs["output_size"]),
                dtype=permute.dtype,
                device=permute.device,
            )
        return model

    if api_type == "function_aclnn_kthvalue":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            return torch.kthvalue(
                kwargs["self"],
                int(kwargs["k"]),
                dim=kwargs.get("dim"),
                keepdim=bool(kwargs.get("keepdim", False)),
            )
        return model

    if api_type == "execute_cummin":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            return torch.cummin(kwargs["self"], dim=int(kwargs["dim"]))
        return model

    if api_type == "execute_aclnn_nan_median_dim":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            return torch.nanmedian(
                kwargs["input"],
                dim=int(kwargs.get("dim", 0)),
                keepdim=bool(kwargs.get("keepdim", False)),
            )
        return model

    if api_type == "executor_apply_adam_w_quant":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            var_ref = kwargs["varRef"]
            grad = kwargs["grad"]
            work = var_ref.to(torch.float32) if var_ref.dtype != torch.float32 else var_ref
            grad_work = grad.to(torch.float32) if grad.dtype != torch.float32 else grad
            m_ref = kwargs["mRef"].to(torch.float32)
            v_ref = kwargs["vRef"].to(torch.float32)
            beta1 = float(kwargs.get("beta1", 0.9))
            beta2 = float(kwargs.get("beta2", 0.999))
            lr = float(kwargs.get("lr", 1e-3))
            eps = float(kwargs.get("eps", 1e-6))
            gnorm_scale = float(kwargs.get("gnormScale", 1.0))
            weight_decay = float(kwargs.get("weightDecay", 0.0))

            scaled_grad = grad_work * gnorm_scale
            m_update = m_ref * beta1 + scaled_grad * (1.0 - beta1)
            v_update = v_ref * beta2 + (scaled_grad * scaled_grad) * (1.0 - beta2)
            denom = torch.sqrt(v_update) + eps
            updated = work - (m_update / denom) * lr
            if weight_decay > 0:
                updated = updated * (1.0 - lr * weight_decay)
            return updated.to(var_ref.dtype) if updated.dtype != var_ref.dtype else updated
        return model

    if api_type == "executor_aclnn_iou_atk":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            bboxes = kwargs["bboxes"].to(torch.float32)
            gtboxes = kwargs["gtboxes"].to(torch.float32)
            eps = float(kwargs.get("eps", 1.0))
            if kwargs.get("aligned"):
                left_top = torch.maximum(bboxes[:, :2], gtboxes[:, :2])
                right_bottom = torch.minimum(bboxes[:, 2:], gtboxes[:, 2:])
                wh = torch.clamp(right_bottom - left_top, min=0)
                inter = wh[:, 0] * wh[:, 1]
                area1 = torch.clamp(bboxes[:, 2] - bboxes[:, 0], min=0) * torch.clamp(bboxes[:, 3] - bboxes[:, 1], min=0)
                area2 = torch.clamp(gtboxes[:, 2] - gtboxes[:, 0], min=0) * torch.clamp(gtboxes[:, 3] - gtboxes[:, 1], min=0)
                out = inter / (area1 + area2 - inter + eps)
                return out[:, None].to(kwargs["bboxes"].dtype)

            left_top = torch.maximum(bboxes[:, None, :2], gtboxes[None, :, :2])
            right_bottom = torch.minimum(bboxes[:, None, 2:], gtboxes[None, :, 2:])
            wh = torch.clamp(right_bottom - left_top, min=0)
            inter = wh[..., 0] * wh[..., 1]
            area1 = torch.clamp(bboxes[:, 2] - bboxes[:, 0], min=0) * torch.clamp(bboxes[:, 3] - bboxes[:, 1], min=0)
            area2 = torch.clamp(gtboxes[:, 2] - gtboxes[:, 0], min=0) * torch.clamp(gtboxes[:, 3] - gtboxes[:, 1], min=0)
            union = area1[:, None] + area2[None, :] - inter + eps
            return (inter / union).to(kwargs["bboxes"].dtype)
        return model

    if api_type == "execute_aclnnMseLoss_atk":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            self_tensor = kwargs["self"].to(torch.float32)
            target_tensor = kwargs["target"].to(torch.float32)
            sq = (self_tensor - target_tensor) * (self_tensor - target_tensor)
            reduction = _reduction_name(kwargs.get("reduction"))
            if reduction == "sum":
                out = sq.sum()
            elif reduction == "none":
                out = sq
            else:
                out = sq.sum() / sq.numel()
            return out.to(kwargs["self"].dtype) if kwargs["target"].dtype == kwargs["self"].dtype else out
        return model

    if api_type == "ascend_method_torch_nn_soft_margin_loss":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            x = kwargs["self"]
            target = kwargs["target"]
            elem = torch.log(torch.exp((x * target) * -1) + 1)
            reduction = _reduction_name(kwargs.get("reduction"))
            if reduction == "sum":
                return elem.sum()
            if reduction == "none":
                return elem
            return elem.sum() / elem.numel()
        return model

    if api_type in {"execute_aclnnGroupedBiasAddGrad_atk", "execute_aclnnGroupedBiasAddGradV2_atk"}:
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            grad_y = kwargs["gradY"]
            src_dtype = grad_y.dtype
            work = grad_y.to(torch.float32) if src_dtype != torch.float32 else grad_y
            if len(work.shape) == 3:
                out = work.sum(1)
            else:
                out = work.sum(0, keepdim=True)
            return out.to(src_dtype) if src_dtype != torch.float32 else out
        return model

    if api_type == "execute_aclnnEqual_atk":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            return torch.eq(kwargs["self"], kwargs["other"]).sum()
        return model

    if api_type == "gdd_function_rms_norm_grad":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            dy = kwargs["dy"]
            x = kwargs["x"]
            rstd = kwargs["rstd"].to(torch.float32)
            gamma = kwargs["gamma"]

            work_dy = dy.to(torch.float32)
            work_x = x.to(torch.float32)
            work_gamma = gamma.to(torch.float32)

            x_rstd = work_x * rstd
            dy_gamma = work_dy * work_gamma
            mean = (dy_gamma * x_rstd).mean(dim=-1, keepdim=True)
            dx = (dy_gamma - x_rstd * mean) * rstd
            dgamma = (work_dy * x_rstd).reshape(-1, gamma.numel()).sum(dim=0).reshape(gamma.shape)
            return dx.to(dy.dtype), dgamma
        return model

    if api_type == "ascend_function_replication_pad3d":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            return F.pad(kwargs["input"], kwargs["padding"], mode="replicate")
        return model

    if api_type == "function_aclnn_adaptive_avg_pool2d":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            return F.adaptive_avg_pool2d(kwargs["input"].to(torch.float32), kwargs["output_size"]).to(kwargs["input"].dtype)
        return model

    if api_type == "function_aclnn_adaptivemaxpool3d":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            output, indices = F.adaptive_max_pool3d(
                kwargs["self"].to(torch.float32), kwargs["output_size"], return_indices=True,
            )
            return output.to(kwargs["self"].dtype), indices.to(torch.int32)
        return model

    if api_type == "ascend_method_torch_nn_MaxPool3D":
        def model(*tensors):
            kwargs = _bound_kwargs(base_kwargs, tensor_names, tensors)
            x = kwargs["self"]
            work = x.to(torch.float32) if x.dtype != torch.float32 else x
            output, indices = F.max_pool3d(
                work,
                kernel_size=kwargs["kernelSize"],
                stride=kwargs["stride"],
                padding=kwargs["padding"] or kwargs["kernelSize"],
                dilation=kwargs["dilation"],
                ceil_mode=kwargs["ceilMode"],
                return_indices=True,
            )
            if x.dtype != torch.float32:
                output = output.to(x.dtype)
            return output, indices.to(torch.int32)
        return model

    return None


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
        "modeling_mode",
        "skipped_ops",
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
                "modeling_mode": res.modeling_mode,
                "skipped_ops": json.dumps(res.skipped_ops, ensure_ascii=False),
                "input_shapes": json.dumps([list(s) for s in res.input_shapes], ensure_ascii=False),
                "error": res.error,
            }
            for key in component_keys:
                row[f"component_{key}_us"] = res.component_latency.get(key)
            writer.writerow(row)


def run_golden_tree(
    root: str | Path,
    cases_per_api: int = 1,
    strict: bool = False,
    accelerator: str = "core/config/arc_config/910B1/910B1.yaml",
) -> list[GoldenCaseResult]:
    """Run roofline prediction for discoverable golden cases under ``root``."""
    registry = install_atk_stubs()
    root = Path(root)
    results: list[GoldenCaseResult] = []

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
                    kwargs, tensor_names, sample_inputs = _case_inputs(case)
                    result.input_shapes = [tuple(t.shape) for t in sample_inputs]
                    semantic_model = _make_semantic_model(api_type, kwargs, tensor_names)
                    model = semantic_model or _make_model(cls, api_type, kwargs, tensor_names, case_id=case.get("id"))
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
                    result.skipped_ops = getattr(pred, "skipped_ops", [])
                    if _is_shape_only_fallback(api_type):
                        result.modeling_mode = "shape_only_fallback"
                    elif semantic_model is not None and result.skipped_ops:
                        result.modeling_mode = "semantic_override_with_skipped_ops"
                    elif semantic_model is not None:
                        result.modeling_mode = "semantic_override"
                    elif not sample_inputs:
                        result.modeling_mode = "no_tensor_inputs"
                    elif result.skipped_ops:
                        result.modeling_mode = "ok_with_skipped_ops"
                    else:
                        result.modeling_mode = "normal"
                except Exception as exc:
                    result.status = "error"
                    result.modeling_mode = "error"
                    result.error = str(exc).splitlines()[-1][:500]
                results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run tilesim THEO roofline over golden sources.")
    parser.add_argument("--root", required=True, help="golden root or subdirectory")
    parser.add_argument("--cases-per-api", type=int, default=1)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--accelerator", default="core/config/arc_config/910B1/910B1.yaml")
    parser.add_argument(
        "--output-csv",
        default="golden_theo_results.csv",
        help="CSV path for simulation results (default: ./golden_theo_results.csv).",
    )
    args = parser.parse_args(argv)

    results = run_golden_tree(
        root=args.root,
        cases_per_api=args.cases_per_api,
        strict=args.strict,
        accelerator=args.accelerator,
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
