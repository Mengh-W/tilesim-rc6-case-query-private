# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

import ast
from typing import Any, Callable

from core.common.entity import DType, MemLoc
from core.frontend.dsl.expr import ExprEvaluator, expr_to_source
from core.frontend.ir.mir.core import Value
from core.frontend.ir.mir.effects import TensorRegion


class RegionLowering:
    """处理 `RegionLowering` 的职责。"""

    def __init__(
        self,
        env: dict[str, Value],
        evaluator: ExprEvaluator,
        fresh_name: Callable[[str], str],
    ):
        """初始化实例。"""
        self.env = env
        self.evaluator = evaluator
        self._fresh_name = fresh_name

    def pipe_view(self, name: str, pipe: Value, args: dict[str, ast.AST]) -> Value:
        """Snapshot the current read binding and reinterpret the slot from its origin."""
        if not pipe.attrs.get("shape"):
            raise ValueError(f"Data pipe {pipe.name} requires a single-slot shape")
        args = {key: arg for key, arg in args.items() if not (isinstance(arg, ast.Constant) and arg.value is None)}
        shape = self._view_dimensions(args["shape"], "shape") if "shape" in args else pipe.attrs["shape"]
        dtype = (self.evaluator.const_or_expr(args["dtype"], fold_constants=True) if "dtype" in args
                 else pipe.attrs["dtype"])
        if isinstance(dtype, str) and dtype:
            resolved = DType.from_str(dtype.upper())
        else:
            resolved = dtype
        if not isinstance(resolved, DType) or resolved is DType.UNDEFINED:
            raise ValueError(f"Invalid pipe view dtype: {dtype!r}")
        attrs = {**pipe.attrs, "workspace_view": True, "shape": shape, "raw_shape": shape, "dtype": dtype}
        if "strides" in args:
            strides = self._view_dimensions(args["strides"], "strides")
            if len(strides) != len(shape):
                raise ValueError("pipe view strides and shape must have the same rank")
            attrs["physical_strides"] = strides
        return Value(name, origin_name=pipe.origin_name, attrs=attrs)

    def _view_dimensions(self, arg: ast.AST, field: str) -> list:
        if isinstance(arg, ast.Name):
            # Shapes and strides may be named tuples containing task indices.
            if arg.id in self.evaluator.dynamic_shape:
                expr = repr(self.evaluator.dynamic_shape[arg.id])
            else:
                expr = self.evaluator.substitute_local_symbols(arg.id)
            arg = ast.parse(expr, mode="eval").body
        if not isinstance(arg, (ast.List, ast.Tuple)) or not arg.elts:
            raise ValueError(f"pipe view {field} must be a non-empty sequence")
        dims = [self.evaluator.const_or_expr(dim, fold_constants=True) for dim in arg.elts]
        for dim, expr in zip(dims, arg.elts):
            if isinstance(dim, str) and not isinstance(expr, ast.Constant):
                continue  # A task index can remain symbolic until the task is instantiated.
            if type(dim) is not int or dim <= 0:
                raise ValueError(f"pipe view {field} requires positive integers, got {dim!r}")
        return dims

    def value(self, expr: ast.AST | None, hint: list[Any] | None = None) -> Value:
        """处理 `value` 的职责。"""
        if expr is None:
            return Value(self._fresh_name("none"))
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "view"
                and isinstance(expr.func.value, ast.Name) and expr.func.value.id in self.env
                and self.env[expr.func.value.id].attrs.get("workspace_handle")):
            raise ValueError("pipe.view must be assigned to a name")
        if isinstance(expr, ast.Name):
            value = self.env.get(expr.id, Value(expr.id))
            if value.attrs.get("workspace_handle") and not value.attrs.get("shape"):
                raise ValueError(f"Data pipe {expr.id} requires a single-slot shape")
            if hint and not value.attrs.get("shape"):
                value = Value(
                    value.name,
                    origin_name=value.origin_name,
                    attrs={**value.attrs, "shape": hint},
                )
            return value
        if isinstance(expr, ast.Subscript):
            base = self.value(expr.value)
            base_shape = list(base.attrs.get("shape") or [])
            axes = expr.slice.elts if isinstance(expr.slice, ast.Tuple) else [expr.slice]
            view = base.attrs.get("workspace_view")
            if view and len(axes) > len(base_shape):
                raise ValueError("pipe slice has more indices than its layout rank")
            if base.attrs.get("workspace_handle") and len(axes) == len(base_shape) and all(
                isinstance(axis, ast.Slice) and axis.lower is axis.upper is axis.step is None for axis in axes
            ):
                # A captured whole-slot view keeps the token and original address for later slices.
                return base
            offsets = self.slice_offsets(expr.slice)
            sizes = self.slice_sizes(expr.slice, offsets, base_shape if view else hint or base_shape)
            steps = [self.evaluator.const_or_expr(x.step) if isinstance(x, ast.Slice) and x.step is not None else 1
                     for x in axes]
            nested = "region" in base.attrs
            if view:
                tail = base_shape[len(axes):]
                offsets.extend([0] * len(tail))
                sizes.extend(tail)
                steps.extend([1] * len(tail))
                if nested:
                    if any(step != 1 for step in base.attrs.get("cache_slice_steps", [])):
                        raise ValueError("Cannot take a subslice of a stepped pipe view")
                    # All descendants retain the layout's strides and slot-relative coordinates.
                    offsets = [a + b if isinstance(a, int) and isinstance(b, int) else f"({a}) + ({b})"
                               for a, b in zip(base.attrs["region"]["offsets"], offsets, strict=True)]
                    nested = False
            return Value(
                f"{base.name}_region",
                origin_name=base.origin_name or base.name,
                attrs={**base.attrs, "raw_shape": base.attrs.get("raw_shape", base_shape),
                       "shape": sizes, "region": {"offsets": offsets, "sizes": sizes},
                       "cache_slice_steps": steps, "cache_nested_slice": nested},
            )
        if isinstance(expr, ast.Constant):
            return Value(str(expr.value), attrs={"const": expr.value})
        return Value(expr_to_source(expr), attrs={"expr": expr_to_source(expr)})

    def region(self, value: Value) -> TensorRegion:
        """处理 `region` 的职责。"""
        shape = list(value.attrs.get("shape") or [])
        region = value.attrs.get("region") or {}
        offsets = tuple(region.get("offsets") or ([0] * len(shape) if shape else [0]))
        sizes = tuple(region.get("sizes") or shape or [1])
        mem_loc = value.attrs.get("mem_loc", MemLoc.GM)
        if isinstance(mem_loc, str):
            mem_loc = MemLoc.from_str(mem_loc)
        # Workspace handles keep the workspace
        # identity on the region so the evaluator can price copies and re-base
        # workspace writes. Synchronization is still carried solely by push/pop.
        attrs = {
            key: value.attrs[key]
            for key in ("workspace", "workspace_slot", "channel", "token", "stage", "workspace_handle", "workspace_view",
                        "cache_slice_steps", "cache_nested_slice", "physical_strides")
            if key in value.attrs
        }
        raw_shape = value.attrs.get("raw_shape", shape)
        if raw_shape:
            attrs["raw_shape"] = raw_shape
        return TensorRegion(
            value.origin_name or value.name, offsets, sizes, mem_loc,
            value.attrs.get("dtype", "float16"), attrs=attrs,
        )

    def target_value(self, name: str, template: Value, call: ast.Call | None = None) -> Value:
        """处理 `target_value` 的职责。"""
        value = Value(name, attrs={k: v for k, v in template.attrs.items() if k in {"shape", "dtype", "mem_loc", "region"}})
        if call is not None:
            shape = self.kw(call, "shape", None)
            dtype = self.kw(call, "dtype", None)
            mem_loc = self.kw(call, "mem_loc", None)
            if shape is not None:
                value.attrs["shape"] = self.as_list(shape)
                value.attrs.pop("region", None)
            if dtype is not None:
                value.attrs["dtype"] = self.evaluator.const_or_expr(dtype)
            if mem_loc is not None:
                value.attrs["mem_loc"] = self.evaluator.const_or_expr(mem_loc)
            for key in ("workspace", "workspace_slot", "channel", "token", "workspace_handle"):
                workspace_attr = self.kw(call, key, None)
                if workspace_attr is not None:
                    value.attrs[key] = self.evaluator.const_or_expr(workspace_attr)
        self.env[name] = value
        return value

    def logical_gemm_target(self, name: str, a: Value, b: Value, call: ast.Call) -> Value:
        """处理 `logical_gemm_target` 的职责。"""
        shape_arg = self.kw(call, "shape", None)
        shape = self.infer_gemm_shape(a, b) if shape_arg is None else self.as_list(shape_arg)
        dtype_arg = self.kw(call, "dtype", None)
        dtype = self.evaluator.const_or_expr(dtype_arg) if dtype_arg is not None else a.attrs.get("dtype", "float16")
        value = Value(name, attrs={"shape": shape, "dtype": dtype, "mem_loc": MemLoc.L0C})
        self.env[name] = value
        return value

    def infer_gemm_shape(self, a: Value, b: Value) -> list[Any]:
        """推断gemm shape相关内容。"""
        a_shape = list(a.attrs.get("shape") or [])
        b_shape = list(b.attrs.get("shape") or [])
        if len(a_shape) < 2 or len(b_shape) < 2:
            raise ValueError("Logical T.compute.gemm without an accumulator requires shape= for non-2D inputs")
        return [a_shape[-2], b_shape[-1]]

    def shape_hint(self, expr: ast.AST) -> list[Any] | None:
        """处理 `shape_hint` 的职责。"""
        value = self.value(expr)
        return list(value.attrs.get("shape") or []) or None

    def slice_offsets(self, expr: ast.AST) -> list[Any]:
        """处理 `slice_offsets` 的职责。"""
        if isinstance(expr, ast.Tuple):
            return [self.slice_offset(elt) for elt in expr.elts]
        return [self.slice_offset(expr)]

    def slice_offset(self, expr: ast.AST) -> Any:
        """处理 `slice_offset` 的职责。"""
        if isinstance(expr, ast.Slice):
            return self.evaluator.const_or_expr(expr.lower) if expr.lower is not None else 0
        return self.evaluator.const_or_expr(expr)

    def slice_sizes(self, expr: ast.AST, offsets: list[Any], hint: list[Any] | None) -> list[Any]:
        """处理 `slice_sizes` 的职责。"""
        if isinstance(expr, ast.Tuple):
            return [
                self.slice_size(elt, hint[idx] if hint and idx < len(hint) else None)
                for idx, elt in enumerate(expr.elts)
            ]
        return [self.slice_size(expr, hint[0] if hint else None)]

    def slice_size(self, expr: ast.AST, hint_dim: Any | None) -> Any:
        """处理 `slice_size` 的职责。"""
        if not isinstance(expr, ast.Slice):
            return 1
        lower = self.evaluator.const_or_expr(expr.lower) if expr.lower is not None else 0
        upper = self.evaluator.const_or_expr(expr.upper) if expr.upper is not None else hint_dim
        if upper is None:
            return hint_dim if hint_dim is not None else 1
        if isinstance(upper, int) and isinstance(lower, int):
            return upper - lower
        if lower == 0:
            return upper
        return f"({upper}) - ({lower})"

    def as_list(self, value: ast.AST | Any) -> list[Any]:
        """处理 `as_list` 的职责。"""
        if isinstance(value, ast.Tuple | ast.List):
            return [self.evaluator.const_or_expr(elt) for elt in value.elts]
        return [self.evaluator.const_or_expr(value)]

    @staticmethod
    def kw(call: ast.Call, name: str, default: Any = None) -> Any:
        """处理 `kw` 的职责。"""
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        return default
