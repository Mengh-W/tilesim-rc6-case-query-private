# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 duration_provider 相关实现。"""
from __future__ import annotations

import ast
import os
import signal
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Protocol

from core.arch import ArchName
from core.backend.tile_op_costmodel import (
    TileEntity,
    TileOpContext,
    TileOpEntity,
    TileOpModelSelection,
    TileOpRequest,
    predict_tileop_with_selection,
)
from core.common.backend_config import ResolvedBackend, FitParamKey
from core.common.entity import CoreType, CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.arch.performance import CubeRequest
from core.common.static_expr import eval_static_expr
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event
from core.frontend.ir.mir.op_defs import SYMBOLIC_ATTRS_BY_COSTMODEL
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp, VfSegment


# Fixed per-opcode durations for the DefaultDurationProvider fallback
# (structure-only scheduling; not a cost model). Previously lived in the
# deleted mir/mock_backend.py prototype.
_DEFAULT_DURATION_BY_KEY = {
    "COPY": 1.0,
    "ADD": 1.0,
    "SUB": 1.0,
    "MUL": 1.0,
    "DIV": 1.0,
    "REDUCE_SUM": 2.0,
    "REDUCE_MAX": 2.0,
    "REDUCE_MIN": 2.0,
    "BROADCAST": 1.0,
    "MMAD": 4.0,
}


@dataclass
class DurationResult:
    """处理 `DurationResult` 的职责。"""
    latency: float
    unit_latency: dict[CoreUnit, float] = field(default_factory=dict)
    data_transfer: dict[tuple[MemLoc, MemLoc], float] = field(default_factory=dict)
    small_pkt_transfer: dict[tuple[MemLoc, MemLoc], float] = field(default_factory=dict)
    cycles: float = 0.0
    costmodel: dict = field(default_factory=dict)


class DurationProvider(Protocol):
    """处理 `DurationProvider` 的职责。"""
    def estimate(self, event: Event) -> DurationResult:
        """估算当前对象相关内容。"""
        ...


@dataclass
class DefaultDurationProvider:
    """处理 `DefaultDurationProvider` 的职责。"""
    default_duration: float = 1.0

    def estimate(self, event: Event) -> DurationResult:
        """估算当前对象相关内容。"""
        if event.op_code in {TileOpCode.ALLOC, TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG, TileOpCode.BARRIER}:
            return DurationResult(0.0)
        duration = float(event.attrs.get("mock_duration", _DEFAULT_DURATION_BY_KEY.get(event.duration_model_key, self.default_duration)))
        return DurationResult(duration, unit_latency={event.resource.unit: duration} if event.resource else {})


def collect_vf_placeholders(segment: Any) -> list[dict[str, Any]]:
    """收集vf placeholders相关内容。"""
    from core.backend.vf_costmodel.vf_program import collect_vf_placeholders as _impl

    return _impl(segment)


def vf_segment_to_entity(segment: Any):
    """处理 `vf_segment_to_entity` 的职责。"""
    from core.backend.vf_costmodel.vf_program import vf_segment_to_entity as _impl

    return _impl(segment)


def predict_vf_latency_from_ir(*args, **kwargs):
    """处理 `predict_vf_latency_from_ir` 的职责。"""
    from core.backend.vf_costmodel.vf_program import predict_vf_latency_from_ir as _impl

    return _impl(*args, **kwargs)


def predict_vf_latency(*args, **kwargs):
    """处理 `predict_vf_latency` 的职责。"""
    from core.backend.vf_costmodel.vf_program import predict_vf_latency as _impl

    return _impl(*args, **kwargs)


def _count_vf_instructions(body: list[Any]) -> int:
    """处理 `_count_vf_instructions` 的职责。"""
    total = 0
    for node in body:
        if isinstance(node, VfLoopOp) or (hasattr(node, "body") and hasattr(node, "count")):
            count = node.count
            if isinstance(count, str):
                count = 1
            count = max(1, int(count))
            total += count * _count_vf_instructions(node.body)
        elif isinstance(node, VfInstOp) or hasattr(node, "name"):
            total += 1
    return total


def _bind_vf_segment(segment: Any, env: dict[str, Any] | None) -> Any:
    """绑定vf segment相关内容。"""
    env = env or {}
    return VfSegment(
        body=[_bind_vf_node(node, env) for node in segment.body],
        config=dict(segment.config or {}),
    )


def _bind_vf_node(node: Any, env: dict[str, Any]) -> Any:
    """绑定vf node相关内容。"""
    if isinstance(node, VfInstOp):
        def bind_value(value):
            attrs = dict(value.attrs)
            if "vf_storage_expr" in attrs:
                root = eval_static_expr(attrs["vf_storage_expr"], env)
                if not isinstance(root, str):
                    raise ValueError("VF selected allocation must resolve to a string")
                attrs["storage_object_id"] = root
            if "shape" in attrs:
                attrs["shape"] = [_eval_vf_expr(dim, env) for dim in attrs["shape"]]
            if "region" in attrs:
                attrs["region"] = {
                    key: [_eval_vf_expr(dim, env) for dim in dimensions]
                    for key, dimensions in attrs["region"].items()
                }
            return replace(value, attrs=attrs)
        # MLIR adapter 已提取访问语义；这里只绑定 TileSim 外层循环/算子参数：
        # offset 是线性元素偏移，span 是本次访问的元素数，post_update_delta_bytes
        # 是访问后指针更新的字节数。此处不执行指针递增，也不从 shape 猜测更新量。
        # 例如 env={"row": 2, "step": 256} 将 offset="row * 64" 绑定为 128，
        # 将更新量 "step" 绑定为 256；VF 内层循环变量由下方作用域处理保留给 VFSim。
        # replace 创建副本，避免不同迭代修改共享模板；状态名和更新模式保持原值。
        # 字段来源/单位的完整契约见 core.common.entity.VfMemoryAccess。
        return replace(
            node, src=[bind_value(v) for v in node.src], dst=[bind_value(v) for v in node.dst],
            memory_accesses=tuple(replace(
                access,
                offset=_eval_vf_expr(access.offset, env),
                span=_eval_vf_expr(access.span, env),
                post_update_delta_bytes=_eval_vf_expr(access.post_update_delta_bytes, env),
            ) for access in node.memory_accesses),
        )
    if isinstance(node, VfLoopOp):
        return replace(
            node,
            count=_eval_vf_expr(node.count, env),
            body=[_bind_vf_node(child, {k: v for k, v in env.items() if k != node.name}) for child in node.body],
        )
    return node


# Cache source expressions across events, with bounded storage for long-running callers.
_VF_INDEX_CACHE_SIZE = 512


@lru_cache(maxsize=_VF_INDEX_CACHE_SIZE)
def _vf_index_names(value: str) -> frozenset[str] | None:
    """Recognize pure index arithmetic whose bindings can be checked by name."""
    try:
        tree = ast.parse(value, mode="eval")
    except (SyntaxError, ValueError):
        return None
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, float, bool):
                return None
        elif not isinstance(node, (ast.Expression, ast.Load, ast.BinOp, ast.UnaryOp,
                                   ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd)):
            return None
    return frozenset(names) if names else None


def _eval_vf_expr(value: Any, env: dict[str, Any]) -> Any:
    if not isinstance(value, str):
        return value
    try:
        evaluated = eval_static_expr(value, env, VL_FP32=64, V_LENGTH=64)
    except Exception:
        # A dict subclass can iterate different keys from the ones used for binding.
        if type(value) is str and type(env) is dict:
            names = _vf_index_names(value)
            if names is not None and env.keys().isdisjoint(names):
                return _unbound_vf_index(value)
        return _fold_vf_terms(value, env)
    # bool is an int subclass, but template selectors must remain booleans.
    return int(evaluated) if isinstance(evaluated, int) and not isinstance(evaluated, bool) else evaluated


def _fold_vf_terms(value: str, env: dict[str, Any] | None = None) -> str:
    # Resolve outer-loop terms while preserving VF-local induction names.
    class FoldKnownTerms(ast.NodeTransformer):
        def visit(self, node):
            node = super().visit(node)
            if isinstance(node, ast.expr):
                try:
                    result = eval_static_expr(ast.unparse(node), env, VL_FP32=64, V_LENGTH=64)
                except Exception:
                    return node
                if isinstance(result, (bool, int, float)):
                    return ast.copy_location(ast.Constant(result), node)
            return node
    try:
        return ast.unparse(FoldKnownTerms().visit(ast.parse(value, mode="eval")))
    except (SyntaxError, ValueError):
        return value


_unbound_vf_index = lru_cache(maxsize=_VF_INDEX_CACHE_SIZE)(_fold_vf_terms)


def _event_cost_attrs(event: Event) -> dict[str, Any]:
    """处理 `_event_cost_attrs` 的职责。"""

    return {key: value for key, value in event.attrs.items() if not key.startswith("_")}


def _freeze_cost_attrs(attrs: dict[str, Any]) -> tuple:
    """处理 `_freeze_cost_attrs` 的职责。"""

    def freeze(value: Any):
        """处理 `freeze` 的职责。"""
        if isinstance(value, dict):
            return tuple(sorted((str(key), freeze(item)) for key, item in value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(freeze(item) for item in value)
        if isinstance(value, set):
            return tuple(sorted((repr(item), freeze(item)) for item in value))
        try:
            hash(value)
        except TypeError:
            return repr(value)
        return value

    return tuple(sorted((key, freeze(value)) for key, value in attrs.items()))


class MirCostModelDurationProvider:
    """处理 `MirCostModelDurationProvider` 的职责。"""

    def __init__(self, backend: ResolvedBackend, *, collect_l2_transfers: bool = False):
        """初始化实例。"""
        self.backend = backend
        self.costmodel_selection = backend.costmodel
        self.arc_config = backend.hardware.config
        self.collect_l2_transfers = collect_l2_transfers
        self._fit_coeff()
        # F3: the costmodel is a pure function of (opcode, operand tiles, core_num, arc,
        # selection). TileOpEntity.magic is uuid4() (random) so @lru_cache can't hit; memo
        # by a semantic signature instead. lightning_indexer repeats the same gemm tile 8192x.
        self._cost_memo: dict[tuple, tuple] = {}
        # HiVM may invoke the same outlined VF once per tile. VFSim is much
        # more expensive than the ordinary formula models, so cache fully
        # bound programs rather than rerunning an identical instruction stream.
        self._vf_cost_memo: dict[tuple, tuple] = {}
        self._dtype_memo: dict[Any, DType] = {}
        self._prepared_keys: dict[int, tuple] = {}
        self._prepared_ops: dict[tuple, tuple] = {}
        self._prepared_timing: dict[tuple, DurationResult] = {}

    def estimate(self, event: Event) -> DurationResult:
        """估算当前对象相关内容。"""
        if event.op_code in {TileOpCode.ALLOC, TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG, TileOpCode.BARRIER}:
            return DurationResult(0.0)
        if event.duration_model_key == "VF":
            result = self._estimate_vf(event)
            self._enforce_costmodel_status(result.costmodel)
            return result
        input_regions, output_regions = self._event_regions(event)
        cost_attrs = self._resolved_cost_attrs(event)
        key = self._region_cost_key(event, input_regions, output_regions, cost_attrs)
        if self.collect_l2_transfers:
            self._prepared_keys[event.id] = key
        cached = self._cost_memo.get(key)
        if cached is None:
            tile_op = self._to_tile_op(event, input_regions, output_regions, cost_attrs=cost_attrs)
            latency, costmodel_info = self._predict_with_selection(tile_op, event)
            self._enforce_costmodel_status(costmodel_info)
            cached = (
                latency.latency,
                dict(latency.unit_latency),
                dict(latency.data_transfer),
                dict(latency.small_pkt_transfer),
                latency.cycles,
                {**costmodel_info, **dict(getattr(latency, "metadata", {}) or {})},
            )
            self._cost_memo[key] = cached
            if self.collect_l2_transfers:
                self._prepared_ops[key] = (tile_op, latency)
        lat, unit_lat, data_tr, small_pkt, cycles, costmodel_info = cached
        # fresh dicts per call so callers cannot mutate the cached entries
        # (costmodel_info too — shallow copy matches unit_latency/data_transfer; avoids a
        # future trace consumer polluting the shared cached dict for all same-key rows)
        return DurationResult(
            latency=lat,
            unit_latency=dict(unit_lat),
            data_transfer=dict(data_tr),
            small_pkt_transfer=dict(small_pkt),
            cycles=cycles,
            costmodel=dict(costmodel_info),
        )

    def estimate_prepared(self, event: Event, original: DurationResult) -> DurationResult:
        """Price a prepared GM read without rebinding regions or lowering APIs.

        Non-reads reuse the prepared result. Probability-specific timing is cached
        separately; mutable results are copied before the scheduler touches them.
        """
        probabilities = tuple(event.attrs.get("_l2_probabilities", ()))
        if not any(p is not None for p in probabilities):
            result = original
        else:
            key = self._prepared_keys[event.id]
            timing_key = (key, probabilities)
            result = self._prepared_timing.get(timing_key)
            if result is None:
                tile_op, lowered = self._prepared_ops[key]
                tile_op = replace(tile_op, context=replace(tile_op.context, l2_probabilities=probabilities))
                if lowered.cce_list:
                    from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
                    # The prepared instruction list already contains an explicit
                    # pipe_barrier_after, if requested. Do not append it twice.
                    tile_op = replace(tile_op, attrs={**tile_op.attrs, "pipe_barrier_after": False})
                    latency = evaluate_cce_latency(tile_op, lowered.cce_list)
                elif tile_op.opcode == TileOpCode.COPY:
                    from core.backend.tile_op_costmodel.plain_ops.copy_op import plain_copy
                    latency = plain_copy(tile_op)
                else:
                    raise NotImplementedError(f"SDCM prepared timing has no lowering for {tile_op.opcode}")
                result = replace(original, latency=latency.latency,
                                 unit_latency=latency.unit_latency, cycles=latency.cycles,
                                 data_transfer=dict(latency.data_transfer),
                                 small_pkt_transfer=dict(latency.small_pkt_transfer),
                                 costmodel={**original.costmodel, **latency.metadata})
                self._prepared_timing[timing_key] = result
        return replace(result, unit_latency=dict(result.unit_latency),
                       data_transfer=dict(result.data_transfer),
                       small_pkt_transfer=dict(result.small_pkt_transfer),
                       costmodel=dict(result.costmodel))

    def _cost_key(self, tile_op: TileOpEntity) -> tuple:
        """处理 `_cost_key` 的职责。"""
        ctx = tile_op.context
        sel = self.costmodel_selection
        i_ops = tuple((tuple(t.shape), str(t.data_type_str), t.buffer_type) for t in tile_op.i_operand)
        o_ops = tuple((tuple(t.shape), str(t.data_type_str), t.buffer_type) for t in tile_op.o_operand)
        return (
            tile_op.opcode,
            i_ops,
            o_ops,
            ctx.core_num,
            self.arc_config.spec_name,
            ctx.barrier,
            ctx.enable_small_pkt_bw,
            ctx.l2_probabilities,
            ctx.collect_l2_transfers,
            sel.suite,
            sel.fallback_suite,
            sel.version,
            _freeze_cost_attrs(tile_op.attrs),
        )

    def _estimate_vf(self, event: Event) -> DurationResult:
        """估算vf相关内容。"""
        segment = event.attrs.get("_vf_root")
        if segment is None:
            return DurationResult(0.0)
        segment = _bind_vf_segment(segment, event.attrs.get("_eval_env"))
        segment_entity = vf_segment_to_entity(segment)
        placeholders = collect_vf_placeholders(segment_entity)
        cfg = event.attrs.get("_vf_config") or {}
        model = "mainline"
        out_dir = cfg.get("vfsim_out_dir", "output/vfsimulator")
        dump_trace_path = cfg.get("vfsim_dump_trace_path")
        cache_key = (
            repr(segment_entity),
            self.arc_config.spec_name,
            model,
            str(out_dir),
            str(dump_trace_path),
        )
        cached = self._vf_cost_memo.get(cache_key)
        if cached is not None:
            latency_us, unit_latency, cycles, costmodel = cached
            return DurationResult(
                latency=latency_us,
                unit_latency=dict(unit_latency),
                cycles=cycles,
                costmodel=dict(costmodel),
            )
        wall_timeout_s = float(os.environ.get("TILESIM_VFSIM_WALL_TIMEOUT_S", "0") or 0)
        previous_handler = None
        if wall_timeout_s > 0:
            previous_handler = signal.getsignal(signal.SIGALRM)

            def _raise_vfsim_wall_timeout(_signum, _frame):
                raise TimeoutError(
                    f"VFSim wall timeout after {wall_timeout_s:g}s; "
                    "simulated max_cycles remains unchanged"
                )

            signal.signal(signal.SIGALRM, _raise_vfsim_wall_timeout)
            signal.setitimer(signal.ITIMER_REAL, wall_timeout_s)
        try:
            latency = predict_vf_latency(
                segment_entity,
                self.arc_config,
                model=model,
                out_dir=out_dir,
                dump_trace_path=dump_trace_path,
            )
        except TimeoutError as exc:
            if not self.backend.eval_config.allow_vf_fallback:
                raise RuntimeError(str(exc)) from exc
            fallback = self._estimate_vf_fallback(segment_entity)
            fallback.costmodel["reason"] = str(exc)
            self._vf_cost_memo[cache_key] = (
                fallback.latency,
                dict(fallback.unit_latency),
                fallback.cycles,
                dict(fallback.costmodel),
            )
            return fallback
        except ImportError as exc:
            if not self.backend.eval_config.allow_vf_fallback:
                raise RuntimeError(
                    "VF costmodel requires the vfsimulator package. "
                    "Set EvalConfig.allow_vf_fallback=True only for local "
                    "trace-structure validation; fallback latency is not valid "
                    "for accuracy or performance comparison."
                ) from exc
            return self._estimate_vf_fallback(segment_entity)
        except (KeyError, ValueError, RuntimeError, AssertionError) as exc:
            message = str(exc)
            known_vfsim_limit = any(token in message for token in (
                "Instruction form not found",
                "Unsupported semantic form",
                "Simulation did not complete before max_cycles",
                "start-release mismatch",
            ))
            if not known_vfsim_limit:
                raise
            if not self.backend.eval_config.allow_vf_fallback:
                raise RuntimeError(
                    "The bundled vfsimulator cannot model this HiVM VF: "
                    f"{message}"
                ) from exc
            fallback = self._estimate_vf_fallback(segment_entity)
            fallback.costmodel["reason"] = message
            self._vf_cost_memo[cache_key] = (
                fallback.latency,
                dict(fallback.unit_latency),
                fallback.cycles,
                dict(fallback.costmodel),
            )
            return fallback
        finally:
            if wall_timeout_s > 0:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous_handler)
        result = DurationResult(
            latency=latency.latency,
            unit_latency=latency.unit_latency,
            cycles=latency.cycles,
            costmodel={
                "tileop": "VF",
                "model": model,
                "placeholder": bool(placeholders),
                "placeholder_count": len(placeholders),
                "placeholders": placeholders,
                **({"status": "approximation", "dtype_fallback": True,
                    "status_reason": "unsupported instruction dtype estimated with fp16",
                    "vf_dtype_fallbacks": latency.metadata["vf_dtype_fallbacks"]}
                   if latency.metadata.get("vf_dtype_fallbacks") else {}),
                **({"status": "approximation",
                    "status_reason": "VFSim reported instruction timing approximations",
                    "vf_backend_warnings": latency.metadata["vf_backend_warnings"]}
                   if latency.metadata.get("vf_backend_warnings") else {}),
            },
        )
        self._vf_cost_memo[cache_key] = (
            result.latency,
            dict(result.unit_latency),
            result.cycles,
            dict(result.costmodel),
        )
        return result

    def _estimate_vf_fallback(self, segment: Any) -> DurationResult:
        """估算vf fallback相关内容。"""
        inst_count = _count_vf_instructions(segment.body)
        cycle_scale = float(getattr(self.arc_config, "vf_fallback_cycle_scale", 1.0) or 1.0)
        cycles = max(1.0, inst_count * cycle_scale)
        latency = cycles / self.arc_config.clock_freq
        return DurationResult(
            latency=latency,
            unit_latency={CoreUnit.VEC: latency},
            cycles=cycles,
            costmodel={
                "tileop": "VF",
                "model": "fallback_inst_count_not_for_accuracy",
                "status": "approximation",
                "fallback": True,
            },
        )

    def _enforce_costmodel_status(self, costmodel_info: dict[str, Any]) -> None:
        """处理 `_enforce_costmodel_status` 的职责。"""
        if not self.backend.eval_config.strict_costmodel_status or not costmodel_info:
            return
        status = costmodel_info.get("status")
        fallback = bool(costmodel_info.get("fallback"))
        if not fallback and status in (None, "real", "metadata"):
            return
        raise RuntimeError(
            "Non-real costmodel status encountered with strict_costmodel_status=True: "
            f"tileop={costmodel_info.get('tileop')!r}, "
            f"status={status!r}, "
            f"fallback={fallback}, "
            f"used_suite={costmodel_info.get('used_suite')!r}, "
            f"reason={costmodel_info.get('status_reason')!r}"
        )

    def _predict_with_selection(self, tile_op: TileOpEntity, event: Event):
        """处理 `_predict_with_selection` 的职责。"""
        selection = self.costmodel_selection
        request = TileOpRequest(
            tile_op=tile_op,
            arch=ArchName.from_value(self.arc_config.spec_name),
            op_name=event.op_code,
        )
        result = predict_tileop_with_selection(
            request,
            selection=TileOpModelSelection(
                suite=selection.suite,
                fallback_suite=selection.fallback_suite,
                version=selection.version,
            ),
        )
        metadata = result.metadata.to_dict()
        metadata["tileop"] = event.op_code.value
        metadata.update(self._diagnostic_costmodel_metadata(tile_op))
        return result.latency, metadata

    def _diagnostic_costmodel_metadata(self, tile_op: TileOpEntity) -> dict[str, Any]:
        """处理 `_diagnostic_costmodel_metadata` 的职责。"""
        if tile_op.opcode != TileOpCode.MMAD or len(tile_op.i_operand) < 2:
            return {}
        lhs, rhs = tile_op.i_operand[:2]
        if len(lhs.shape) != 2 or len(rhs.shape) != 2:
            return {}
        m, k = lhs.shape
        kb, n = rhs.shape
        transposed_rhs = False
        if kb != k and len(rhs.shape) == 2:
            n, kb = rhs.shape
            transposed_rhs = True
        if kb != k:
            return {
                "mmad_lhs_shape": list(lhs.shape),
                "mmad_rhs_shape": list(rhs.shape),
                "mmad_shape_error": "k_mismatch",
            }
        try:
            prediction = self.arc_config.performance.predict_cube(CubeRequest(m, k, n, lhs.data_type_str))
        except Exception:
            prediction = None
        return {
            "mmad_m": m,
            "mmad_k": k,
            "mmad_n": n,
            "mmad_dtype": lhs.data_type_str.desc,
            "mmad_lhs_shape": list(lhs.shape),
            "mmad_rhs_shape": list(rhs.shape),
            "mmad_rhs_transposed": transposed_rhs,
            "mmad_work_units": getattr(prediction, "work_units", None),
        }

    def _fit_coeff(self):
        """处理 `_fit_coeff` 的职责。"""
        fit_param = self.backend.eval_config.fit_param
        self.arc_config.set_comp_coeff(fit_param[FitParamKey.COMP_COEFF])
        self.arc_config.set_bw_coeff(fit_param[FitParamKey.BW_COEFF])

    def _event_regions(self, event: Event) -> tuple[list[TensorRegion], list[TensorRegion]]:
        """处理 `_event_regions` 的职责。"""
        # An explicit empty operand list can still have control-dependency reads.
        operands = event.attrs.get("_input_regions")
        input_regions = list(event.reads if operands is None else operands)
        output_regions = list(event.attrs.get("_output_regions") or event.writes)
        if event.op_code == TileOpCode.COPY:
            input_regions, output_regions = self._apply_l2_hit_profile(event, input_regions, output_regions)
        if event.op_code == TileOpCode.MMAD and len(input_regions) >= 3:
            input_regions = input_regions[1:3]
        if event.op_code == TileOpCode.GEMM and len(input_regions) >= 2:
            input_regions = input_regions[:2]
        if event.op_code == TileOpCode.COPY and event.attrs.get("valid_shape") is not None:
            valid_shape = tuple(self._dim(dim) for dim in event.attrs["valid_shape"])
            input_regions = [replace(region, sizes=valid_shape,
                                    offsets=region.offsets if len(region.offsets) == len(valid_shape)
                                    else (0,) * len(valid_shape)) for region in input_regions]
            output_regions = [replace(region, sizes=valid_shape,
                                    offsets=region.offsets if len(region.offsets) == len(valid_shape)
                                    else (0,) * len(valid_shape)) for region in output_regions]
        return input_regions, output_regions

    def _region_cost_key(
        self,
        event: Event,
        input_regions: list[TensorRegion],
        output_regions: list[TensorRegion],
        cost_attrs: dict[str, Any],
    ) -> tuple:
        """处理 `_region_cost_key` 的职责。"""
        sel = self.costmodel_selection
        i_ops = tuple((tuple(region.sizes), str(self._dtype(region.dtype)), region.mem_loc) for region in input_regions)
        o_ops = tuple((tuple(region.sizes), str(self._dtype(region.dtype)), region.mem_loc) for region in output_regions)
        return (
            event.op_code,
            i_ops,
            o_ops,
            self._core_num(event),
            self.arc_config.spec_name,
            False,
            True,
            sel.suite,
            sel.fallback_suite,
            sel.version,
            # Triton costs distinguish x*x from x*y even at equal shapes.
            tuple((r.storage_key, r.offsets) for r in input_regions) if sel.is_triton else (),
            sel.data_dir,
            _freeze_cost_attrs(cost_attrs),
            tuple(event.attrs.get("_l2_probabilities", ())),
            self.collect_l2_transfers,
        )

    def _resolved_cost_attrs(self, event: Event) -> dict[str, Any]:
        """Use the same evaluated parameters for memoization and dispatch."""
        attrs = _event_cost_attrs(event)
        if isinstance(attrs.get("pipe_barrier_after"), str):
            attrs["pipe_barrier_after"] = _eval_vf_expr(attrs["pipe_barrier_after"], event.attrs.get("_eval_env") or {})
        symbolic_keys = SYMBOLIC_ATTRS_BY_COSTMODEL.get(event.duration_model_key or "")
        if symbolic_keys:
            env = event.attrs.get("_eval_env") or {}
            for key in symbolic_keys:
                if isinstance(attrs.get(key), str):
                    attrs[key] = _eval_vf_expr(attrs[key], env)
        if event.resource is not None:
            attrs.setdefault("core_type", event.resource.unit.core_type)
        return attrs

    def _to_tile_op(
        self,
        event: Event,
        input_regions: list[TensorRegion] | None = None,
        output_regions: list[TensorRegion] | None = None,
        *,
        cost_attrs: dict[str, Any] | None = None,
    ) -> TileOpEntity:
        """转换tile op相关内容。"""
        if input_regions is None or output_regions is None:
            input_regions, output_regions = self._event_regions(event)
        core_num = self._core_num(event)
        attrs = self._resolved_cost_attrs(event) if cost_attrs is None else cost_attrs
        context = TileOpContext(
            arc_config=self.arc_config,
            core_num=core_num,
            barrier=False,
            enable_small_pkt_bw=True,
            l2_probabilities=tuple(event.attrs.get("_l2_probabilities", ())),
            collect_l2_transfers=self.collect_l2_transfers,
            data_dir=self.costmodel_selection.data_dir,
        )
        return TileOpEntity(
            magic=event.id,
            opcode=event.op_code,
            i_operand=[self._to_tile(region) for region in input_regions],
            o_operand=[self._to_tile(region) for region in output_regions],
            context=context,
            attrs=attrs,
        )

    def _core_num(self, event: Event) -> int:
        """处理 `_core_num` 的职责。"""
        unit = event.resource.unit if event.resource else None
        if unit is not None and unit.core_type == CoreType.AIV:
            return max(1, int(event.attrs.get("active_aiv_core_count", 1)))
        return max(1, int(event.attrs.get("active_aic_core_count", 1)))

    def _to_tile(self, region: TensorRegion) -> TileEntity:
        """转换tile相关内容。"""
        return TileEntity(
            magic=region.base,
            data_type_str=self._dtype(region.dtype),
            buffer_type=region.mem_loc,
            shape=[self._dim(dim) for dim in region.sizes],
            offset=[self._dim(dim, default=0) for dim in region.offsets],
            raw_magic=region.storage_key,
            raw_shape=[self._dim(dim) for dim in region.attrs.get("raw_shape", region.sizes)],
        )

    def _apply_l2_hit_profile(
        self,
        event: Event,
        input_regions: list[TensorRegion],
        output_regions: list[TensorRegion],
    ) -> tuple[list[TensorRegion], list[TensorRegion]]:
        """应用l2 hit profile相关内容。"""
        eval_config = self.backend.eval_config
        roles = getattr(eval_config, "l2_hit_pipeline_roles", set()) or set()
        role = event.attrs.get("pipeline_role")
        if role not in roles:
            return input_regions, output_regions

        direction = getattr(eval_config, "l2_hit_direction", "both")
        rewrite_read = direction in {"read", "both"}
        rewrite_write = direction in {"write", "both"}

        new_inputs = input_regions
        new_outputs = output_regions
        if rewrite_read:
            new_inputs = [
                replace(region, mem_loc=MemLoc.L2) if region.mem_loc == MemLoc.GM else region
                for region in input_regions
            ]
        if rewrite_write:
            new_outputs = [
                replace(region, mem_loc=MemLoc.L2) if region.mem_loc == MemLoc.GM else region
                for region in output_regions
            ]
        return new_inputs, new_outputs

    def _dtype(self, dtype) -> DType:
        """处理 `_dtype` 的职责。"""
        if isinstance(dtype, DType):
            return dtype
        cached = self._dtype_memo.get(dtype)
        if cached is not None:
            return cached
        resolved = DType.from_str(str(dtype).upper())
        self._dtype_memo[dtype] = resolved
        return resolved

    def _dim(self, dim, default: int = 1) -> int:
        """处理 `_dim` 的职责。"""
        return dim if isinstance(dim, int) else default
