"""Shared EngineeringOperator adapter for source-derived A5 MoE fusion DSLs."""
from __future__ import annotations

from typing import Any

from core.arch.loader import load_arc_config
from core.backend.planning.mappings import LinearIndexMapping
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.pipeline.basic_operator import StrictOperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

from ops.eng._moe_distribute_fusion.a5.source_model import build_source_a5_dsl_context


class SourceA5FusionEngineeringMixin:
    """Select the source-derived A5 DSL and expose its unpriced semantics."""

    extra_param_class = StrictOperatorExtraParam
    fusion_family: str
    fusion_operator: str

    @property
    def costmodel_selection(self):
        if self._is_source_a5_case():
            return CostModelSelection(
                suite=CostModelSuite.ASCEND_C_API,
                fallback_suite=CostModelSuite.ASCEND_C_API,
            )
        return super().costmodel_selection

    def _load_arc_config(self):
        return load_arc_config(self.op_input.target)

    def _effective_aiv_core_num(self, arc_config=None) -> int:
        arc_config = arc_config or self._load_arc_config()
        op_input = getattr(self, "op_input", None)
        return int(getattr(op_input, "aiv_core_num", None) or arc_config.core_config.vec_core_num)

    def _source_case_payload(self) -> dict[str, Any] | None:
        op_input = getattr(self, "op_input", None)
        input_dict = getattr(op_input, "input_dict", None) or {}
        if not isinstance(input_dict, dict):
            return None
        case = input_dict.get("computer_comm_fuse_model", input_dict.get("case", input_dict))
        if not isinstance(case, dict):
            return None
        if isinstance(case.get("case"), dict):
            case = case["case"]
        # BasicOperator.op_input_convert normalizes top-level input_dict keys to
        # lowercase. Keep the source DSL contract independent of whether the
        # caller supplied P/B/H/K/E/N directly or through the RC6 request.
        aliases = {"p": "P", "b": "B", "h": "H", "k": "K", "e": "E", "n": "N"}
        canonical = {}
        for key, value in case.items():
            normalized_key = str(key).lower()
            canonical[aliases.get(normalized_key, normalized_key)] = value
        if str(canonical.get("family", "")).upper() != self.fusion_family:
            return None
        if str(canonical.get("operator", self.fusion_operator)).lower() != self.fusion_operator:
            return None
        return canonical

    def _prepare_source_a5_case(self) -> None:
        case = self._source_case_payload()
        if case is None:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: A5 source DSL requires input_dict with "
                f"family={self.fusion_family!r}, operator={self.fusion_operator!r}, "
                "P/B/H/K/E/N/dtype and optional model_metadata.quant"
            )
        model_metadata = case.get("model_metadata") or {}
        normalized = {
            "P": int(case["P"]),
            "B": int(case["B"]),
            "H": int(case["H"]),
            "K": int(case["K"]),
            "N": int(case.get("N", 48)),
            "quant": model_metadata.get("quant", case.get("quant", "unknown")),
        }
        self._source_dsl_context = build_source_a5_dsl_context(
            case,
            operator=self.fusion_operator,
            family=self.fusion_family,
            normalized=normalized,
            hardware_aiv_core_num=self._effective_aiv_core_num(),
        )
        if self._source_dsl_context["dsl"] is None:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: source A5 DSL is unavailable: "
                f"{self._source_dsl_context['source_model'].get('reason', 'unknown reason')}"
            )

    def _is_source_a5_case(self) -> bool:
        return self._source_case_payload() is not None

    def _source_operator_dsl(self):
        context = getattr(self, "_source_dsl_context", None)
        if not context:
            return None
        return context["dsl"]

    def _source_dynamic_shape(self) -> dict[str, Any]:
        context = getattr(self, "_source_dsl_context", None)
        if not context:
            raise RuntimeError("A5 source DSL context has not been prepared")
        return context["dynamic_shape"]

    @property
    def operator_dsl(self):
        source_dsl = self._source_operator_dsl()
        if source_dsl is not None:
            return source_dsl
        return getattr(self, "_legacy_operator_dsl", None)

    @property
    def core_mapping(self):
        if self._is_source_a5_case():
            return LinearIndexMapping(index_order=("core_id",))
        return None

    def _input_check(self):
        self._prepare_source_a5_case()

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return self._source_dynamic_shape()

    def _result_metadata(self) -> dict[str, Any]:
        context = getattr(self, "_source_dsl_context", None)
        if not context:
            return {}
        source_model = context["source_model"]
        source_model["engineering_latency_status"] = (
            "PARTIAL_DIAGNOSTIC_REMOTE_WINDOW_UNPRICED"
        )
        source_model["engineering_latency_is_end_to_end"] = False
        return {
            "source_a5_model": source_model,
            "latency_status": "PARTIAL_DIAGNOSTIC_REMOTE_WINDOW_UNPRICED",
            "latency_is_end_to_end": False,
        }

    def _result_diagnostics(self) -> dict[str, Any]:
        context = getattr(self, "_source_dsl_context", None)
        if not context:
            return {}
        source_model = context["source_model"]
        return {
            "source_a5_model": source_model,
            "costmodel": {
                "placeholders": [{
                    "kind": "remote_window_transport",
                    "reason": (
                        "Remote Window request bytes are retained, but no physical link or "
                        "visibility service model exists in the supplied A5 hardware parameters."
                    ),
                }]
            },
        }
