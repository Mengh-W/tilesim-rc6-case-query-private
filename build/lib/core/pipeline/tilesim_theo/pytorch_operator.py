"""Reusable thin wrapper for registered PyTorch theoretical operators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, is_dataclass
from types import SimpleNamespace

from core.common import BackendType
from core.common.backend_config import BackendConfig
from core.pipeline.basic_operator import BasicOperator, OperatorResult


class PytorchTheoreticalOperator(BasicOperator, ABC):
    """Run a registered PyTorch model through the existing THEO frontend.

    Subclasses retain the familiar operator-wrapper responsibilities: validate
    the service request and turn its shape/dtype metadata into PyTorch sample
    inputs.  The generic part owns export/FX/MIR/roofline dispatch.
    """

    @property
    def backend_type(self) -> BackendType:
        return BackendType.THEO

    @abstractmethod
    def pytorch_model(self):
        """Return the ``nn.Module`` or callable used for theoretical tracing."""

    @abstractmethod
    def pytorch_sample_inputs(self) -> list:
        """Build meta tensors and scalar arguments from ``self.op_input``."""

    def _pytorch_frontend_config(self):
        """Map the optional serializable ``extra_param.pytorch`` section."""
        from core.frontend.adaptor.pytorch.pipeline import TheoFrontendConfig

        raw = getattr(self.op_input.param, "pytorch", None) or {}
        if is_dataclass(raw):
            raw = asdict(raw)
        if not isinstance(raw, dict):
            raise ValueError("extra_param.pytorch must be a dictionary")
        # Keep the service request small and JSON-friendly.  Core tracing mode
        # and strictness are deliberately fixed below; custom Python objects
        # such as decomposition tables/references stay an in-process API.
        allowed = {
            "decomposition",
            "loop_handling",
            "loop_min_trip_count",
            "dump_exported_graph",
            "export_whitebox_review",
            "whitebox_review_dir",
            "whitebox_review_filename",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(
                f"unsupported extra_param.pytorch fields: {sorted(unknown)}"
            )
        defaults = {
            "frontend": "export",
            "strict": True,
            # A service request should not silently change its graph because a
            # machine happened to support a legacy tracer.
            "fallback_to_legacy_fx": False,
        }
        defaults.update(raw)
        return TheoFrontendConfig(**defaults)

    def run(self) -> OperatorResult:
        self._input_check()
        frontend_config = self._pytorch_frontend_config()
        # The service schema already puts optional artifacts in extra_param.
        # Keep the existing PyTorch-specific switches under its own namespace.
        param = self.op_input.param
        if param is not None and param.enable_fit:
            eval_config = self._set_eval_config()
            self._adjust_coeff(SimpleNamespace(eval_config=eval_config))
        else:
            eval_config = self._set_eval_config()
        eval_config.set_default_fit_param()
        backend_config = BackendConfig(
            target=self.op_input.target,
            layout_format=self.op_input.layout_format,
            costmodel=self.costmodel_selection,
            eval_config=eval_config,
        )

        from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

        result = pt_to_roofline(
            model_fn=self.pytorch_model(),
            sample_inputs=self.pytorch_sample_inputs(),
            op_name=self.op_name(),
            backend_config=backend_config,
            theo_frontend_config=frontend_config,
        )
        if param is not None and param.enable_fit:
            from core.common.backend_config import resolve_backend
            result = self._post_fit(resolve_backend(backend_config), result)
        return result
