import uuid

import pytest

from core.frontend.adaptor.pytorch.export_fx_graph import export_fx_graph_model

torch = pytest.importorskip("torch")
from torch.library import Library, impl, impl_abstract  # noqa: E402


_LIBS = []


def _register_unary_custom_op(op_name):
    namespace = f"tilesim_ut_{uuid.uuid4().hex}"
    lib = Library(namespace, "DEF")
    _LIBS.append(lib)
    lib.define(f"{op_name}(Tensor x) -> Tensor")

    @impl(lib, op_name, "CompositeExplicitAutograd")
    def _impl(x):
        return torch.empty_like(x)

    @impl_abstract(f"{namespace}::{op_name}")
    def _abstract(x):
        return torch.empty_like(x)

    return namespace, getattr(getattr(torch.ops, namespace), op_name).default


def test_custom_op_uses_pytorch_reference():
    op_name = f"use_ref_{uuid.uuid4().hex}"
    _namespace, target = _register_unary_custom_op(op_name)

    def reference(x):
        return x * x + x

    class Model(torch.nn.Module):
        def forward(self, x):
            return target(x)

    nodes, _outs, report = export_fx_graph_model(
        Model(),
        [torch.empty((2, 3))],
        custom_op_references={target: reference},
    )

    assert op_name not in [node.op for node in nodes]
    assert {"mul", "add"}.issubset({node.op for node in nodes})
    assert report["custom_op_lowering"]["records"][0]["strategy"] == "pytorch_reference"


def test_export_preserves_repeated_tensor_operands():
    class Model(torch.nn.Module):
        def forward(self, x):
            return x * x

    nodes, _outs, _report = export_fx_graph_model(Model(), [torch.empty((2, 3))])

    mul = next(node for node in nodes if node.op == "mul")
    assert len(mul.inputs) == 2
    assert mul.inputs[0] == mul.inputs[1]
    assert len(mul.input_shapes) == 2
    assert len(mul.input_dtypes) == 2


def test_custom_op_falls_back_to_export_decomposition_table():
    op_name = f"use_decomp_{uuid.uuid4().hex}"
    _namespace, target = _register_unary_custom_op(op_name)

    def decomposition(x):
        return x + x

    class Model(torch.nn.Module):
        def forward(self, x):
            return target(x)

    nodes, _outs, report = export_fx_graph_model(
        Model(),
        [torch.empty((2, 3))],
        decomposition_table={target: decomposition},
    )

    assert op_name not in [node.op for node in nodes]
    assert "add" in [node.op for node in nodes]
    assert report["custom_op_lowering"]["records"][0]["strategy"] == "export_decomposition"


def test_custom_op_without_reference_or_decomposition_stays_unresolved():
    op_name = f"use_unresolved_{uuid.uuid4().hex}"
    _namespace, target = _register_unary_custom_op(op_name)

    class Model(torch.nn.Module):
        def forward(self, x):
            return target(x)

    nodes, _outs, report = export_fx_graph_model(Model(), [torch.empty((2, 3))])

    assert op_name in [node.op for node in nodes]
    assert report["custom_op_lowering"]["records"][0]["strategy"] == "unresolved"
