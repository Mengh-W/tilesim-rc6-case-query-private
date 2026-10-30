# Native ENG model inputs

ENG models use the existing `op_input_convert()` and `run()` APIs.
There is no separate workload or business-input API. Platform schemas, attribute
aliases and unused-attribute warnings belong to their calling adapters.

Pass `target`, `input_shapes`, `output_shapes`, `input_dtypes`,
`output_dtypes`, and optionally `layout_format` and `extra_param`.
Models validate supported shapes/dtypes/layouts in `_input_check()` before deriving
DSL parameters in `_dynamic_shape_assign()`. Native `input_dict` callers remain
supported.

A2/A3 RmsNorm accepts shapes for x and gamma, with y and rstd outputs.
A2/A3 LayerNormV3 accepts x, gamma and beta, with y, mean and rstd outputs.
Gamma/beta must be one-dimensional and match x's last dimension; statistics
retain that dimension with extent one. The existing five/six-input forms with
three scalar auxiliary tensors remain supported. Both forms derive the same DSL
parameters. These models do not expose a configurable epsilon parameter.

A5 models retain their existing architecture-specific input contracts:
RmsNorm preserves gamma rank and supports `extra_param.epsilon`; MatMul uses its
native transpose flags. Architecture dispatch is performed by the registered
model's `op_input_convert()` and constructor.

Example (A2/A3):
```python
from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import BackendType, OpType
from core.common.op_registry import init_registry, op_registry

init_registry()
handler = op_registry.get_handler(OpType.RmsNorm, BackendType.ENG)
op_input = handler.op_input_convert({
    "target": BuiltinHardwareTarget(ArchName.N910B1),
    "input_shapes": [[2, 3, 128], [128]],
    "output_shapes": [[2, 3, 128], [2, 3, 1]],
    "input_dtypes": ["FLOAT16", "FLOAT16"],
    "output_dtypes": ["FLOAT16", "FLOAT32"],
    "layout_format": "ND",
})
result = handler(op_input).run()
```
