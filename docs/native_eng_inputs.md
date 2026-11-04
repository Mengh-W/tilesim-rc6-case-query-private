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


## Native semantic parameters

The following parameters are accepted through extra_param. They are model
parameters, independent of any platform workload schema. Model capability and
value validation runs in _input_check before evaluation.

| Model | Parameters | Current support |
| --- | --- | --- |
| Add | alpha (default 1) | Only numeric 1; bool is rejected |
| Softmax / Concat | axis (default None) | Omitted or last axis; positive/negative integer axes |
| A2/A3 MatMul | transpose_x1, transpose_x2, has_bias | All must be boolean false |
| A5 MatMul | transpose_x1, transpose_x2, has_bias | Existing BF16 TN/no-bias model restrictions |
| RmsNorm / LayerNorm | axis, normalized_shape, epsilon | normalized_shape must equal gamma shape |
| A2/A3 Norm | epsilon (default None) | Explicit values are rejected: scalar-tensor contents are not bound |
| A5 RmsNorm | epsilon (default 1e-6) | Finite nonnegative number, bound to the native tiling/DSL parameter |
| LayerNormV3 | variant (default LayerNormV3) | LayerNorm or LayerNormV3; V2/V4 are rejected |

A5 RmsNorm supports multidimensional gamma when axis is omitted. Explicit
last-axis normalization requires one-dimensional gamma. A2/A3 Norm continues
to require one-dimensional gamma.

These models use StrictOperatorExtraParam so unknown extra_param keys raise
an error instead of being silently dropped. Existing input_dict callers can
also provide these canonical semantic names; op_input_convert binds them to
the same typed parameters and rejects conflicting values supplied through both
interfaces. For flattened A2/A3 row/col input_dict, axis refers to that rank-2
representation. Native APIs do not interpret platform aliases such as dim,
trans_a or eps; callers map those to axis, transpose_x1 or epsilon.

A5 MatMul keeps its historical input_dict default transpose_x2=True; its tensor
interface keeps transpose_x2=False by default and therefore requires an explicit
True for the modeled TN branch. No new compute branches are introduced.
