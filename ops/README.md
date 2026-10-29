# TileSim Ops Layout

`ops/` hosts operator-level models. Each operator lives in its own directory,
co-locating the operator wrapper, DSL kernel, and (when needed) tiling
strategy. Frontend modeling logic, API registration, and backend evaluation
share the same entry point, which makes review and migration easier.

## Top-level Layout

```text
ops/
  eng/                                # engineering-reachable models
    <op_name>/                         # group implementations by operator
      __init__.py
      operator.py                     # optional architecture dispatcher
      common/                         # shared implementation
        operator.py
        dsl.py                        # optional when not arch-specific
        tiling.py                     # optional
        __init__.py
      a2a3/                           # A2/A3/910B-series specific implementation
        operator.py
        dsl.py
        tiling.py                     # optional
        __init__.py
      a2a3_ascend_c/                   # A2/A3 Ascend C implementation
        operator.py
        dsl.py
        tiling.py                     # optional
        __init__.py
      a5/                             # A5/Arch35 VF specific implementation
        operator.py
        dsl.py
        tiling.py                     # optional
        __init__.py
    adaptors/                         # external IR simulation entries
      __init__.py
      <hivm|ttir>/
        __init__.py
        common/
          __init__.py
          operator.py                 # adaptor implementation and registration
  theo/                               # theoretical-limit models
    common/                           # currently all theo ops live here
      <op_name>/
        operator.py
        dsl.py                        # optional when no DSL is needed
        __init__.py
      adaptors/                       # IR adaptors (ttir)
```

Naming conventions:

- `eng` — engineering-reachable models.
- `theo` — theoretical-limit models.
- `common` — implementations shared across architectures.
- `a5` — A5/Arch35 specific ops (VF operators must land here).
- `a2a3` — A2/A3/910B series specific ops.
- `a2a3_ascend_c` — A2/A3 implementations using the Ascend C API costmodel.
- `<op_name>` — `snake_case`, e.g. `add`, `matmul_l0`, `fused_infer_attention`,
  `add_rms_norm`.
- `operator.py` — implementation class under an architecture directory:
  input checks, dynamic-shape assignment, DSL binding, tiling selection,
  core mapping, and costmodel selection. A sole implementation registers
  itself with a class decorator. Multi-implementation operators additionally
  have a root `operator.py` that registers an architecture dispatcher;
  variants behind that dispatcher do not register themselves.
- `dsl.py` — `@T.prim_func` kernel for this operator, including all
  `T.define_symbol`, `T.task`, `T.copy`, `T.compute.*`, `T.QueuePipe`, and
  `T.BroadcastPipe` definitions.
- `tiling.py` — operator-specific tiling strategy / shape-to-tile derivation.
- `__init__.py` — exports the stable public entry points (operator class, DSL
  function, extra-param class) so external callers do not depend on internal
  file names.

## Engineering Model (`ops/eng/`)

Engineering-reachable models simulate the actual AIC/AIV execution pipeline.

Single implementations register themselves in `<arch>/operator.py`:

```python
from core.common.entity import BackendType, OpType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

@op_registry.register(OpType.MatMul, BackendType.ENG)
class EngMatmulL0(EngineeringOperator):
    ...
```

The architecture package exports its implementation class, for example
`from ops.eng.matmul_l0.a2a3 import EngMatmulL0`. Single-implementation
operators do not need a root `operator.py`.

Each operator owns its architecture directories; only supported variants
need to exist. For example, `rms_norm/` and `moe_gating_topk/` each contain
`a2a3/` and `a5/`, with the registered architecture dispatcher in the operator's
root `operator.py`. The root `__init__.py` exports this dispatcher, so callers
can use `from ops.eng.rms_norm import EngRmsNorm` (and similarly for
`moe_gating_topk`). A dispatcher alone does not need a `common/` directory.
The `hc_pre_linear` entry exports an auxiliary implementation without
registering it as `HcPre`; the fused `hc_pre` operator retains that registration.

- `ops/eng/<op_name>/common/` — shared operator implementations.
- `ops/eng/adaptors/<hivm|ttir>/` — external IR simulation entries, grouped
  separately from concrete operators. Each adaptor defines and registers
  its class in `common/operator.py` and exports it from `common/__init__.py`.
- `ops/eng/<op_name>/a2a3/` — A2/A3 models such as `matmul_l0`, `add`,
  `softmax`, and `fused_infer_attention`.
- `ops/eng/<op_name>/a2a3_ascend_c/` — `ffn`, `flash_attention`,
  `layer_norm_v4`, and `quant_lightning_indexer`. The directory name carries
  the implementation kind; registered OpType names and public classes remain
  unchanged (for example, `FlashAttentionAscendC` / `EngFlashAttentionAscendC`).
- `ops/eng/<op_name>/a5/` — A5/Arch35 VF models such as `add_rms_norm`
  and `sparse_flash_attention`.

Shared helper modules such as `_cv_mapping.py` stay at the engineering root
(e.g. `ops/eng/_cv_mapping.py`). Model-family-specific hot ops that are
not regular registered operators live under an underscore-prefixed directory
such as `ops/eng/_deepseek_v4_hot_ops/`.

## Theoretical Model (`ops/theo/`)

Theoretical-limit models use a lighter DSL form; task scheduling and CV
synchronization are generally not part of theoretical-limit prediction.

Currently all theoretical operators live under `ops/theo/common/`:
`add`, `mul`, `matmul`, `softmax`, `rms_norm`, `fused_infer_attention`,
`reduce_max`, `compressor`, `mrope_custom`, `hc_custom`, ... If a theoretical
operator has a DSL or symbolic program it goes into `dsl.py`; otherwise the
directory contains only `operator.py` and `__init__.py`.

IR adaptors for the theoretical path live under `ops/theo/common/adaptors/`
(e.g. `ttir/` with `ttir_adapter.py`, `ttir_utils.py`, `loop_analyzer.py`,
`triton_op.py`).

## Adding a New Operator

1. Pick the backend bucket: `eng` or `theo`.
2. Pick the architecture bucket:
   - `common` if the implementation has no architecture dependency.
   - `a5` for A5/Arch35 VF operators.
   - `a2a3` for A2/A3/910B-series specific operators.
   - `a2a3_ascend_c` for A2/A3 Ascend C API models.
3. For engineering models, create:
   ```text
   ops/eng/<op_name>/
     __init__.py
     operator.py       # only when architecture dispatch is needed
     <arch>/
       __init__.py
       operator.py
       dsl.py          # optional
       tiling.py       # optional
   ```
   Theoretical models retain `ops/theo/<arch>/<op_name>/operator.py` and
   `__init__.py`, with an optional `dsl.py`.
4. Define the engineering class in `<arch>/operator.py`, importing its
   kernel from `dsl.py` via `operator_dsl = kernel_func`. For a single
   implementation, decorate the class with
   `@op_registry.register(OpType.X, BackendType.ENG)`. For multiple
   implementations, register only the
   dispatcher in the root `operator.py`; remove registration decorators from
   its variants to avoid overwriting the same registry key. Theoretical
   classes keep their `@op_registry.register` decorator.
5. Architecture packages export their implementation class, DSL functions,
   and extra-param classes. If a root dispatcher exists, export it from
   the root `__init__.py`.
6. Verify with an import smoke test:
   ```bash
   PYTHONPATH=. python -c "from ops.eng.<op_name>.a2a3 import <OpClass>; print('OK')"
   ```

## Rules

- One operator per directory. Do not split wrapper and DSL across distant
  folders.
- `dsl.py` only contains `@T.prim_func` kernels and supporting symbol
  definitions. Decorate the sole implementation class or the root dispatcher
  for registration. Tiling selection and core mapping belong in
  `<arch>/operator.py`.
- AIC/AIV producer-consumer communication must use `QueuePipe` or
  `BroadcastPipe` plus `push/pop`. Do not use ad hoc GM workspace `copy` to
  express CV synchronization.
- Materialized pipe traffic may still use `T.copy(pop_value, local_buffer, ...)`
  to model the workspace read cost. The dependency must come from `pop`, not
  from address aliasing.
- Use `bind="same_cv_group"` for inter-task CV communication and
  `bind="same_subtask"` only for local AIC/AIV communication inside one MIX
  task.
- The registry auto-discovers operators by walking `ops.eng` and `ops.theo`
  via `OpRegistry.register_modules()`. No manual import list is required.

## Structure Guard

`tests/ut/ops/engineering_model/test_ops_structure.py` enforces:

- No `operator.py` embeds DSL kernels.
- Each architecture directory has `operator.py` and `__init__.py`; each
  engineering operator's parent directory has `__init__.py` for discovery.
- IR adaptors are grouped under `eng/adaptors/`.
- Engineering models use operator-first directories with architecture variants
  (`common`, `a2a3`, `a2a3_ascend_c`, `a5`); theoretical models retain
  `common/<op_name>`.
- Ascend C models live in their own variant directory, and registry discovery
  resolves the public operator names in a fresh process.
- Legacy `ops/engineering_model/` and `ops/theoretical_model/` directories
  are gone.
