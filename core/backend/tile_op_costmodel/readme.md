# TileOp Costmodel 使用和实现

## 实现

`TileOpCode` 表示 TileOp 名称，前端 DSL、TS-MIR 和后端 costmodel 应尽量复用同一组 opcode。

`TileOpType` 表示旧版 registry 的后端实现类型。当前保留：

- `TileOpType.PLAIN`
- `TileOpType.ASCEND_C_API`

其中 `ASCEND_C_API` 用于 Ascend C API 源码风格 costmodel：一个高阶
TileOp 可以由多个底层 CCE 指令组成，但单个 TileOp costmodel 只能覆盖一种
pipeline 类型，例如 VEC-only 或 MTE1-only。跨 pipeline 的逻辑必须拆成多个
TileOp，由 eval 的依赖关系负责组装。

当前 `ASCEND_C_API` 已支持 VEC pipeline 的基础算术、cast 和 last-dim reduce。
其中 reduce 的指令组合参考 Ascend C `BlockReduce*` / `WholeReduce*` 路径；
910B3 的 `VCADD/VCMAX/VCGMAX/VCGMIN` 已接入独立 micro-benchmark 曲线。
其他暂缺 intrinsic 配置时，需要补 micro-benchmark 曲线后再接入，避免按整算子特调。

## CCE 下探与架构

TileOp costmodel 支持两层输出：

- 当前层求值结果：`latency`、`cycles`、`unit_latency` 等原有字段。
- 下探结果：`TileOpLatency.cce_list`，表示该 TileOp 展开的底层 CCE 指令序列。
  每条指令用 `VInst` 表示，参数字段保持强类型，例如 `dtype` 使用 `DType`。

调用 `tile_op_dispatch_cce(...)` 时，支持下探的 TileOp 只返回
`cce_list`，不在当前 TileOp 层求值，`latency/cycles` 为 0。这样高阶 API 可以先
展开成中间 API，再继续下探到 `vadd`、`vexp`、`vcopy` 这类 CCE 指令；同一个中间
API（例如 Add）被直接调用时也可以复用同一套下探逻辑。

CCE list 可以交给独立 CCE costmodel 求值：

```python
from core.backend.tile_op_costmodel.ascend_c_api import predict_cce_cycles
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce

lowered = tile_op_dispatch_cce(tile_op, TileOpType.ASCEND_C_API)
result = predict_cce_cycles(tile_op.context.arc_config, lowered.cce_list)
```

`core.backend.tile_op_costmodel.predict_tileop` 和 `tile_op_dispatch(...)` 公共入口保持正常求值；
`tile_op_dispatch_cce(...)` 只用于 TileOp costmodel 内部递归下探。

当前独立 CCE costmodel 先覆盖 VEC CCE 指令；MTE/CUBE/FIXPIPE 等组件后续按稳定的
CCE 参数 schema 继续补到同一个入口。

`EXP` 是一个底层样例：它本身注册在 `ASCEND_C_API` version 1，按
`TEXP_IMPL/TUnary` 源码直接下探成
`SET_MASK_COUNT -> VMASK -> VEXP(逐行) -> PIPE_BARRIER -> SET_MASK_NORM -> VMASK`
组成的 CCE list；外层正常求值时再把这串 `VInst` 指令交给 `predict_cce_cycles`。

`@tile_op_handler` 可以用 `arch` 参数注册架构族特化实现：

```python
from core.arch.names import ArchFamily

@tile_op_handler(opcode=TileOpCode.ADD, op_type=TileOpType.ASCEND_C_API, arch=ArchFamily.A2_A3)
def add_a2a3(tile_op: TileOpEntity) -> TileOpLatency:
    ...
```

`arch` 使用 `ArchFamily`，目前对应 `a2a3`、`a5`。没有特化注册时会自动使用通用实现，
因此旧模型不需要一次性迁移。

工程模型可以通过 `CostModelSelection(suite=CostModelSuite.ASCEND_C_API,
fallback_suite=CostModelSuite.DEFAULT)` 选择这套实现。已注册的 VEC TileOp 走
`ASCEND_C_API`；未注册的 TileOp（例如 `copy`、`gemm`、`mmad`）按 fallback suite
继续走默认模型。这样可以逐步把 Ascend C 高阶 API 下探为可复用 TileOp costmodel，
同时保持单个 TileOp 只对应一种 pipeline。

新代码统一使用 `TileOpLatency.cce_list` 表示下探后的 CCE/VInst 序列。

TileOp 函数使用 `@tile_op_handler` 注册：

```python
@tile_op_handler(opcode=TileOpCode.ADD, op_type=TileOpType.ASCEND_C_API, version=0)
def ascend_c_api_add(tile_op: TileOpEntity) -> TileOpLatency:
    ...
```

要求：

- 输入类型显式声明为 `TileOpEntity`。
- 返回类型显式声明为 `TileOpLatency`。
- `version` 为整数；同一 opcode/type 不指定版本调用时使用最高版本。

## 调用

内部调用入口：

```python
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
```

对外调用入口：

```python
import tilesim as ts

result = ts.predict_tileop_with_selection(
    tile_op=tile_op_entity,
    arch=ts.ArchName.N910B1,
    selection=ts.TileOpModelSelection(
        suite=ts.TileOpModelType.ASCEND_C_API,
        fallback_suite=ts.TileOpModelType.PLAIN,
    ),
)
```

独立 PTO ISA API 和 PyPTO TileOp costmodel 均已下线。
