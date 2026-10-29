# 理论极限模型 Tile 切分约束 — 最终实施方案

> 目标：将四项物理约束固化到理论极限后端，使"理论极限"从"理想流水上界"收敛为"物理可达上界"。
> 设计原则：除 Matmul 分核方向外，其余约束一律作为**后端默认逻辑（always-on）**实现，直接复用 `arch/config` 中已存在的物理常量，不新增任何用户配置对象。唯一可配置项 `split_axis` 通过现有 `TileOpContext` + `LogicalOp.attrs` 导入，不新增配置结构。

---

## 一、改动总览

| # | 约束 | 实现方式 | 改动文件 |
|---|------|----------|----------|
| 1 | Vec 指令打断 / UB 上限 | 后端默认逻辑 | `roofline_eval.py` |
| 2 | Vec 最小切分 256B + 并行 reduce 例外 | 后端默认逻辑 | `roofline_eval.py` |
| 3 | Cube tile ≤ L1（已生效）+ 16³ 下限 | 后端默认逻辑 | `matmul_roofline.py`、`cube.py` |
| 4 | Cube 分核轴约束 | 唯一配置项，经 `TileOpContext` 导入 | `entity.py`、`matmul_roofline.py`、`cube_op.py`、`roofline_eval.py`、DSL（可选） |

---

## 二、约束一：Vec 指令打断 / UB 容量上限

**目标**：VEC 类算子按 tile 切片并计入打断开销，单 tile 计算量不超过 UB 容量的一半。

### 改动 1.1 — 打开 VEC 的 interval 模型
文件：`core/backend/theoretical_costmodel/evaluation/roofline_eval.py`（`_convert_to_tile_op`，原 `barrier=False` 两处：line 132、213）

```python
VEC_OPCODES = {TileOpCode.VADD, TileOpCode.VSUB, TileOpCode.VMUL, TileOpCode.VDIV,
               TileOpCode.VEXP, TileOpCode.VREDUCE, TileOpCode.VSEL, ...}  # 见 vec_op.py 的 handler
context = TileOpContext(
    arc_config=self.arc_config,
    core_num=self.aic_core if self._op_core_type(op) == CoreType.AIC else self.aiv_core,
    barrier=op.op_code in VEC_OPCODES,   # VEC 类算子打开 interval
    enable_small_pkt_bw=False,
    split_axis=op.attrs.get("split_axis"),
)
```
效果：`vec_op.py` 既有 `if tile_op.context.barrier: cycles += INTERVAL_CYCLES`（line 65/101/161/259/334/398）自动生效，interval 模型零重写复用。

### 改动 1.2 — UB/2 切片（tile-aware）
文件：`roofline_eval.py`（`_process_vec_op`，原 line 247）

```python
def _process_vec_op(self, op: TileOpEntity):
    copy_in_time = self._vec_copy_in(op)
    self.core_unit_pipe.update_pipe(CoreUnit.AIV_MTE2, copy_in_time)

    ub_cap = self.arc_config.lookup_cache_size(MemLoc.UB)[1]        # 字节
    tile_cap = int(ub_cap * VEC_TILE_UB_RATIO)                     # VEC_TILE_UB_RATIO = 0.5
    available = self.ub_tracker.available() if self.ub_tracker else tile_cap

    sub_tiles = self._split_vec_operand(op, min(tile_cap, available))
    vec_time = 0.0
    for sub in sub_tiles:
        dur = tile_op_dispatch(sub, TileOpType.PLAIN)             # sub.context.barrier 已为 True
        vec_time += dur.latency
    self.core_unit_pipe.update_pipe(CoreUnit.VEC, vec_time / self.aiv_core)
    self.cache_storage.mov_in(op.o_operand, MemLoc.UB)
```
辅助 `_split_vec_operand`：沿可切片轴将输出切成 `ceil(op_bytes / tile_cap)` 份，每份构造带 `offset/raw_shape` 的 `TileEntity`（entity.py:9-28 字段已存在），纯数据并行。

### 改动 1.3 — 新增后端私有常量（不暴露用户）
文件：`core/backend/theoretical_costmodel/evaluation/constants.py`（新增）
```python
VEC_TILE_UB_RATIO = 0.5
```

### 改动 1.4（可选增强）— 中间结果峰值占用动态评估
新建 `UbBudgetTracker`（参考 `core/backend/evaluation/cache_tracker.py` 的 `reserve/occupancy_at`），在 `eval()` 遍历 ops 时对出入 UB 的 tensor `reserve/release`，`available = ub_cap - peak_occupancy`。后端私有、默认开启。

---

## 三、约束二：Vec 最小切分 256B + 并行 reduce 例外

**目标**：切片粒度不低于 `vec_size_single_repeat`（256B）；并行 reduce 不罚启动但限制并行核数。

### 改动 2.1 — 256B 硬下限
文件：`roofline_eval.py`（`_split_vec_operand` 内）
```python
min_bytes = self.arc_config.vec_config.vec_size_single_repeat[dtype]   # 256
tile_cap = max(tile_cap, min_bytes)
```
配合改动 1.1 的 `barrier=True`，小 tile 自然计入一次 `INTERVAL_CYCLES`，避免"伪免费"小块。

### 改动 2.2 — 并行 reduce 例外
文件：`roofline_eval.py`（`_process_vec_op` 内 reduce 分支）
```python
if op.op_code in REDUCE_OPCODES:
    p = op.attrs.get("split_factor") or min(self.aiv_core, non_reduce_dim // repeats_per_core)
    vec_time = total_compute / p   # 不罚启动（barrier 保持 False）
```
- 并行核数 `p = min(aiv_core, 非归约轴可被 256B 整除的份数)`。
- 算子可用 `LogicalOp.attrs` 提供可选提示 `parallelizable_reduce: bool` / `split_factor: int`（复用现有 attrs，不新增字段）。

---

## 四、约束三：Cube tile 上下限（L1 上限 + 16³ 下限）

**目标**：L1 上限保持生效；16³ 下限在 GA 搜索空间内显式锁定。

### 改动 4.1 — L1 上限（无需改动）
理论极限矩阵评估走 `plain_gemm_based_on_snowcat`（`cube_op.py:131`，`version=-1`）。`_process_gemm`（roofline_eval.py:235/239）硬编码 `version=-1`，且 `_convert_to_tile_op`（line 128）把 `MMAD` 转成 `GEMM`，必然命中 snowcat。`plain_mmad`（cube_op.py:178，version=1）不在理论极限路径。snowcat 的 `MatmulRoofline.tiling_valid`（matmul_roofline.py:42-50）已检查 `q_size + k_size > l1_cache_element_cnt`，约束 3a 已正确生效。

### 改动 4.2 — 新增 `cube_fractal` 公开访问器
文件：`core/arch/performance/cube.py`（`ConfiguredCubePredictor`，复用 `predict_cube` 同数据源 cube.py:75-78）
```python
def cube_fractal(self, dtype: DType) -> tuple[int, int, int]:
    dtype_config = self._config["dtypes"][dtype.desc]
    return tuple(int(v) for v in dtype_config["fractal"])   # FP16 → (16, 16, 16)
```

### 改动 4.3 — `get_tiling_range` 锁 16³ 下限
文件：`matmul_roofline.py`（`__init__` + `get_tiling_range`，原 line 52/55）
```python
# __init__
self.cube_fractal = arc_config.performance.cube_fractal(input_d_type)  # (f_m, f_k, f_n)

# get_tiling_range 开头
f_m, f_k, f_n = self.cube_fractal
m_min = max(min(step, self.m), f_m)
n_min = max(min(step, self.n), f_n)
k_min = max(step, f_k)
m_max = max(m_max, f_m); n_max = max(n_max, f_n); k_max = max(k_max, f_k)
```
效果：FP16 下任意 tiling 满足 `tm≥16, tn≥16, tk≥16`，`tiling_valid` 的 L1 占用估算同步正确。

---

## 五、约束四：Cube 分核轴约束（唯一配置项）

**目标**：默认禁止 K 轴分核；算子可经 `split_axis` 声明覆盖允许的切分轴。

### 数据流
```
算子 DSL: T.compute.gemm(a, b, split_axis="M")   # 如 FA 的 QK matmul
  → MirOp 属性 → mir_to_logical_graph.py:85（attrs=dict(op.attrs)，已有）→ LogicalOp.attrs["split_axis"]
  → roofline_eval.py _convert_to_tile_op → TileOpContext.split_axis
  → cube_op.py _call_matmul_snowcat → MatmulRoofline(split_axis=...)
```

### 改动 5.1 — `TileOpContext` 增加 `split_axis`
文件：`core/backend/tile_op_costmodel/entity.py`（原 line 49）
```python
@dataclass
class TileOpContext:
    arc_config: ArcConfig
    core_num: int
    barrier: bool
    enable_small_pkt_bw: bool
    split_axis: str | None = None   # None = 用后端默认 DEFAULT_CUBE_SPLIT_AXIS
    # 同步更新 __eq__ / __hash__
```

### 改动 5.2 — `MatmulRoofline` 接收 `split_axis`
文件：`matmul_roofline.py`（`__init__`，原 line 13）
```python
def __init__(self, input_shapes, input_d_type, output_d_type, arc_config,
             block_dim=None, model_level=ModelLevel.MODEL_L3,
             split_axis: str | None = None):
    ...
    self.split_axis = split_axis or DEFAULT_CUBE_SPLIT_AXIS   # 后端默认 = "forbid_k"
```

### 改动 5.3 — `get_tiling_range` 按 policy 锁定分核轴
文件：`matmul_roofline.py`（`get_tiling_range`，原 line 74-77）
```python
policy = self.split_axis
k_axis = (0, 0) if policy in ("forbid_k", "m_only", "n_only", "mn") else (0, 1)
m_axis = (0, 1) if policy in ("m_only", "free") else (0, 0)
n_axis = (0, 1) if policy in ("n_only", "mn", "free") else (0, 0)
range_list = [
    (m_min, m_max), (n_min, n_max), (k_min, k_max),
    (1, 2),            # 双缓冲
    m_axis, n_axis, k_axis,
]
```

### 改动 5.4 — 透传链（两处）
```python
# roofline_eval.py _convert_to_tile_op
context = TileOpContext(..., split_axis=op.attrs.get("split_axis"))

# cube_op.py _call_matmul_snowcat
matmul = MatmulRoofline(..., split_axis=tile_op.context.split_axis)
```

### 改动 5.5 — DSL 声明（唯一面向算子的改动，可选）
```python
# ops/theo/common/fa/operator.py
T.compute.gemm(a, b, split_axis="M")   # QK matmul 仅 M 轴分核（下游 reduce 依赖）
```
若 `T.compute.gemm` 当前不接受 `split_axis` kwarg，仅需在 compute 调用加一个可选 kwarg 使其进入 MirOp 属性即可；`mir_to_logical_graph` 已自动透传到 `LogicalOp.attrs`，无需额外改动。

### 改动 5.6 — 后端默认常量
文件：`constants.py`（与改动 1.3 同文件）
```python
DEFAULT_CUBE_SPLIT_AXIS = "forbid_k"
```

---

## 六、契约与默认行为

- 约束 1/2/3 全部 always-on，无用户开关。
- `barrier=True` 复用 `vec_op.py` 现有 `INTERVAL_CYCLES` 模型；UB 容量读 `VecConfig.local_mem[UB]`；256B 下限读 `VecConfig.vec_size_single_repeat`；16³ 下限读 `cube_fractal`（复用 `cube.py` 同数据源）。
- Cube 分核默认 `forbid_k`：K 轴禁分核，M/N 自由；算子声明 `split_axis="M"/"N"/"MN"` 覆盖。
- 切片后各 sub-tile 计算结果 == 原整块结果（纯数据并行，等价）。

---

## 七、测试与回归

### 7.1 落地策略
- 约束均 always-on，不提供运行时关闭开关。
- 每阶段单独 PR，PR 内同步更新 `tests/st/theo_ops/` 与 `examples/` 的 golden 值；CI 比对前后数值，理论极限应**变大（更悲观/更真实）**，不应变小。
- 开发期调试环境变量（非用户 API，仅本地二分）：`TILESIM_THEO_TILE_CONSTRAINTS=0`。

### 7.2 新增单测
- `tests/unit/theo/constraints/test_cube_split.py`
  - `test_k_axis_forbidden`：默认 policy 下 K 分核变量恒 == 0。
  - `test_l1_overflow_rejected`：超大 shape 的 `optimize()` 返回 `best_tiling` 必满足 `tiling_valid`。
  - `test_qk_m_only`：传 `split_axis="M"`，M 轴可为 1、K 轴恒 0。
- `tests/unit/theo/constraints/test_cube_fractal.py`
  - `test_fractal_floor`：FP16 下 `m=n=k=8`，GA 返回 `tm≥16, tn≥16, tk≥16`。
- `tests/unit/theo/constraints/test_vec_tile.py`
  - `test_small_vec_interval`：bytes<256B 的 vec op，在 `barrier=True` 下 `cycles > compute_only`。
  - `test_ub_tile_split`：超 UB 一半的大 vec op，`_process_vec_op` 产生 ≥2 个 sub-tile。
  - `test_parallel_reduce`：reduce 算子不罚启动，VEC 时间按并行核折算。

### 7.3 数值校验
选 matmul、layernorm、softmax、FA-QK 确认开启约束后理论极限变大；FA-QK 因 `split_axis="M"` 比 `free` 更悲观（更接近真实）。

---

## 八、分阶段落地

| 阶段 | 范围 | 风险 | 文件改动 |
|------|------|------|----------|
| **Phase A** | 约束 3 + 4（Cube） | 低 | `matmul_roofline.py`、`entity.py`、`cube.py`（+访问器）、DSL（可选 split_axis kwarg） |
| **Phase B** | 约束 1 + 2（Vec） | 中 | `roofline_eval.py`（`_convert_to_tile_op` 改 barrier、`_process_vec_op` 改切片）、可选 `ub_budget_tracker.py` |

默认策略：全部 always-on 合入，无用户开关，分阶段 PR + golden 值同步更新。

---

## 附录：代码位置索引

| 资产 | 位置 | 本次用途 |
|------|------|----------|
| `_process_vec_op` | roofline_eval.py:247 | Vec tile-aware 改造点 |
| `barrier=False`（两处） | roofline_eval.py:132, 213 | 改为 VEC 类 `barrier=True` |
| `plain_*_op` | vec_op.py:52-400 | `barrier→INTERVAL_CYCLES` 已具备，打开即用 |
| `VecConfig.vec_size_single_repeat` | config.py:47 | 256B 下限来源 |
| `VecConfig.local_mem` | config.py:77 | UB 容量字节 |
| `lookup_cache_size(L1/UB)` | config.py:147-154 | L1/UB 容量 |
| `TileOpContext` | entity.py:48-73 | 新增 `split_axis` 字段 |
| `LogicalOp.attrs` | graph.py:29 | `split_axis` 透传入口（已有） |
| `mir_to_logical_graph` | mir_to_logical_graph.py:85 | `attrs=dict(op.attrs)`（已有） |
| `plain_gemm_based_on_snowcat` | cube_op.py:131 | 理论极限 GEMM 入口（version=-1，主路径） |
| `_call_matmul_snowcat` | cube_op.py:97 | 传入 `split_axis` |
| `plain_mmad` / `plain_gemm_based_on_l1_pipe` | cube_op.py:178 / 24 | 不在理论极限路径（version=1），不涉及 |
| `MatmulRoofline.tiling_valid` | matmul_roofline.py:42-50 | L1 上限（已生效） |
| `MatmulRoofline.get_tiling_range` | matmul_roofline.py:52-79 | 16³ 下限 + 分核锁定 |
| `ConfiguredCubePredictor.predict` | cube.py:73-95 | 读 `fractal`（新增公开访问器复用） |
| `CacheTracker`（参考） | cache_tracker.py | UB 跟踪实现范式 |
