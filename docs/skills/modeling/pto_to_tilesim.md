# PTO-Kernel → TileSim 建模指南

你的任务是将一个 PTO-Kernel（华为昇腾加速器的伪内核实现）翻译为 TileSim 工程模型，用于性能估算。

用户会提供 PTO-Kernel 的代码或描述。请按照下面的步骤完成建模，最终生成一个可运行的 `EngineeringOperator` 实现文件。

---

## 第一步：读懂 PTO-Kernel

从 PTO-Kernel 代码中提取以下信息，用表格或注释形式列出：

**1. 计算图（Compute Graph）**
- 输入/输出张量：名称、shape、dtype
- 计算阶段：每个阶段做什么计算（MatMul、ReLU、Softmax 等）
- 阶段间数据流：哪个阶段的输出是下一阶段的输入

**2. 核类型划分（Core Assignment）**
- AIC（Cube 核）：负责矩阵乘（GEMM/MMAD），从 L1 读取数据
- AIV（Vector 核）：负责逐元素激活（ReLU/GELU/Softmax 等），从 UB 读取数据
- MIX：同一 Task 内同时包含 AIC 和 AIV 阶段

**3. 存储层次（Memory Hierarchy）**
```
GM (Global Memory)    ← 输入输出，跨核共享，带宽最低
L2                    ← 自动缓存，由 cache_simulator 模拟
L1                    ← AIC 本地，A/B 矩阵分块驻留
L0A / L0B             ← AIC 内 L0 输入缓冲
L0C                   ← AIC 内 L0 输出缓冲（mmad 结果）
UB (Unified Buffer)   ← AIV 本地，vector 计算缓冲
```

**4. 同步点（Sync Points）**
- AIC → AIV：AIC fixpipe 完成后 set_flag，AIV mte2 等待 wait_flag
- AIV → AIC：AIV mte3 完成后 set_flag，AIC mte2 等待 wait_flag
- 同核内顺序依赖：用 barrier（需要刷新 pipe 的场景）

**5. Tiling 参数**
- 哪些维度被分块（M、N、K、序列长度等）
- 分块大小是固定常量还是调优参数
- 是否有多级 tiling（L1 tiling + L0 tiling）

---

## 第二步：设计 DSL 函数骨架

根据上面分析，写出 DSL 函数框架：

```python
# 1. 定义 dynamic symbol（运行时赋值的维度）
DIM_A, DIM_B, ..., DTYPE = T.define_symbol(N)

# Tiling 参数（通过 tuning_candidates 传入）
TM, TN, TK = T.define_symbol(3)

def my_operator(
    input_a: Tensor(shape=[DIM_A, DIM_B], dtype=DTYPE, mem_loc=MemLoc.GM),
    weight:  Tensor(shape=[DIM_B, DIM_C], dtype=DTYPE, mem_loc=MemLoc.GM),
    output:  Tensor(shape=[DIM_A, DIM_C], dtype=DTYPE, mem_loc=MemLoc.GM),
    tm=TM, tn=TN, tk=TK,   # tiling 参数作为函数默认参数
):
    # ... Task body
```

**Task 类型选择：**
- 纯 AIC 计算（只有 GEMM）→ `CoreType.AIC`，Task 名含 "cube" 或 "matmul"
- 纯 AIV 计算（只有 vector op）→ `CoreType.AIV`，Task 名含 "vec"
- AIC + AIV 流水线（含 set/wait_flag）→ `CoreType.MIX`，单 Task 包含所有阶段

---

## 第三步：编写各计算阶段

### AIC MatMul 阶段模板

```python
# 外层：N 维度 tiling
n_tiles = T.ceil(N / tn)
for n_idx in range(n_tiles):
    n_start = n_idx * tn
    n_end = T.min((n_idx + 1) * tn, N)
    n_size = n_end - n_start

    out_l0c = Tensor(shape=[tm, n_size], dtype=DTYPE, mem_loc=MemLoc.L0C)

    # 内层：K 维度 tiling（累加方向）
    k_tiles = T.ceil(K / tk)
    for k_idx in range(k_tiles):
        k_start = k_idx * tk
        k_end = T.min((k_idx + 1) * tk, K)
        k_size = k_end - k_start

        # GM → L1
        a_l1 = Tensor(shape=[tm, k_size], dtype=DTYPE, mem_loc=MemLoc.L1)
        T.TileOp.copy(a_l1, A[m_start:m_end, k_start:k_end])
        b_l1 = Tensor(shape=[k_size, n_size], dtype=DTYPE, mem_loc=MemLoc.L1)
        T.TileOp.copy(b_l1, B[k_start:k_end, n_start:n_end])

        # L1 → L0
        a_l0 = Tensor(shape=[tm, k_size], dtype=DTYPE, mem_loc=MemLoc.L0A)
        T.TileOp.copy(a_l0, a_l1)
        b_l0 = Tensor(shape=[k_size, n_size], dtype=DTYPE, mem_loc=MemLoc.L0B)
        T.TileOp.copy(b_l0, b_l1)

        # 矩阵乘累加
        T.TileOp.mmad(out_l0c, a_l0, b_l0)

    # L0C → GM（经 FIXPIPE 输出）
    T.TileOp.copy(output[m_start:m_end, n_start:n_end], out_l0c)
```

**注意：**
- `gemm` 用于 L1→L0C 直接算（不经 L0A/L0B），适合 Q@K 形式；`mmad` 用于 L0A/L0B→L0C 累加
- L0C→GM 的 copy 代表 fixpipe 输出，会映射到 `AIC_FIXPIPE` CoreUnit
- 如果 A 矩阵在 K-loop 中多次复用（weight constant），可用 `if k_idx == 0` 只加载一次

### AIV Vector 阶段模板

```python
# GM → UB → 计算 → UB → GM
data_ub = Tensor(shape=[m_size, n_size], dtype=DTYPE, mem_loc=MemLoc.UB)
T.TileOp.copy(data_ub, data_gm[m_start:m_end, 0:n_size])   # AIC_MTE2 / AIV_MTE2

# 逐元素激活
T.TileOp.relu(data_ub, data_ub)           # VEC（就地计算）
# 或其他 vector op：
# T.TileOp.gelu(out_ub, data_ub)
# T.TileOp.exp(out_ub, data_ub)
# T.TileOp.reduce_sum(result_ub, data_ub, config={'reduce_axis': 1})

T.TileOp.copy(data_gm[m_start:m_end, 0:n_size], data_ub)   # AIV_MTE3
```

### AIC-AIV 同步模板

```python
# AIC Stage 完成后通知 AIV
T.TileOp.set_flag(config={
    "flag_id": T.str_con('prefix_', loop_idx),   # 多核时用 loop_idx 区分
    "src_unit": CoreUnit.AIC_FIXPIPE,             # AIC 侧最后完成的 pipe
    "dst_unit": CoreUnit.AIV_MTE2,                # AIV 侧等待的 pipe
})

# AIV Stage 开始前等待
T.TileOp.wait_flag(config={
    "flag_id": T.str_con('prefix_', loop_idx),
    "src_unit": CoreUnit.AIC_FIXPIPE,
    "dst_unit": CoreUnit.AIV_MTE2,
})

# AIV Stage 完成后通知 AIC（反向）
T.TileOp.set_flag(config={
    "flag_id": T.str_con('prefix2_', loop_idx),
    "src_unit": CoreUnit.AIV_MTE3,
    "dst_unit": CoreUnit.AIC_MTE2,
})

T.TileOp.wait_flag(config={
    "flag_id": T.str_con('prefix2_', loop_idx),
    "src_unit": CoreUnit.AIV_MTE3,
    "dst_unit": CoreUnit.AIC_MTE2,
})
```

**规则：**
- `flag_id` 在算子内全局唯一；多核时必须拼接 loop 索引（`T.str_con('name_', i)`）
- `src_unit` 是发出信号一侧最后完成的 CoreUnit；`dst_unit` 是接收信号一侧开始等待的 CoreUnit
- set_flag 必须在 wait_flag 之前（按 DSL 顺序）

---

## 第四步：编写 EngineeringOperator 类

实现类放在 `ops/eng/my_op/a2a3/operator.py`。单实现直接在类上注册；多实现才需要在算子根目录增加 `operator.py`，注册架构分发类。

```python
from core.common.backend_config import OptimType, TaskIndexConfig, OptimConfig
from core.common.entity import MemLoc, DType
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

class EngMyOp(EngineeringOperator):

    @property
    def operator_dsl(self):
        return my_dsl_function   # 或 [dsl1, dsl2] 多阶段

    @property
    def optim_type(self) -> OptimType:
        return OptimType.GENERAL_BY_SEQ_OPTIM

    def _input_check(self):
        """校验 input_dict 包含必要的 key"""
        if self.op_input.input_dict:
            required = {'dim_a', 'dim_b', 'dtype'}
            for key in required:
                if key not in self.op_input.input_dict:
                    raise ValueError(f"Missing key: {key}")

    def _dynamic_shape_assign(self) -> dict:
        """将运行时数值绑定到 DSL symbol"""
        d = self.op_input.input_dict
        if d:
            return {
                "DIM_A": d['dim_a'],
                "DIM_B": d['dim_b'],
                "DTYPE": DType.from_str(d['dtype']),
            }
        # Fallback：从 input_shapes 推断
        shapes = self.op_input.input_shapes
        return {
            "DIM_A": shapes[0][0],
            "DIM_B": shapes[0][1],
            "DTYPE": self.op_input.input_dtypes[0],
        }

    def _set_optim_config(self) -> OptimConfig:
        """配置 Task 维度如何切分到多核"""
        task_index_configs = {
            "my_task": [
                TaskIndexConfig(
                    index_name="i",      # Task 的哪个循环索引
                    seq_num=0,           # 外层维度优先（0 = 最外层）
                    split_core_stride=1, # 每核分到 1 个 tile（-1 = 不切分）
                    enable_swizzle=False # 是否启用 Z 形遍历
                ),
                # 如果有多维 Task，继续添加更多 TaskIndexConfig
            ]
        }
        return OptimConfig(
            optim_method=self.optim_type,
            tuning_candidates=self.op_input.param.tuning_candidates,
            task_index_config=task_index_configs,
        )
```

**TaskIndexConfig 参数说明：**
- `seq_num`：决定多核分配的循环层级，0 = 最外层，值越大越靠内
- `split_core_stride=1`：沿该索引均分所有核；`-1` 表示不在该维度切分
- `enable_swizzle=True`：使相邻核访问相邻的 N-tile，提升 L2 命中率（N 维度通常开）

---

## 第五步：确定 OpType 注册

只有一个实现时，在 `ops/eng/my_op/a2a3/operator.py` 的类定义上注册：

```python
from core.common.entity import OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

@op_registry.register(OpType.XXX, BackendType.ENG)  # 选合适的 OpType
class EngMyOp(EngineeringOperator):
    ...
```

架构目录的 `__init__.py` 导出 `EngMyOp`。如果有多个架构实现，只在根 `operator.py` 的分发类上注册，各架构实现类不注册，避免覆盖同一注册项。

| 计算类型 | CoreType | 推荐 OpType |
|---------|---------|------------|
| 纯矩阵乘 | AIC | `OpType.MatMul` |
| FFN（MatMul + 激活）| MIX | `OpType.AddMM` |
| FlashAttention | MIX | `OpType.FlashAttention` 或 `PTO_FA` |
| 纯 Vector（ReLU/GELU/LayerNorm）| AIV | `OpType.Relu` / `OpType.Gelu` |
| 自定义 fused op | MIX | 找最接近语义的 OpType |

OpType 决定了 CoreType，进而决定该算子默认使用哪种核。如果没有完全匹配的 OpType，可以复用语义最接近的（如用 `AddMM` 代表带激活的矩阵乘）。

---

## 第六步：验证

生成代码后，按以下步骤验证：

**1. 导入测试（无运行时错误）**
```bash
python -c "from ops.eng.my_op.a2a3 import EngMyOp; print('OK')"
```

**2. 运行单配置**
```python
from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam
inp = OperatorInput(
    target=BuiltinHardwareTarget(
        ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=1,
    ),
    input_dict={"dim_a": 128, "dim_b": 256, "dtype": "FP16"},
    param=OperatorExtraParam(tuning_candidates=[{"TM": 32, "TN": 64, "TK": 32}]),
)
result = EngMyOp(inp).run()
print(f"latency={result.latency:.4f} us")
print(f"cube={result.aic_cube_time:.4f} vec={result.aiv_vec_time:.4f}")
```

**3. 可选：与 BY_PREDECESSOR 对比，检查 trace**
```python
from core.common.backend_config import EvaluationType

class PredMyOp(EngMyOp):
    @property
    def eval_type(self): return EvaluationType.ENG_PIPE_BY_PREDECESSOR

PredMyOp(inp).run()
# trace 自动写入 output/<op_name>/trace.json
```

```bash
# 在终端查看 trace 摘要
python -m core.common.view_output trace <op_name>

# 列出所有输出文件
python -m core.common.view_output

# 用 Perfetto 查看完整时间线
# 打开 https://ui.perfetto.dev 并拖入 output/<op_name>/trace.json
```

---

## 常见问题 & 陷阱

| 问题 | 原因 | 解决 |
|------|------|------|
| `copy` 报错 src/dst 同一 mem_loc | TileOp.copy 要求 src 和 dst 在不同内存层 | 增加中间 Tensor |
| 多核时所有核顺序执行 | 全局 TensorRegionRegistry 误判跨核依赖 | 使用 ENG_PIPE_BY_PREDECESSOR eval，检查 per-core registry 是否生效 |
| set_flag 没有前驱 | src_unit 写错，或该 pipe 在 set_flag 之前没有 op | 检查 `src_unit` 对应的 pipe 上是否有真实的 copy/mmad |
| latency=0 | DSL 函数没有被 `operator_dsl` 返回 | 检查 `@property def operator_dsl` |
| 多阶段结果汇总错误 | 多个 DSL 函数写成 list 但顺序错 | `operator_dsl` 返回 `[stage1_dsl, stage2_dsl]`，按执行顺序 |
| AIC cycles 为 0 | 没有 mmad/gemm op，或 Task CoreType 写错 | 确认 Task 被框架识别为 AIC/MIX |

---

## 文件放置位置

**源码**
```
ops/
├── agents/              # 完整算子 demo（含 set/wait flag 的复杂 MIX 算子）
│   └── my_agent.py
└── eng/                 # 生产级别工程模型
    └── my_op/           # 每个算子一个目录，仅创建支持的架构变体
        ├── operator.py # 可选，仅多实现时注册并分发
        ├── common/     # 共享实现
        ├── a2a3/       # A2/A3/910B 系列实现
        ├── a2a3_ascend_c/ # A2/A3 Ascend C 实现
        └── a5/         # Arch35 VF 实现；各变体包含 operator.py + dsl.py + 可选 tiling.py
```

单 AIC 算子可放 `eng/<op>/common/`（架构无关）或 `eng/<op>/a2a3/`（A2/A3 专属）；含 AIV 或多阶段流水线的算子放 `agents/`（demo）或 `eng/<op>/<arch>/` 下。A2/A3 Ascend C API 模型使用 `a2a3_ascend_c` 变体。

**运行时输出**（自动生成，已 gitignore）
```
output/
├── <op_name>/           # 每个算子独立目录
│   └── trace.json       # Chrome/Perfetto trace，每次 run() 覆盖写入
└── reports/             # ST 精度测试 CSV 报告
    └── tile_op_check_result.csv
```

查看方式：
```bash
python -m core.common.view_output                    # 列出所有输出
python -m core.common.view_output trace <op_name>   # 打印 trace 摘要
python -m core.common.view_output report <file.csv> # 打印 CSV 表格
```
