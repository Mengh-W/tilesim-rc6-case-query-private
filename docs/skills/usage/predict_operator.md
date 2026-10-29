# TileSim 算子性能预测使用指南

你的任务是用 tilesim 获取昇腾算子的性能预测结果，并解读每个输出字段的含义。

用户会提供算子名称、形状、dtype、核数等信息。请按照下面的步骤完成预测并给出解读。

---

## 一、两种调用路径

### 路径 A：通过高层 API（推荐）

适合已注册的算子（MatMul、FlashAttention、RmsNorm 等）。

```python
from api.operator_api.op_latency_predict import op_latency_predict

result = op_latency_predict({
    "op_name": "MatMul",             # 算子类型名（见下方注册表）
    "backend_type": "eng",           # "eng"=工程模型, "theo"=理论模型
    "target": {
        "type": "builtin",
        "arch": "910B1",
        "aic_core_num": 24,
    },

    # 方式1：用 input_dict（推荐，字段名与算子 DSL 对应）
    "input_dict": {
        "M": 2048, "K": 512, "N": 1024,
        "input_dtype": "FLOAT16", "output_dtype": "FLOAT32"
    },

    # 方式2：用 shapes（适合 classic/theo 算子）
    # "input_shapes":  [[2048, 512], [512, 1024]],
    # "output_shapes": [[2048, 1024]],
    # "input_precision":  ["FLOAT16", "FLOAT16"],
    # "output_precision": ["FLOAT32"],

    "extra_param": {
        "tuning_candidates": [          # 可选：指定 tiling，不填则走默认
            {"tm": 128, "tn": 256, "tk1": 256, "tk0": 64}
        ]
    }
})
```

### 路径 B：直接调用 EngineeringOperator（适合 DSL 模型）

适合自己写了 DSL 的算子，或需要对比不同 eval_type。

```python
from core.arch import ArchName, BuiltinHardwareTarget
from core.pipeline.basic_operator import OperatorInput, OperatorExtraParam
from ops.eng.matmul_l0.a2a3 import EngMatmulL0

inp = OperatorInput(
    target=BuiltinHardwareTarget(
        ArchName.N910B1,
        aic_core_num=24,
        aiv_core_num=24,
    ),
    input_dict={"m": 2048, "k": 512, "n": 1024,
                "input_dtype": "FLOAT16", "output_dtype": "FLOAT32"},
    param=OperatorExtraParam(
        tuning_candidates=[{"tm": 128, "tn": 256, "tk1": 256, "tk0": 64}]
    ),
)
result = EngMatmulL0(inp).run()   # 返回 OperatorResult
```

---

## 二、常用算子名与注册 backend_type

| op_name | backend_type | 适用场景 |
|---------|-------------|---------|
| `MatMul` | `eng` | 矩阵乘，使用 DSL 工程模型 |
| `MatMul` | `theo` | 矩阵乘，理论峰值估算 |
| `FlashAttention` | `eng` | 标准 FA，PTO 工程模型 |
| `AddMM` | `eng` | FFN（MatMul + 激活），DSL 工程模型 |
| `AddRmsNorm` | `eng` | Add + RmsNorm，经典工程模型 |
| `DynamicQuant` | `eng` | 动态量化，经典工程模型 |
| `GatherV2` | `eng` | Gather，经典工程模型 |

`backend_type="eng"` 优先走 DSL 工程模型，若不存在则回退到经典工程模型。
`backend_type="theo"` 走理论峰值模型（不依赖 tiling，速度快但不含流水 overlap）。

---

## 三、输出字段含义

### 3.1 路径 A（API 返回 dict）

```json
{
  "op_name": "EngMatmulL0",
  "latency": 8.56,
  "component_latency": { ... },
  "l2_hit_rate": 0.33,
  "cube_utilization_rate": 0.78,
  "vec_utilization_rate": 0.0,
  "mem_volume": { ... },
  "compute_workload": { ... },
  "ideal_time_by_mem": 0.0,
  "ideal_time_by_cube": 0.0,
  "ideal_time_by_vec": 0.0,
  "ideal_ratio": 0.0
}
```

| 字段 | 单位 | 含义 |
|------|------|------|
| `latency` | μs | **总延迟**：关键路径耗时，等于 `max(所有核的 end_time)` |
| `component_latency.CUBE` | μs | AIC Cube 单元（矩阵乘）的累计工作时间 |
| `component_latency.MTE1` | μs | AIC MTE1（L1→L0 搬运）累计时间 |
| `component_latency.MTE2` | μs | AIC MTE2（GM→L1 搬运）累计时间 |
| `component_latency.FIXPIPE` | μs | AIC FIXPIPE（L0C→GM 输出，含后处理）累计时间 |
| `component_latency.VEC` | μs | AIV VEC（向量计算单元）累计时间 |
| `component_latency.MTE2_AIV` | μs | AIV MTE2（GM→UB 搬运）累计时间 |
| `component_latency.MTE3` | μs | AIV MTE3（UB→GM 写回）累计时间 |
| `l2_hit_rate` | 0~1 | GM→L1 访问中 L2 缓存命中比例；越高越好 |
| `cube_utilization_rate` | 0~1 | `CUBE_time / latency`；越接近 1 说明矩阵乘是瓶颈 |
| `vec_utilization_rate` | 0~1 | `VEC_time / latency`；越接近 1 说明向量计算是瓶颈 |
| `mem_volume.GM_2_L1` | bytes | GM→L1 搬运总量（AIC 输入） |
| `mem_volume.L1_2_L0A` | bytes | L1→L0A 搬运总量（A 矩阵） |
| `mem_volume.L1_2_L0B` | bytes | L1→L0B 搬运总量（B 矩阵） |
| `mem_volume.L0C_2_GM` | bytes | L0C→GM 写回总量（输出） |
| `mem_volume.UB_cache` | bytes | AIV UB 搬运总量 |
| `compute_workload.CUBE` | cycles | AIC Cube 计算量（时钟周期数） |
| `compute_workload.VEC` | cycles | AIV VEC 计算量（时钟周期数） |
| `ideal_time_by_mem` | μs | 仅考虑内存带宽的理想延迟下界 |
| `ideal_time_by_cube` | μs | 仅考虑 Cube 算力的理想延迟下界 |
| `ideal_time_by_vec` | μs | 仅考虑 Vec 算力的理想延迟下界 |
| `ideal_ratio` | 0~1 | `max(ideal) / latency`；越接近 1 说明效率越高 |

### 3.2 路径 B（OperatorResult 对象）

```python
result.latency          # 同上 latency
result.aic_cube_time    # 同 component_latency.CUBE
result.aic_mte1_time    # 同 component_latency.MTE1
result.aic_mte2_time    # 同 component_latency.MTE2
result.aic_fixpipe_time # 同 component_latency.FIXPIPE
result.aiv_vec_time     # 同 component_latency.VEC
result.aiv_mte2_time    # 同 component_latency.MTE2_AIV
result.aiv_mte3_time    # 同 component_latency.MTE3
result.aic_cycles       # 同 compute_workload.CUBE（单位：cycles）
result.aiv_cycles       # 同 compute_workload.VEC（单位：cycles）
result.l2_access_rate   # 同 l2_hit_rate
result.data_transfer    # 同 mem_volume（dict, key 为路径名）
result.small_pkt_transfer  # 小包搬运量，按路径分（bytes）
result.trace            # Chrome trace 字典，可用 Perfetto 可视化
```

---

## 四、瓶颈判断方法

拿到结果后，按以下顺序判断：

**1. 找主瓶颈**

```python
lat = result.latency
bottleneck = max({
    "CUBE":    result.aic_cube_time,
    "MTE2":    result.aic_mte2_time,
    "MTE1":    result.aic_mte1_time,
    "FIXPIPE": result.aic_fixpipe_time,
    "VEC":     result.aiv_vec_time,
    "AIV_MTE2":result.aiv_mte2_time,
    "MTE3":    result.aiv_mte3_time,
}.items(), key=lambda x: x[1])
print(f"主瓶颈: {bottleneck[0]}，占 {bottleneck[1]/lat*100:.1f}%")
```

**2. 判断效率**

| 情况 | 说明 |
|------|------|
| `cube_utilization > 0.85` | 计算密集，矩阵乘是瓶颈，考虑换更大 tiling |
| `MTE2 / latency > 0.7` | 带宽瓶颈，考虑提升 L2 命中率或减少 GM 访问 |
| `FIXPIPE / latency > 0.5` | 输出写回慢，L0C→GM 带宽不足 |
| `l2_hit_rate < 0.3` | L2 命中率低，weight 复用差或 shape 过大 |
| `small_pkt_transfer` 非零 | 有小包搬运，影响有效带宽 |

**3. 查看流水线 trace**

```bash
# 打印 trace 摘要（终端可读）
python -m core.common.view_output trace <op_name>

# 完整可视化（把 output/<op_name>/trace.json 拖入 Perfetto）
# https://ui.perfetto.dev
```

trace 按 `[Core_N / 单元名]` 分组，显示每个 op 的起止时间，可以直观看到各 pipe 是否有空闲气泡。

---

## 五、调节 tiling 后重新预测

```python
# 多组 tiling 对比
candidates = [
    {"tm": 64,  "tn": 128, "tk1": 128, "tk0": 64},
    {"tm": 128, "tn": 256, "tk1": 256, "tk0": 64},
    {"tm": 256, "tn": 512, "tk1": 128, "tk0": 64},
]
for c in candidates:
    inp.param.tuning_candidates = [c]
    r = EngMatmulL0(inp).run()
    print(f"tm={c['tm']} tn={c['tn']}: latency={r.latency:.4f} us  "
          f"cube_util={r.aic_cube_time/r.latency:.2%}")
```

`run()` 会从 `tuning_candidates` 中选 `latency` 最小的那组作为最终结果，trace 也对应最优 tiling。

---

## 六、加速器配置文件

```
core/config/arc_config/
├── 910B1/910B1.yaml   # 昇腾 910B1（最常用）
├── 910B4/910B4.yaml
└── ...
```

内置硬件通过 `target.type="builtin"` 和枚举范围内的 `arch` 选择；自定义 YAML 使用 `target.type="custom"` 与 `config_path`。不同芯片的 clock_freq、带宽和默认核数均在 YAML 中定义，启动核数覆盖也必须放在 `target` 中。
