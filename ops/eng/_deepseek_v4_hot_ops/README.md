# DeepSeek-V4 重点算子建模

本目录为 DeepSeek-V4 模型性能建模用的重点算子集合，对应 pypto-lib
`models/deepseek/v4` 实现。仅覆盖端到端耗时占比高的 P0/P1 算子，用于
性能瓶颈定位、tile 调参、ROI 估算，不追求逐指令对齐。

参考来源：

- PyPTO 源码：`/Users/wangxingkai/PycharmProjects/pypto-lib/models/deepseek/v4`
- [工程算子建模指南](../../../docs/guides/operator_modeling_guide.md) · [TileLang 源码建模步骤](../../../docs/skills/tilelang_accuracy_validation/references/tilelang_modeling.md)
- 已有同源模型：`ops/eng/hc_pre_linear/a2a3/dsl.py`

## 模型优先级与覆盖

| 优先级 | 算子 | 文件 | 覆盖路径 |
| --- | --- | --- | --- |
| P0 | qkv_proj_rope | `qkv_proj_rope.py` | Q/KV LoRA + per-token INT8 量化 + RoPE |
| P0 | sparse_attn_swa | `sparse_attn_swa.py` | SWA 窗口 flash attention + grouped o_proj |
| P0 | sparse_attn_hca | `sparse_attn_hca.py` | HCA 压缩状态 flash attention + grouped o_proj |
| P0 | expert_routed | `expert_routed.py` | 路由专家 SwiGLU FFN（W8A8 + A8 requant） |
| P0 | expert_shared | `expert_shared.py` | 共享专家 FFN（W8A8 + A8 requant） |
| P1 | gate | `gate.py` | RMSNorm + INT8 量化 + gate matmul + sqrtsoftplus |
| P1 | moe_dispatch_combine | `moe_dispatch_combine.py` | EP all-to-all + reduce sum |
| P1 | lm_head | `lm_head.py` | TP 分片大 vocab matmul |

未建模（占比 <2%，需要时再补）：

- `rmsnorm.py`（attention 前归一化，可复用 `dsl_kernels/vec_ops.py::rms_norm_l0`）
- `hc_pre.py` / `hc_post.py` / `hc_head.py`（HC 残差混合；Cube 部分参考
  `deepseek_v4/hc_pre_linear.py`，Sinkhorn 部分见
  `ops/theo/common/hc_pre_sinkhorn.py`）
- `compressor_ratio4` / `compressor_ratio128`
- `indexer` / `indexer_compressor`
- `mtp_projection`
- `sparse_attn`（CSA 完整稀疏路径，topk 选取 + 跨段 KV 拼接，结构最复杂；
  可先用 SWA + HCA 两路径加权近似）

## 建模策略

### 1. 配置常量

每个算子顶部用 `T.define_symbol(N)` 声明可调符号，默认值参考 `FLASH`
预设（hidden_size=4096、head_dim=512、q_lora_rank=1024、n_routed_experts=256、
num_experts_per_tok=6、moe_intermediate_size=2048、hc_mult=4、vocab_size=129280）。

调用方可按 DEMO/FLASH/PRO 切换符号值，无需改源码。

### 2. 工程可达模型表达

- 用 `T.task(..., core_type="AIC"|"AIV"|"MIX")` 表达调度域。
- 用 `T.alloc.l1/l0a/l0b/l0c/ub` 表达局部存储。
- 用 `T.copy` 表达 GM↔L1/UB、L1→L0A/L0B、L0C→GM 等搬运。
- 用 `T.compute.gemm/mmad/exp/...` 表达计算 TileOp。
- 跨 task 同步用 `T.QueuePipe` / `T.BroadcastPipe`，不要用裸 GM 地址别名。

### 3. PyPTO 高阶 API 的近似处理

PyPTO 的 `pl.matmul` / `pl.matmul_acc` / `pl.assemble` 不直接对应 MTE/MMAD
指令。本目录采用以下近似策略：

| PyPTO 写法 | TileSim 表达 | 备注 |
| --- | --- | --- |
| `pl.matmul(a, b)` | `T.compute.gemm(a_l0a, b_l0b, l0c)` | 高阶 cube，按一次 MMAD 计 |
| `pl.matmul_acc(acc, a, b)` | `T.compute.gemm(..., init=False)` | 后续 K-tile 累加 |
| `pl.assemble(atomic=Add)` | 多个 split-K 写到不同 GM slot | 暂不建模 atomic，记 TODO |
| `pl.pipeline(stage=N)` | 不显式建模双缓冲 | 影响 overlap，后端 Eval 处理 |
| `pl.spmd(N)` | `T.task(grid=(N,))` | 展开 task grid |
| `pl.slice(x, [M,N], [m,n], valid_shape=[...])` | `T.copy` + `valid_shape` 参数 | 必须 explicit，否则 costmodel 多算搬运 |

### 4. Decode / Prefill 双路径

PyPTO 用 `pl.dynamic("T_DYN")` 同时支持 decode（T=B*S=8）和 prefill（T=128）。
本目录算子用同一个 DSL 函数 + 符号 `T_TOKENS` 切换：
调用方传 `T_TOKENS=8` 走 decode 拆分，传 `T_TOKENS=128` 走 prefill 拆分。
不显式复制两套函数。

### 5. 已知近似与 TODO

| 项 | 处理 | 影响 |
| --- | --- | --- |
| `atomic=Add` split-K | 写到不同 GM slot，不建模 RMW | MMAD 数量正确，atomic 串行开销丢失 |
| `pl.pipeline(stage=2)` 双缓冲 | 不显式表达 | overlap 差异在 Eval 后端补 |
| RoPE 旋转 | 一次 vec cast + mul + add | 不拆 interleaved A3 细节 |
| Hadamard 旋转（indexer） | 未建模 | indexer 已不在 P0/P1 |
| bitonic topk sort | 未建模 | gate 中以单次 vec reduce 近似 |
| HCCL all-to-all | 用 GM copy 近似 | 真实通信带宽需后端 channel costmodel |
| sparse_attn CSA indexer 路径 | 未建模 | 用 SWA + HCA 两路径加权近似 |

### 6. 验证流程

1. **smoke**：每个 kernel 能 lowering 到 TS-MIR，Eval 返回 `latency > 0`。
2. **指令数量**：MMAD / FIXPIPE / MTE 数量与 PyPTO generated C++ 对齐。
3. **数据量**：GM→L1/UB 字节数 = `valid_shape` 之积 × dtype 字节数。
4. **组件时间**：AIC CUBE / AIV VEC / MTE busy time 与 CAModel 对齐。

由于重点算子建模，第一轮只验证 latency > 0 + 指令数量级合理，
完整 CAModel 对齐作为后续 TODO。

## 调用示例

入口 1：公开 API（`tilesim.simulate_operator`）。

```python
import tilesim as ts

result = ts.simulate_operator(
    qkv_proj_rope,
    dynamic_shape={"T_TOKENS": 8, "D": 4096, "H": 64, "HEAD_DIM": 512,
                   "ROPE_DIM": 64, "Q_LORA": 1024, "QPROJ_N_TILE": 256,
                   "KV_SPLIT_K": 4, ...},
    target=ts.BuiltinHardwareTarget(
        ts.ArchName.N910B1,
        aic_core_num=1,
        aiv_core_num=2,
    ),
)
assert result.latency > 0
```

入口 2：算子入口类（`EngineeringOperator` 子类的 `run` 方法）。

```python
from ops.eng._deepseek_v4_hot_ops.lm_head import lm_head

result = EngLmHead(op_input).run()
assert result.latency > 0
```

> 说明：`T.run` 不是 TileSim 的真实 API，请使用上述两种入口之一。
> 详细 API 用法参考 `examples/api/operator_api/`。
