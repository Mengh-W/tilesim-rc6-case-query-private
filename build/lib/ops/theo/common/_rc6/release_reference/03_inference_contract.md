# 03. 推理接口与输入合同 / Inference Contract

## 1. 运行环境

- Python 3
- NumPy
- 不需要 SciPy（SciPy 只用于拟合/非负导出）
- 不需要原始训练数据、NPU 或网络

## 2. API

```python
import sys
sys.path.insert(0, "model")
from rc6_model import RC6Model

model = RC6Model.load("model/rc6_fitted_model.json")
result = model.predict_case(metadata, physical_feature_rows)
```

## 3. Metadata

必需字段：

| 字段 | 规则 |
|---|---|
| `B,H,K,P,N,dx,do` | 有限、非负数；`P>0`、`N>0` |
| `operator` 或 `op` | 字符串包含 `dispatch` 或 `combine` |
| `node_scale` | `single`、`double` 或 `four` |

可选字段：

| 字段 | 默认/规则 |
|---|---|
| `G` | 默认 `B*P` |
| `E` | 缺失或非正时启用 Missing-E fallback |
| `Ps` | 0 |
| `shared_experts` | 0 |
| `q` | 0；若 `quant` 可解析为 tuple/list，则按 Dispatch/Combine 对应位置推导 |
| `scale_bytes` | 0 |
| `gs` | False |
| `domain,path,quant,dtype` | 缺失时为空字符串/未知类别编码 |
| `case_id` | 空字符串 |

### Missing-E fallback

当 `E` 缺失或非正时：`E_missing=1`、state-work 为 0；Dispatch 使用 `Nc=min(8,N/2)` fallback。该路径不代表推断出真实 E。

## 4. Physical feature ledger

每行至少包含：

- `pipe`：`mte2` / `mte3` / `scalar` / `vec` / `communication`
- `feature`：原始 ledger feature 名，不带 `rc4_` 前缀
- `value`：有限、非负数值
- `communication_enabled`：可选 boolean-like 标记

每个 Case 的四条 Pipeline 均至少需要一条 ledger row。为获得有效预测，应尽可能提供训练时使用的完整 Pipeline ledger 字段；缺失模型列在 runtime 中会按 0 处理，但“能运行”不等于“输入完整”。

若启用 communication，以下八个基础字段必须齐全，且 `pipe=communication`、`communication_enabled=true`：

- `inter_payload_bytes`
- `intra_payload_bytes`
- `node_injection_bytes`
- `inter_peers`
- `intra_peers`
- `inter_route_count`
- `intra_route_count`
- `remote_nodes`

未启用 communication 时，缺失基础通信量按 0 补齐。若 MTE3 ledger 与 communication aggregate 同时提供 `intra_peers`，runtime 会检查一致性。

## 5. 输出结构

返回 `case_id`、`operator`、`node_scale`、`stage1` 和 `e2e`：

- `stage1[target][pipe]`：每条 Pipeline 的 μs 预测；
- `e2e[target]`：E2E Mean/Persistent/Critical 的 μs 预测。

不要将 Mean、Persistent、Critical 互相替代。不要自行重排模型特征列；以 JSON 的 `feature_names` 顺序为准。

## 6. Feature schema

`model/rc6_feature_schema.json` 导出 Stage 1 与 Stage 2 的精确特征名、特征顺序、RMS/均值/标准差，可用于下游 DSL 映射与字段对齐。推理仍以 `rc6_fitted_model.json` 为准。
