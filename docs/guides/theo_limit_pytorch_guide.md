# tilesim 理论极限性能建模工具使用指南（PyTorch 前端）

## 1. 概述

tilesim 理论极限性能建模工具以 PyTorch 模型为输入，输出模型在目标硬件上的
理论时延、各组件耗时和访存量。评估过程不执行真实计算，不需要 NPU，结果用作
性能参照和瓶颈分析。

```python
from core.frontend.adaptor.pytorch import pt_to_roofline
import torch

model = ...                                             # 任意 nn.Module 或函数
inputs = [torch.randn(1024, 512, dtype=torch.float16)]  # 与模型入参一一对应

result = pt_to_roofline(model_fn=model, sample_inputs=inputs)
print(f"Latency: {result.latency:.2f} us")
```

结果中的时延为理论值，适用于相对比较（不同模型写法的快慢、瓶颈分布、单个
算子的耗时占比），不作为具体 kernel 的实测预测。

## 2. 工作原理

评估分三步进行：

```mermaid
flowchart LR
    A["PyTorch 模型"] --> B["torch.export 导出<br/>成 ATen 算子图"]
    B --> C["映射层翻译<br/>ATen → TileOp"]
    C --> D["Roofline 理论后端<br/>按时延模型汇总"]
```

1. **导出**：`torch.export` 将模型转换为 ATen 算子图。图中的节点对应模型代码
   中的 `torch.matmul`、`torch.softmax` 等调用。
2. **映射**：映射层将每个 ATen 算子翻译为内部建模算子（TileOp）。部分算子
   一对一翻译（`matmul` → GEMM），部分算子拆解为多步（`softmax` 拆为
   reduce + exp + div）。
3. **评估**：理论后端按 Roofline 模型计算每个 TileOp 的时延并汇总。

该机制的前提：**图中每个 ATen 算子在映射层必须有对应建模**。无建模的算子在
默认配置下直接报错。第 3～6 节的使用规范均围绕这一前提展开。

## 3. 基本用法

默认配置只需传入模型和样例输入：

```python
result = pt_to_roofline(model_fn=model, sample_inputs=inputs)
```

全部参数及含义：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `model_fn` | 必填 | 被评估的模型 |
| `sample_inputs` | 必填 | 与模型入参一一对应的输入列表，仅用于确定各张量的 shape 和 dtype，数值不影响结果 |
| `frontend` | `"export"` | 导出方式。`"legacy_fx"` 为旧追踪方案，仅在模型无法改写时临时使用，与 export 的结果不可互相比较 |
| `decomposition` | `"none"` | 导出后是否将算子进一步分解为更基础的 ATen 算子。分解粒度不同，图上的算子集合不同 |
| `decomposition_table` | `None` | 自定义分解表，仅在 `decomposition="custom"` 时生效 |
| `custom_op_references` | `None` | 自定义算子的等价实现，写法见第 5 节 |
| `strict` | `True` | 遇到无建模算子时：`True` 报错；`False` 跳过，该算子按零成本计，时延偏低 |

模型代码的限制：**控制流必须是静态的**，不能出现依赖 tensor 数值的分支
（如 `if x.sum() > 0:`）。循环无需特殊写法，工具对普通循环自动压缩处理；
仅当循环次数依赖运行期数据时会完整展开，表现为评估耗时增加。

## 4. 结果分析

结果的 `frontend_report` 字段记录前端诊断信息，查看时延前先核对该字段：

| 字段 | 含义 | 判断 |
|---|---|---|
| `unsupported_ops` | 无建模的算子 | 非空说明时延有缺口，按第 5 节处理 |
| `skipped_ops` | 被跳过的算子（lenient 模式） | 正式评估必须为空，否则时延偏低 |
| `approximations` | 近似建模的算子 | 非空不表示结果错误，但时延为估计值 |

近似建模指成本按同类指令的代理模型计算，每项的近似方式和偏差方向在代码
`APPROX_DIRECT_OPS` 中注明（如 `relu6` 按一趟 RELU 计费、实际硬件为两趟指令，
结果略低估）。含近似算子的评估结果作为量级参考。

需要核对每个算子的映射方式和成本构成时，添加 `--export-whitebox-review`
生成 `whitebox_review.csv`，按 `torch → mapping → tileop → memory → sum`
逐层展开，可通过 `docs/tools/pytorch_whitebox_review.html` 图形化查看。

## 5. 未覆盖算子的处理

按以下顺序处理。

**改写模型。** 报错通常源于不常见的算子写法。改用第 7 节清单中已覆盖的等价
写法即可，例如手写的归一化改为 `torch.nn.functional.layer_norm`。

**为自定义算子提供等价实现。** 模型中通过 `torch.library` 注册的自定义算子，
提供一段语义等价的普通 PyTorch 实现，工具将其展开为标准 ATen 算子后建模：

```python
def my_rmsnorm_reference(x, weight):
    y = x * x
    y = torch.sum(y, dim=-1, keepdim=True)
    return x * torch.rsqrt(y + 1e-6) * weight

result = pt_to_roofline(
    model_fn=model,
    sample_inputs=inputs,
    custom_op_references={torch.ops.my_ns.my_op.default: my_rmsnorm_reference},
)
```

也可通过 `register_custom_op_reference()` 全局注册。未提供实现的自定义算子
不会被静默跳过，strict 模式下一定报错。

**反馈维护者。** 算子在真实模型中普遍出现时，将算子名和使用场景反馈给维护者，
纳入映射层长期支持；临时验证可使用 `strict=False`，结果仅作参考。

## 6. 参考实现编写规范

第 5 节中为自定义算子编写的等价实现，与第 3 节提交的模型代码遵循同一标准：
用普通 PyTorch 运算忠实表达算子的计算过程。写法直接决定评估结果的正确性。

**（1）保持有效计算域。** 在主体计算之前确定有效范围，先筛选后计算，不要
先在完整域上计算再丢弃无效结果。

稀疏注意力的正确结构：

```python
def sparse_attn(q, k, v, block_table, seq_lens):
    # 先确定有效 K/V，再在有效域上计算
    k_pages = gather_kv_pages(k, block_table, seq_lens)   # 取有效 K/V
    scores = q @ k_pages.transpose(-1, -2) / sqrt(d)      # 只在有效域做 QK
    attn = softmax(scores).to(v.dtype)
    return attn @ v
```

错误结构（输出数值相同，但 tilesim 按完整稠密域计费，时延严重偏高）：

```python
def sparse_attn_wrong(q, k, v, mask):
    scores = q @ k.transpose(-1, -2)   # 在完整 Q×K 域上计算
    scores = scores.masked_fill(mask, float("-inf"))  # 算完再 mask
    return softmax(scores) @ v
```

同理：按有效长度处理的变长序列不按最大长度统一计算；top-k 路由、动态长度
裁剪在主体计算之前完成。

**（2）逻辑广播不写成物理复制。** GQA 场景下 K/V 的 head 维用分组维度表达，
不使用 `repeat_interleave` 复制实体数据：

```python
# 正确：reshape 成分组视图，零成本
k_groups = k.view(b, kv_heads, 1, head_dim, d)

# 错误：物化出一份复制的 K/V，多出实际不存在的搬运成本
k_groups = k.repeat_interleave(q_heads // kv_heads, dim=1)
```

**（3）保持精度链路。** matmul 的乘法输入、累加、输出各是什么 dtype 就写成
什么，不为减小误差而提升精度：

```python
# 正确：与原实现一致，fp16 输入参与乘法
scores = q @ k.transpose(-1, -2)          # fp16 matmul
attn = softmax(scores.float(), dim=-1)    # fp32 softmax，cast 位置对齐原实现

# 错误：乘法前擅自升精度，改变 tilesim 对计算类型的判定
scores = q.float() @ k.float().transpose(-1, -2)
```

**（4）保持运算顺序和计算规模。** 原实现中顺序影响计算量或中间结果规模的
步骤不调换；原实现复用的中间结果不重复计算。自查标准：实现的主体计算规模
（主要 matmul / reduce 的 shape）应与原算法同阶。

**（5）只写语义。** 不写死设备，新建 tensor 跟随输入的 device/dtype，随机
行为使用固定 seed 或移到模型外。分核、tiling、流水调度由 tilesim 理论后端
负责，不出现在模型代码中。

概括：模型代码表达"哪些数据参与计算、按什么精度、什么顺序算"，不表达
"如何在某个硬件上跑得快"。

## 7. 附：ATen 算子覆盖清单

**写模型时优先使用清单中已覆盖的算子**，可从源头避免报错和改写。

core ATen 是 PyTorch 官方定义的算子集：模型经 `torch.export` 默认分解后剩下
的算子（官方定义见
[`torch/_decomp/__init__.py`](https://github.com/pytorch/pytorch/blob/main/torch/_decomp/__init__.py)，
注释 "Resulting opset of decomposition is core aten ops"）。PyTorch 未发布
固定数量的清单文件，core 集随版本小幅变化；下表按此口径整理，覆盖常见的
约 170 个算子。

覆盖状态说明：

- **已覆盖**：一对一翻译或拆解建模，语义精确；
- **近似**：有建模，成本为同类指令的代理，偏差见第 4 节；
- **零成本**：纯形状/视图操作，不计计算成本（建模语义，非缺失）；
- **未覆盖**：会报错，括号内为推荐的等价替代写法。

**逐元素**

| ATen 算子 | 覆盖状态 |
|---|---|
| add / sub / mul / div | 已覆盖 |
| neg | 已覆盖 |
| relu | 已覆盖 |
| abs / exp / log / sqrt / rsqrt / sin / tanh / round / elu / nan_to_num | 已覆盖 |
| sigmoid / silu / softmax / gelu / pow / exp2 / reciprocal / clamp / softplus / hardtanh | 已覆盖（拆解建模） |
| relu6 / leaky_relu / glu / cos / floor / log1p / log2 / log10 | 近似 |
| tan / cosh / sinh / erf / sign / sgn / trunc / ceil / frac / fmod / mish / logit / xlogy / acosh / asinh / atanh 等 | 未覆盖（tan→sin/cos；cosh→(exp(x)+exp(-x))/2；trunc→floor/ceil 组合；frac→x-trunc(x)） |

**二元与选择**

| ATen 算子 | 覆盖状态 |
|---|---|
| where / maximum / minimum / logical_xor / rsub | 已覆盖 |
| logical_and / logical_or / bitwise_and / bitwise_or / remainder | 近似 |
| addcmul / addcdiv / lerp / hypot / atan2 / copysign / logaddexp / nextafter | 未覆盖（addcmul→mul+add；addcdiv→div+add；lerp→a+w*(b-a)） |

**比较与排序**

| ATen 算子 | 覆盖状态 |
|---|---|
| eq / ne / gt / ge / lt / le | 已覆盖（gt/lt 为比较指令代理，近似） |
| sort / topk / argsort / kthvalue / median / nonzero | 近似 |
| isin / isfinite / isnan / mode / searchsorted / count_nonzero | 未覆盖（isnan→ne(x,x)；count_nonzero→sum(ne(x,0))） |

**规约**

| ATen 算子 | 覆盖状态 |
|---|---|
| sum / mean / max / min / amax / all / any / cumsum | 已覆盖 |
| std / var / norm / linalg_vector_norm | 已覆盖（拆解建模） |
| argmax / logsumexp | 近似 |
| amin / aminmax / prod / cumprod / cummax / cummin / trace / nanmean / nansum / argmin / std_mean / var_mean | 未覆盖（amin→-amax(-x)；trace→sum(diagonal(x))） |

**矩阵与线性**

| ATen 算子 | 覆盖状态 |
|---|---|
| matmul / mm / bmm / addmm / linear / _int_mm | 已覆盖 |
| dot / einsum / grouped_mm | 已覆盖（拆解建模） |
| addbmm / baddbmm / mv / addr / outer / inner / vdot | 未覆盖（mv/addbmm/baddbmm 可用 mm/bmm + add 等价改写） |

**卷积与池化**

| ATen 算子 | 覆盖状态 |
|---|---|
| conv3d / conv_transpose2d / constant_pad_nd / pad | 已覆盖 |
| avg_pool2d | 已覆盖（拆解建模） |
| conv2d / conv1d | 近似（im2col + GEMM 代理） |
| max_pool3d / adaptive_max_pool2d / adaptive_max_pool3d / adaptive_avg_pool1d / adaptive_avg_pool2d / avg_pool3d / replication_pad1d / replication_pad2d / reflection_pad1d / reflection_pad2d / im2col / col2im | 近似 |
| conv_transpose1d / conv_transpose3d / reflection_pad3d / upsample 系列 / pixel_shuffle / pixel_unshuffle | 未覆盖（conv_transpose1d 经 export 分解走 2D 路径） |

**形状与索引**

| ATen 算子 | 覆盖状态 |
|---|---|
| view / reshape / slice / select / squeeze / unsqueeze / flatten / unflatten / split / chunk / unbind / diagonal / narrow / meshgrid | 零成本 |
| transpose / permute / cat / stack / expand / repeat / gather / index_select / index_copy / index_put / masked_fill / t / diag_embed / slice_scatter | 已覆盖 |
| expand_as / select_scatter / clone / copy_ | 已覆盖（拆解建模） |
| flip / roll / index / index_add / scatter / scatter_add / repeat_interleave / tril / triu / diag | 近似 |
| embedding / take / take_along_dim / index_fill / masked_scatter / scatter_reduce / tile / searchsorted / fliplr / flipud / rot90 / diagflat / broadcast_to / as_strided / unfold | 未覆盖（embedding→gather；take→gather(x.flatten(), index)） |

**创建与填充**

| ATen 算子 | 覆盖状态 |
|---|---|
| empty / empty_like / new_empty / scalar_tensor / lift_fresh_copy / dropout | 零成本 |
| zeros / zeros_like / full / full_like / to / randint / randperm | 已覆盖 |
| ones / ones_like / fill / zero | 已覆盖（拆解建模） |
| arange / randn | 近似 |
| linspace / logspace / new_full / new_ones / new_zeros / item | 未覆盖（linspace→arange 组合；new_*→对应非 new 版本） |

**归一化与高级算子**

| ATen 算子 | 覆盖状态 |
|---|---|
| softmax / layer_norm / batch_norm / rms_norm | 已覆盖（拆解建模） |
| group_norm / instance_norm / lstm | 近似 |
| embedding_dense_backward / histc | 已覆盖 |
| log_softmax | 未覆盖（可用 x - logsumexp(x)） |
| nll_loss | 未覆盖（可用 log_softmax + gather 组合） |
| scaled_dot_product_attention | 未覆盖（可用 mm + mask + softmax + mm 组合） |

> 清单与代码的对应关系：已覆盖 = `DIRECT_MAP` ∪ `EXPANSIONS`，零成本 =
> `METADATA_OPS`，近似 = `APPROX_DIRECT_OPS` 及近似 expansion。core 集随
> PyTorch 版本变化，精确对账可在装有 torch 的环境枚举 `torch.Tag.core` 算子。

## 8. 相关文档

- 前端适配器使用说明（CLI、脚本格式、完整参数）：`docs/guides/frontend_adaptor_guide.md`
- 理论建模 API 对齐设计：`docs/design/pytorch_theoretical_api_alignment.md`
- 算子建模审计流程：`docs/skills/torch_op_modeling_audit/SKILL.md`
- TileOp 成本模型覆盖矩阵：`docs/reference/tileop_costmodel_coverage.md`
