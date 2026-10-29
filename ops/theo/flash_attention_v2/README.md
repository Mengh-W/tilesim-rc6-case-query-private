# FlashAttentionV2 理论模型

## 建模范围

本模型的算术范围严格对齐 CANN <code>FlashAttentionScore</code> 的 dense attention 主路径：
它只接收 Query、Key、Value，计算 score、scale、softmax 和 score×Value；<strong>不包含</strong>
Q/K/V 投影或输出投影。

    scores        = Query × Key^T
    scaled_scores = 1.0 × scores
    probability   = Softmax(scaled_scores)
    attentionOut  = probability × Value

当前模型固定 CANN 默认的 dense、无 PSE、无 dropout、无显式 attention mask 子集。它只
接收实际影响当前预测结果的 Q/K/V shape 和 dtype；不接受未建模 CANN 属性，避免调用方误以为
这些分支的性能已经被计入。

当前服务只输出 <code>attentionOut</code>，不包含训练接口的 <code>softmaxMax</code>、<code>softmaxSum</code>
或可选 <code>softmaxOut</code>；因此它是 CANN 接口的 attentionOut-only 理论子集。

## CANN 接口依据

建模输入、输出、默认属性和计算公式参考 CANN <code>FlashAttentionScore</code>：

- [CANN ops-transformer 当前算子目录](https://gitcode.com/cann/ops-transformer/tree/master/attention/flash_attention_score)
- [算子 README 与公式](https://github.com/hicann/ops-transformer/blob/master/attention/flash_attention_score/README.md)
- [ACLNN FlashAttentionScore V3 接口与约束](https://github.com/hicann/ops-transformer/blob/master/attention/flash_attention_score/docs/aclnnFlashAttentionScoreV3.md)
- [官方 shape 解析源码](https://github.com/hicann/ops-transformer/blob/master/attention/flash_attention_score/op_api/aclnn_flash_attention_score.cpp#L96-L232)
- [官方 CPU 参考实现](https://github.com/hicann/ops-transformer/blob/master/attention/flash_attention_score/tests/pytest/cpu_impl.py#L34-L100)

官方接口的必选 tensor 为 Query、Key、Value，必选属性包括 <code>headNum</code> 与
<code>inputLayout</code>。当前模型固定解释 BNSD layout：head 数可直接由 Query 的 N 轴
解析，所以不要求调用方重复传 <code>headNum</code> 或 <code>inputLayout</code>。

## 符号与 shape

| 符号 | 含义 |
| --- | --- |
| <code>B</code> | batch size。 |
| <code>N1</code> | Query 的 head 数，由 Query shape 的 N 轴解析。 |
| <code>N2</code> | Key/Value 的 head 数。当前实现要求 <code>N1=N2</code>，不覆盖 GQA/MQA。 |
| <code>Sq</code> | Query sequence length。 |
| <code>Skv</code> | Key/Value sequence length。 |
| <code>D</code> | Query/Key head dimension。 |
| <code>Dv</code> | Value head dimension，要求 <code>Dv <= D</code>。 |

CANN 官方支持 BSH、SBH、BSND、BNSD 等 layout。当前模型只实现 BNSD，其 shape 为：

| Tensor | CANN BNSD shape | 本服务的 <code>input_shapes</code> 顺序 |
| --- | --- | --- |
| Query | <code>[B, N1, Sq, D]</code> | 第 0 个。 |
| Key | <code>[B, N2, Skv, D]</code> | 第 1 个。 |
| Value | <code>[B, N2, Skv, Dv]</code> | 第 2 个。 |
| attentionOut | <code>[B, N1, Sq, Dv]</code> | <code>output_shapes</code> 的唯一元素。 |

约束为：<code>Bq=Bk=Bv</code>、<code>qD=kD>=vD</code>、Q/K/V dtype 一致；当前 dense 子集额外要求
<code>N1=N2</code>。

## 调用字段

<code>target</code>、<code>input_shapes</code>、<code>output_shapes</code>、<code>input_precision</code>、
<code>output_precision</code> 是原有 <code>op_latency_predict</code> 服务字段，<strong>不是</strong>本模型新增字段。
<code>target</code> 指定硬件配置及可选 AIC/AIV 核数。

| 字段 | 必填 | 含义 / 约束 |
| --- | --- | --- |
| <code>op_name</code> | 是 | 固定为 <code>FlashAttentionV2</code>。 |
| <code>backend_type</code> | 是 | 固定为 <code>theo</code>。 |
| <code>target</code> | 是 | 原服务字段，例如 <code>{"type": "builtin", "arch": "910B3"}</code>。 |
| <code>input_shapes</code> | 是 | 原服务字段，按 Query、Key、Value 的 BNSD 顺序填写。 |
| <code>output_shapes</code> | 是 | 原服务字段，唯一元素必须是 <code>[B,N1,Sq,Dv]</code>。 |
| <code>input_precision</code> | 是 | 原服务字段，三个元素分别对应 Q/K/V；三者必须同为 FLOAT16、BF16 或 FLOAT32。这是 CANN 支持类型的本模型子集。 |
| <code>output_precision</code> | 是 | 原服务字段，唯一元素且必须与 Q/K/V dtype 相同。 |
| <code>extra_param</code> | 否 | 当前模型没有需要由调用方传入的性能参数，可省略。 |

## 影响性能但尚未建模的 CANN 分支

以下能力会改变算术量、访存量或输出，却尚未进入当前模型；因此它们不出现在请求字段中：

- <code>sparseMode</code>、<code>preTokens</code>、<code>nextTokens</code> 和 <code>attenMask</code>：改变有效 QK pair 数及 mask 工作量。
- PSE / <code>pseType</code>：增加位置编码输入、加法及相关访存。
- <code>dropMask</code> / <code>keepProb</code>：增加 dropout 的读取和计算。
- GQA/MQA（<code>N1 != N2</code>）、变长 TND、prefix、量化、softmax 辅助输出：改变 shape、数据复用或额外计算。

这些分支后续会在具备完整 PyTorch/MIR/costmodel 表达后，以对应的 tensor 或性能属性加入；
在此之前，调用方不应传入它们。

## 最小请求

    {
        "op_name": "FlashAttentionV2",
        "backend_type": "theo",
        "target": {"type": "builtin", "arch": "910B3"},
        "input_shapes": [
            [1, 4, 64, 16],
            [1, 4, 64, 16],
            [1, 4, 64, 16]
        ],
        "output_shapes": [[1, 4, 64, 16]],
        "input_precision": ["FLOAT16", "FLOAT16", "FLOAT16"],
        "output_precision": ["FLOAT16"]
    }

完整可运行请求见
[flash_attention_v2_demo.py](../../../examples/api/operator_api/pytorch_theo_examples/flash_attention_v2_demo.py)。
